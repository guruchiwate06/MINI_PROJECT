"""Rebuild a DR-Train archive in a new file using one diagnosed publisher window."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
from shutil import disk_usage

from dr_train_canonical_inventory import ARCHIVE_BYTES, ARCHIVE_MD5, MAX_RANGE, PublisherZip
from dr_train_inventory import RECORD

BLOCK_BYTES = 16 * 1024 * 1024


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def replacement(local, publisher, window_start, expected_start, expected_end):
    if len(local) != len(publisher):
        raise ValueError("The two windows have different lengths")
    differences = (i for i, pair in enumerate(zip(local, publisher, strict=True)) if pair[0] != pair[1])
    first = next(differences, None)
    if first is None:
        raise ValueError("The two windows have identical content")
    last = len(local) - next(i for i, pair in enumerate(zip(reversed(local), reversed(publisher), strict=True))
                             if pair[0] != pair[1])
    if (window_start + first, window_start + last) != (expected_start, expected_end):
        raise ValueError("Observed mismatch boundaries differ from the diagnosis")
    return publisher[first:last]


def copy_through(source, target, to_offset, input_md5, output_md5):
    while (before := source.tell()) < to_offset:
        limit = min(BLOCK_BYTES, to_offset - before)
        block = source.read(limit)
        if len(block) != limit:
            raise OSError("Source archive ended unexpectedly")
        input_md5.update(block)
        output_md5.update(block)
        target.write(block)
        if source.tell() >> 30 > before >> 30:
            print(f"Assembled {source.tell():,}/{ARCHIVE_BYTES:,} bytes", flush=True)


def rebuild(source, target, report, window_start, window_size, local_sha256, publisher_sha256, start, end):
    destinations = {path.resolve() for path in (source, target, report)}
    if target.exists() or report.exists() or len(destinations) != 3:
        raise FileExistsError("Source, candidate and report require separate paths. Candidate and report must be new.")
    before = source.stat()
    if (before.st_size != ARCHIVE_BYTES or not 0 < window_size <= MAX_RANGE
            or not 0 <= window_start <= start < end <= window_start + window_size <= ARCHIVE_BYTES):
        raise ValueError("Unexpected source size or invalid diagnosed byte range")
    if disk_usage(target.parent).free < ARCHIVE_BYTES:
        raise OSError("Destination volume lacks space for a separate complete archive")
    with source.open("rb") as original, PublisherZip() as publisher:
        original.seek(window_start)
        publisher.seek(window_start)
        local, expected = original.read(window_size), publisher.read(window_size)
        if sha256(local) != local_sha256 or sha256(expected) != publisher_sha256:
            raise ValueError("The original or publisher window no longer matches the diagnosed SHA-256")
        patch = replacement(local, expected, window_start, start, end)
        original.seek(0)
        input_md5, output_md5 = hashlib.md5(), hashlib.md5()
        with target.open("xb") as rebuilt:
            copy_through(original, rebuilt, start, input_md5, output_md5)
            original_patch = original.read(end - start)
            if original_patch != local[start - window_start:end - window_start]:
                raise ValueError("Original changed while assembling the candidate")
            input_md5.update(original_patch)
            output_md5.update(patch)
            rebuilt.write(patch)
            copy_through(original, rebuilt, ARCHIVE_BYTES, input_md5, output_md5)
            rebuilt.flush()
            os.fsync(rebuilt.fileno())

    after = source.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError("Original changed during the rebuild")
    matched = target.stat().st_size == ARCHIVE_BYTES and output_md5.hexdigest() == ARCHIVE_MD5
    result = dict(publisher_record=RECORD, expected_bytes=ARCHIVE_BYTES, expected_md5=ARCHIVE_MD5,
                  original_md5=input_md5.hexdigest(), candidate_stream_md5=output_md5.hexdigest(),
                  candidate_bytes=target.stat().st_size, candidate_stream_matches=matched,
                  publisher_window=dict(offset=window_start, length=window_size, sha256=publisher_sha256),
                  original_window_sha256=local_sha256,
                  replacement=dict(start_inclusive=start, end_exclusive=end, sha256=sha256(patch)),
                  status="stream_verified_pending_disk_readback" if matched else "publisher_md5_mismatch")
    with report.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    if not matched:
        raise ValueError("The candidate stream still differs from the publisher archive")
    print("Candidate stream matches publisher MD5. Verify the persisted file before further analysis.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "target", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("window-start", "window-size", "start", "end"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--local-sha256", required=True)
    parser.add_argument("--publisher-sha256", required=True)
    rebuild(**vars(parser.parse_args()))
