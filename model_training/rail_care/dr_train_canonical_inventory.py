"""Read the official DR-Train ZIP directory or verify a downloaded archive."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

from dr_train_inventory import ACC, GPS, RECORD, VEHICLES

ARCHIVE_BYTES = 138788359897
ARCHIVE_MD5 = "4162d8050b97c3b0a9618676d87e2e6e"
ARCHIVE_URL = "https://zenodo.org/api/records/5816232/files/data_files.zip/content"
MAX_RANGE = 32 * 1024 * 1024


class PublisherZip(io.RawIOBase):
    """Seek over the official ZIP with bounded, validated HTTP range requests."""

    def __init__(self):
        super().__init__()
        self.offset = 0
        self.bytes_read = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: ARCHIVE_BYTES}[whence]
        target = base + offset
        if target < 0:
            raise OSError("Seek before start of ZIP")
        self.offset = target
        return target

    def read(self, size=-1):
        start = self.offset
        size = ARCHIVE_BYTES - start if size < 0 else min(size, ARCHIVE_BYTES - start)
        if size <= 0:
            return b""
        if size > MAX_RANGE:
            raise ValueError(f"Requested ZIP range exceeds the {MAX_RANGE} byte limit")
        end = start + size - 1
        request = Request(ARCHIVE_URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=45) as response:
            expected = f"bytes {start}-{end}/{ARCHIVE_BYTES}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise OSError(f"Publisher did not return requested archive range {expected}")
            data = response.read(size + 1)
        if len(data) != size:
            raise OSError("Publisher returned a truncated or oversized ZIP range")
        self.bytes_read += size
        self.offset += size
        return data


def archive_index(source):
    records = {}
    with ZipFile(source) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/")).parts[-3:]
            if member.is_dir() or len(parts) != 3:
                continue
            vehicle, folder, name = parts
            if vehicle not in VEHICLES or folder not in ("accelerometer_data", "gps_data"):
                continue
            match = (ACC if folder == "accelerometer_data" else GPS).fullmatch(name)
            if match is None:
                continue
            key = vehicle, folder, name
            if key in records:
                raise ValueError(f"Ambiguous canonical ZIP entry: {key}")
            records[key] = member
    if len({key[:2] for key in records}) != 2 * len(VEHICLES):
        raise ValueError("The ZIP does not contain both vehicles and both sensor folders")
    return records


def summarize_index(index):
    channels = defaultdict(Counter)
    folders = Counter()
    by_name = defaultdict(list)
    for (vehicle, folder, name), entry in index.items():
        folders[(vehicle, folder)] += 1
        if folder == "accelerometer_data":
            channels[vehicle][int(ACC.fullmatch(name)[7])] += 1
            by_name[name].append((entry.file_size, entry.CRC))
    overlaps = [values for values in by_name.values() if len(values) > 1]
    return dict(
        vehicles={vehicle: dict(accelerometer_files=folders[(vehicle, "accelerometer_data")],
                                gps_files=folders[(vehicle, "gps_data")],
                                accelerometer_channels=dict(sorted(channels[vehicle].items())))
                  for vehicle in VEHICLES},
        cross_vehicle_same_accelerometer_name=len(overlaps),
        cross_vehicle_same_name_size_and_crc=sum(len(set(values)) == 1 for values in overlaps),
    )


def check_local_archive(path):
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Downloaded ZIP size does not match the publisher's record")
    with path.open("rb") as data:
        digest = hashlib.file_digest(data, "md5").hexdigest()
    if digest != ARCHIVE_MD5:
        raise ValueError("Downloaded ZIP MD5 does not match the publisher's record")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Optional local ZIP. Verifies the full publisher checksum.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.archive:
        check_local_archive(args.archive)
        index = archive_index(args.archive)
        mode = "full archive size and publisher MD5 verified"
        bytes_received = 0
    else:
        with PublisherZip() as source:
            index = archive_index(source)
            bytes_received = source.bytes_read
        mode = "publisher ZIP directory read by bounded ranges; full archive MD5 unverified"
    report = dict(publisher_record=RECORD, archive_bytes=ARCHIVE_BYTES, publisher_md5=ARCHIVE_MD5,
                  mode=mode, http_bytes_read=bytes_received, **summarize_index(index))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
