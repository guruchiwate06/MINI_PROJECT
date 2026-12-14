"""Fingerprint the specific delivered document, artwork and table bytes."""

from argparse import ArgumentParser
from hashlib import sha256
import json

from verify_evidence import HERE


def records():
    paths = [HERE / "evidence/FINAL_EVIDENCE_MANIFEST.json", HERE / "evidence/RTX_ARCHIVED_PREDICTION_REPLAY.json",
             HERE / "references/VERIFIED_REFERENCES.bib"]
    for folder in ("manuscript", "supplement", "figures", "tables"):
        paths.extend(path for path in (HERE / folder).iterdir() if path.suffix in
                     {".docx", ".pdf", ".tex", ".md", ".png", ".csv"})
    for path in sorted(paths):
        data = path.read_bytes()
        text = path.suffix in {".csv", ".md", ".tex", ".bib", ".json"}
        if text:
            data = data.replace(b"\r\n", b"\n")
        if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Fetch Git LFS content for {path.name} before verifying binaries")
        yield {"path": path.relative_to(HERE).as_posix(), "bytes": len(data),
               "sha256": sha256(data).hexdigest(), "newline_policy": "LF" if text else "raw"}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = HERE / "evidence/DELIVERY_MANIFEST.json"
    content = json.dumps(list(records()), indent=2, sort_keys=True) + "\n"
    if args.check:
        if manifest.read_text(encoding="utf-8") != content:
            raise SystemExit("Delivery manifest changed")
    else:
        manifest.write_text(content, encoding="utf-8", newline="\n")
