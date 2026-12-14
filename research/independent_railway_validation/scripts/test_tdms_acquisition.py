#!/usr/bin/env python3
"""Automated unit tests for TDMS dataset acquisition, verification, and sealed-data governance."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tdms_acquire import check_disk_space, is_html_error_payload, verify_zip_integrity
from tdms_verify import scan_tdms_root, write_checksums


class TestTDMSAcquisition(unittest.TestCase):
    def test_html_error_page_rejected_for_binary_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_pdf = Path(tmp) / "spec.pdf"
            p_pdf.write_bytes(b"<!DOCTYPE html><html><title>403 Forbidden</title></html>")
            self.assertTrue(is_html_error_payload(p_pdf))

            p_real_pdf = Path(tmp) / "real.pdf"
            p_real_pdf.write_bytes(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n")
            self.assertFalse(is_html_error_payload(p_real_pdf))

            p_html = Path(tmp) / "index.html"
            p_html.write_bytes(b"<!DOCTYPE html><html><body>ok</body></html>")
            self.assertFalse(is_html_error_payload(p_html))

            p_empty_pdf = Path(tmp) / "empty.pdf"
            p_empty_pdf.write_bytes(b"")
            self.assertTrue(is_html_error_payload(p_empty_pdf))

            p_empty_txt = Path(tmp) / "bg_neg.txt"
            p_empty_txt.write_bytes(b"")
            self.assertFalse(is_html_error_payload(p_empty_txt))

    def test_zip_integrity_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.zip"
            with zipfile.ZipFile(good, "w") as zf:
                zf.writestr("a.txt", "hello")
            ok, msg = verify_zip_integrity(good)
            self.assertTrue(ok, msg)

            bad = Path(tmp) / "bad.zip"
            bad.write_bytes(b"PK\x03\x04corrupted_payload")
            ok2, _ = verify_zip_integrity(bad)
            self.assertFalse(ok2)

    def test_disk_space_safeguard_reports_deficit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok, info = check_disk_space(Path(tmp), required_bytes=10**16, safety_margin_bytes=1024)
            self.assertFalse(ok)
            self.assertGreater(info["deficit_bytes"], 0)

    def test_scan_and_checksum_duplicate_and_sealed_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "international" / "onboard_eu" / "sealed" / "unexposed_prefixes" / "Y40.h5"
            f2 = root / "india" / "prototype_samples" / "copy.csv"
            f3 = root / "india" / "prototype_samples" / "orig.csv"
            f1.parent.mkdir(parents=True, exist_ok=True)
            f2.parent.mkdir(parents=True, exist_ok=True)
            f1.write_bytes(b"\x89HDF\r\n\x1a\ndummy_sealed")
            f2.write_bytes(b"col1,col2\n1,2\n")
            f3.write_bytes(b"col1,col2\n1,2\n")

            scan = scan_tdms_root(root)
            self.assertEqual(scan["file_count"], 3)
            self.assertEqual(scan["duplicate_sha256_groups"], 1)
            sealed_rows = [r for r in scan["files"] if r["sealed"]]
            self.assertEqual(len(sealed_rows), 1)
            self.assertEqual(scan["html_error_suspects"], [])

            sha_out = root / "checksums" / "TDMS_DATASET_CHECKSUMS.sha256"
            write_checksums(scan, sha_out)
            self.assertEqual(len(sha_out.read_text(encoding="utf-8").splitlines()), 3)

    def test_onboardeu_exposure_and_sealed_disjointness_when_present(self) -> None:
        exp_csv = ROOT_DIR / "TDMS_EXTERNAL_EXPOSURE_REGISTER.csv"
        sealed_json = ROOT_DIR / "TDMS_SEALED_DATA_MANIFEST.json"
        if not exp_csv.exists() or not sealed_json.exists():
            self.skipTest("TDMS exposure/sealed manifests not yet generated")
        with exp_csv.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        exposed_files = {r["filename"] for r in rows if r["exposure_status"] == "EXPOSED"}
        sealed_doc = json.loads(sealed_json.read_text(encoding="utf-8"))
        sealed_files = {r["filename"] for r in sealed_doc.get("sealed_files", [])}
        self.assertEqual(exposed_files & sealed_files, set())
        self.assertEqual(len(exposed_files) + len(sealed_files), 25)

    def test_master_register_and_manifest_schema_when_present(self) -> None:
        reg_csv = ROOT_DIR / "TDMS_DATASET_MASTER_REGISTER.csv"
        man_json = ROOT_DIR / "TDMS_DATASET_MANIFEST.json"
        if not reg_csv.exists() or not man_json.exists():
            self.skipTest("TDMS master register/manifest not yet generated")
        expected_cols = [
            "dataset_name", "country", "institution", "source_url", "doi", "version", "licence",
            "file_count", "expected_size_bytes", "downloaded_size_bytes", "checksum_status",
            "sensor_modality", "sampling_rate", "ground_truth_status", "dataset_category",
            "permitted_research_purpose", "exposure_status", "acquisition_status", "known_limitations",
        ]
        with reg_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, expected_cols)
            rows = list(reader)
            self.assertGreaterEqual(len(rows), 10)
        man = json.loads(man_json.read_text(encoding="utf-8"))
        self.assertIn("tdms_data_verified", man)
        self.assertIn("reused_external_archives", man)


if __name__ == "__main__":
    unittest.main()
