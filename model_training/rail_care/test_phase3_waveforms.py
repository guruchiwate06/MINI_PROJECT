"""Synthetic checks for the Phase III waveform and eligibility code."""

import hashlib
from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat
from scipy.spatial import cKDTree

from run_phase3_waveforms import (
    checked_read, features, gps_support, representative, waveform_fingerprints, xy,
)


class WaveformTests(unittest.TestCase):
    def test_sine_peak_and_integrated_band(self):
        x = np.sin(2 * np.pi * 0.0625 * np.arange(8192))
        result = features(x)
        self.assertAlmostEqual(result["centered_rms"], np.sqrt(0.5), places=8)
        self.assertAlmostEqual(result["dominant_cycles_per_sample"], 0.0625)
        self.assertAlmostEqual(result["band_3"], 0.5, places=8)

    def test_constant_preserves_undefined_descriptors(self):
        result = features(np.ones(256))
        self.assertIsNone(result["dominant_cycles_per_sample"])
        self.assertIsNone(result["crest_factor"])
        self.assertEqual(result["raw_rms"], 1.0)

    def test_decoded_fingerprint_ignores_storage_dtype(self):
        x = np.arange(4096)
        exact, signature = waveform_fingerprints(x)
        self.assertEqual(exact, waveform_fingerprints(x.astype(">f8"))[0])
        self.assertEqual(signature, waveform_fingerprints(x * 4 + 1)[1])

    def test_archive_payload_must_match_checkpoint_digest(self):
        waveform = np.arange(256)
        payload = BytesIO()
        savemat(payload, {"save_var": waveform})
        data = payload.getvalue()
        archive = BytesIO()
        with ZipFile(archive, "w") as writer:
            writer.writestr("synthetic.mat", data)
        with ZipFile(archive) as reader:
            good = {"payload_sha256": hashlib.sha256(data).hexdigest()}
            np.testing.assert_array_equal(checked_read(reader, "synthetic.mat", good, "save_var").ravel(), waveform)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                checked_read(reader, "synthetic.mat", {"payload_sha256": "0" * 64}, "save_var")

    def test_route_eligibility_requires_gps_and_geometry(self):
        count = 61
        lat = 40.4 + np.arange(count) * 10 / 111195
        lon = np.full(count, -80.0)
        gps = np.column_stack((lon, lat, np.zeros(count), np.zeros(count),
                               736000 + np.arange(count) / 86400))
        routes = {"inbound": (np.arange(count) * 10, cKDTree(xy(lon, lat)))}
        self.assertEqual(gps_support(gps, routes)["status"], "route_supported")
        self.assertAlmostEqual(gps_support(gps, routes)["speed_proxy_m_s"], 10, places=3)
        self.assertEqual(gps_support(gps, {})["status"], "no_directional_layout")
        gps[31, 4] = gps[30, 4]
        self.assertEqual(gps_support(gps, routes)["status"], "poor_route_support")

    def test_pilot_covers_every_vehicle_region_direction_cell(self):
        cohort = {(vehicle, date, 0, 0, region, direction): {} for vehicle in ("a", "b")
                  for date in ("20140101", "20140102", "20140103")
                  for region in (1, 4) for direction in (1, 2)}
        picked = representative(cohort)
        self.assertEqual(len(picked), 8)
        self.assertEqual({key[1] for key in picked}, {"20140102"})


if __name__ == "__main__":
    unittest.main()
