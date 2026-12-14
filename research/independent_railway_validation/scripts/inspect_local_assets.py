#!/usr/bin/env python3
"""Inspect locally available external datasets: OnboardEU GPKG, CITEF MATs, 10209428, 13161516, and check PDF/HDF5s."""
from __future__ import annotations
import glob
import json
import sqlite3
from pathlib import Path
import scipy.io

print("=== 1. ONBOARDEU GEOREF GPKG ===")
gpkg = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_georef_16368240\braunschweig_port_railway_network.gpkg")
if gpkg.exists():
    con = sqlite3.connect(str(gpkg))
    cur = con.cursor()
    contents = cur.execute("SELECT table_name, data_type, identifier FROM gpkg_contents").fetchall()
    print("gpkg_contents:", contents)
    for tbl, dtype, _ in contents:
        cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
        cnt = cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0]
        print(f"  Table {tbl} ({dtype}): {cnt} rows, cols={cols}")
        if cnt > 0:
            rows = cur.execute(f'SELECT * FROM "{tbl}" LIMIT 3').fetchall()
            print("    sample (non-blob):", [[(x if not isinstance(x, (bytes, bytearray)) else f"<BLOB {len(x)}B>") for x in r] for r in rows])
    con.close()

print("\n=== 2. CITEF ZENODO 16569018 MAT FILES ===")
for mp in sorted(glob.glob(r"E:\Mini-Project\data\CITEF_Zenodo_16569018\*.mat")):
    m = scipy.io.loadmat(mp)
    keys = [(k, getattr(v, "shape", type(v).__name__), str(getattr(v, "dtype", ""))) for k, v in m.items() if not k.startswith("__")]
    print(" ", Path(mp).name, "->", keys)
    for k, shp, dt in keys:
        arr = m[k]
        if hasattr(arr, "shape") and arr.size > 0 and arr.dtype.kind in "fiu":
            print(f"    {k}: min={arr.min():.5g}, max={arr.max():.5g}, mean={arr.mean():.5g}")

print("\n=== 3. CHECK ZENODO 13161516 XLSX / PDF & 10209428 SCRIPT ===")
p1020 = Path(r"E:\Mini-Project\data\external_discovery\zenodo_10209428\plot_data.py")
if p1020.exists():
    print("10209428 plot_data.py lines:")
    print("\n".join(p1020.read_text(encoding="utf-8", errors="replace").splitlines()[:40]))

print("\n=== 4. CHECK TASK-9118 DOWNLOADED FILES SO FAR ===")
ext_root = Path(r"E:\Mini-Project\data\external_discovery")
for f in sorted(ext_root.rglob("*")):
    if f.is_file() and f.suffix in (".h5", ".zip", ".csv", ".pdf", ".part") and "zenodo_meta" not in str(f):
        rel = f.relative_to(ext_root)
        print(f"  {rel} -> {f.stat().st_size:,} B")
