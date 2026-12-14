#!/usr/bin/env python3
"""Fast flushing byte-size breakdown of E:\\Mini-Project to identify safe cleanup targets."""
from __future__ import annotations
import os
from pathlib import Path

def fast_du(path: str) -> tuple[int, int]:
    tot = 0
    n = 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        tot += e.stat(follow_symlinks=False).st_size
                        n += 1
        except OSError:
            pass
    return tot, n

def inspect_children(parent: Path, depth_name: str) -> int:
    print(f"\n=== {depth_name} ({parent}) ===", flush=True)
    if not parent.exists():
        print("  [MISSING]", flush=True)
        return 0
    entries = []
    with os.scandir(parent) as it:
        for e in it:
            if e.is_dir(follow_symlinks=False):
                sz, cnt = fast_du(e.path)
                entries.append((sz, cnt, e.name + "/"))
            elif e.is_file(follow_symlinks=False):
                entries.append((e.stat(follow_symlinks=False).st_size, 1, e.name))
    entries.sort(reverse=True)
    tot = sum(x[0] for x in entries)
    for sz, cnt, name in entries:
        if sz >= 1_000_000:
            print(f"  {sz/1e9:9.3f} GB  ({cnt:7d} files)  {name}", flush=True)
    small = sum(x[0] for x in entries if x[0] < 1_000_000)
    small_n = sum(x[1] for x in entries if x[0] < 1_000_000)
    print(f"  {small/1e9:9.3f} GB  ({small_n:7d} files)  <files/dirs < 1 MB>", flush=True)
    print(f"SUBTOTAL: {tot/1e9:9.3f} GB", flush=True)
    return tot

def main() -> None:
    t = 0
    t += inspect_children(Path(r"E:\Mini-Project\data\DR_Train"), "DR_Train")
    t += inspect_children(Path(r"E:\Mini-Project\data\DR_Train_Canonical"), "DR_Train_Canonical")
    t += inspect_children(Path(r"E:\Mini-Project\data\Rail-VIVID"), "Rail-VIVID")
    t += inspect_children(Path(r"E:\Mini-Project\data\Rail-VIVID_TrackOT_V2"), "Rail-VIVID_TrackOT_V2")
    t += inspect_children(Path(r"E:\Mini-Project\data\CITEF_Zenodo_16569018"), "CITEF")
    t += inspect_children(Path(r"E:\Mini-Project\data\external_discovery"), "external_discovery")
    t += inspect_children(Path(r"E:\Mini-Project\code"), "code")
    t += inspect_children(Path(r"E:\Mini-Project\reviewer_pilot"), "reviewer_pilot")
    print(f"\nGRAND TOTAL E:\\Mini-Project = {t/1e9:9.3f} GB ({t/(1024**3):.2f} GiB)", flush=True)

if __name__ == "__main__":
    main()
