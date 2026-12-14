"""Build frozen full-frame and lower-frame embeddings on the published folds."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import heapq
from io import BytesIO
import json
from pathlib import Path
from time import sleep
from urllib.parse import quote

import numpy as np
import pandas as pd
from PIL import Image
import requests


DATASET = "https://huggingface.co/datasets/saluslab/Rail-VIVID/resolve/"
REVISION = "5fbbc49ca795296c7fb3fd6ee55a3cae2bb01410"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifests(artifacts):
    for fold in (1, 2, 3):
        run = artifacts / "experiments" / f"fold{fold}_rf_s42" / "evaluations" / "test_clean"
        split = json.loads((run / "provenance.json").read_text())["split_fingerprint"]
        folder = artifacts / "railvivid_v1" / "splits" / split[:20]
        path = folder / "manifest.csv"
        ready = json.loads((folder / "READY.json").read_text())
        if digest(path) != ready["manifest_sha256"]:
            raise ValueError(f"Manifest checksum differs for fold {fold}")
        yield fold, split, pd.read_csv(path, float_precision="round_trip")


def select_frames(artifacts):
    bags, covers, contexts = [], defaultdict(set), []
    for fold, split, windows in manifests(artifacts):
        if windows.groupby("run_id").partition.nunique().max() != 1:
            raise ValueError(f"Fold {fold} reuses runs across partitions")
        for window in windows.itertuples():
            ids = json.loads(window.candidate_frame_ids)
            offsets = json.loads(window.candidate_offsets_m)
            if not ids or any(not frame.startswith(window.run_id + "/") for frame in ids):
                raise ValueError(f"Invalid frame bag for {window.window_id}")
            pairs = list(zip(ids, offsets, strict=True))
            row = len(bags)
            bags.append(pairs)
            contexts.append((fold, split, window.window_id))
            for frame in ids:
                covers[frame].add(row)

    # A deterministic set cover reduces downloads without using anomaly labels.
    remaining = set(range(len(bags)))
    queue = [(-len(indices), frame) for frame, indices in covers.items()]
    heapq.heapify(queue)
    selected = set()
    while remaining:
        previous, frame = heapq.heappop(queue)
        covered = covers[frame] & remaining
        if -previous != len(covered):
            heapq.heappush(queue, (-len(covered), frame))
            continue
        if not covered:
            raise RuntimeError("Could not cover the published camera cohort")
        selected.add(frame)
        remaining.difference_update(covered)

    records = []
    for (fold, split, window), pairs in zip(contexts, bags, strict=True):
        frame, offset = min((pair for pair in pairs if pair[0] in selected),
                            key=lambda pair: (abs(pair[1]), pair[0]))
        records.append((fold, split, window, frame, offset))
    return pd.DataFrame(records, columns=["fold", "split_fingerprint", "window_id", "frame_id", "offset_m"])


def fetch(frame, output):
    destination = output / "images" / frame
    if not destination.is_file():
        for attempt in range(3):
            try:
                url = f"{DATASET}{REVISION}/{quote(frame, safe='/')}"
                response = requests.get(url, timeout=(10, 30))
                response.raise_for_status()
                data = response.content
                with Image.open(BytesIO(data)) as image:
                    image.verify()
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(".part")
                temporary.write_bytes(data)
                temporary.replace(destination)
                break
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise
                sleep(attempt + 1)
    return frame, digest(destination)


def embed(frames, image_root, destination, device):
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(5)
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    transform = weights.transforms()

    def load(frame):
        with Image.open(image_root / frame) as original:
            original.draft("RGB", (768, 432))
            image = original.convert("RGB")
        w, h = image.size
        # A geometric crop focused on the near track. This is not a pixel mask.
        lower = image.crop((round(.18 * w), round(.48 * h), round(.92 * w), h))
        # Square resize preserves the declared region through the encoder transform.
        return [transform(region.resize((256, 256), Image.Resampling.BILINEAR))
                for region in (image, lower)]

    full, lower = [], []
    with ThreadPoolExecutor(max_workers=6) as workers, torch.inference_mode():
        for start in range(0, len(frames), 24):
            pair = list(workers.map(load, frames[start:start + 24]))
            batch = torch.stack([tensor for images in pair for tensor in images])
            result = model(batch.to(device)).cpu().numpy()
            full.extend(result[::2])
            lower.extend(result[1::2])
            if (start // 24) % 12 == 0:
                print(f"Embedded {min(start + 24, len(frames))}/{len(frames)} images", flush=True)
    np.savez_compressed(destination / "embeddings.npz", frame_ids=np.array(frames),
                        full=np.asarray(full), lower_track_crop=np.asarray(lower))
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    return digest(checkpoint)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--images-root", type=Path, help="Use existing raw images organized by dataset run and frame path")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assignments = select_frames(args.artifacts)
    assignments.to_csv(args.output / "frame_assignments.csv", index=False)
    frames = sorted(assignments.frame_id.unique())
    print(f"Selected {len(frames)} images for {len(assignments)} fold-window assignments", flush=True)
    if args.images_root:
        image_root = args.images_root
        missing = [frame for frame in frames if not (image_root / frame).is_file()]
        if missing:
            parser.error(f"{len(missing)} selected frames are missing from --images-root; first missing: {missing[0]}")
        def fetch_image(frame):
            return frame, digest(image_root / frame)
    else:
        image_root = args.output / "images"
        fetch_image = partial(fetch, output=args.output)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        records = []
        for index, record in enumerate(workers.map(fetch_image, frames), 1):
            records.append(record)
            if index % 100 == 0:
                print(f"Verified {index}/{len(frames)} images", flush=True)
    pd.DataFrame(records, columns=["frame_id", "sha256"]).to_csv(args.output / "image_hashes.csv", index=False)
    checkpoint = embed(frames, image_root, args.output, args.device)
    protocol = {
        "dataset_revision": REVISION,
        "weights": "torchvision ResNet18_Weights.IMAGENET1K_V1",
        "weights_sha256": checkpoint,
        "image_source": "local media with recorded per-frame hashes" if args.images_root else "pinned dataset revision",
        "inference_device": args.device,
        "selection": "Greedy set cover on each published nominal candidate bag, then closest selected candidate by absolute nominal offset",
        "crop": "normalized x=[0.18, 0.92], y=[0.48, 1.0]; fixed geometry, not an annotated rail mask",
        "images": len(frames),
        "sha256": {name: digest(args.output / name)
                   for name in ("frame_assignments.csv", "image_hashes.csv", "embeddings.npz")},
    }
    (args.output / "prepare_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
