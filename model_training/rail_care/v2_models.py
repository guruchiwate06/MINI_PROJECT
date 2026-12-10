"""Vibration-only models and development-only cross-fitting for Rail-VIVID."""

from itertools import product
import os
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def inner_partitions(frame, sites, guard=20.0):
    """Hold out both a traversal group and an entire group of site sectors."""
    if not frame.partition.eq("train").all() or not frame.index.equals(
            frame.reset_index(drop=True).index):
        raise ValueError("Cross-fitting requires a zero-indexed outer train partition")
    ordered = sites.sort_values("chainage_m")
    coords = ordered.chainage_m.to_numpy()
    boundaries = (coords[1:] + coords[:-1]) / 2
    ids = ordered.id.to_numpy()
    train_sites = set(frame.loc[frame.label.eq(1), "site_id"])
    held_site_groups = [set(sorted(train_sites)[bucket::2]) for bucket in (0, 1)]
    runs = sorted(frame.run_id.unique())
    if len(runs) < 4 or min(map(len, held_site_groups)) < 2:
        raise ValueError("Too few runs or sites for joint cross-fitting")
    held_run_groups = [set(runs[bucket::2]) for bucket in (0, 1)]
    lower = frame.support_min_m.to_numpy()
    upper = frame.support_max_m.to_numpy()
    center = np.searchsorted(boundaries, frame.chainage_m)
    for held_runs, held_sites in product(held_run_groups, held_site_groups):
        sectors_held = np.isin(ids, list(held_sites))
        changes = boundaries[sectors_held[1:] != sectors_held[:-1]]
        safe = ~((lower[:, None] - guard <= changes) & (changes <= upper[:, None] + guard)).any(1)
        held_sector = sectors_held[center]
        held_run = frame.run_id.isin(held_runs).to_numpy()
        fit = np.flatnonzero(safe & ~held_run & ~held_sector)
        predict = np.flatnonzero(safe & held_run & held_sector)
        if any(set(frame.label.iloc[ix]) & {0, 1} != {0, 1} for ix in (fit, predict)):
            raise ValueError("Joint inner holdout lacks an eligible binary class")
        if set(frame.iloc[fit].loc[lambda f: f.label.eq(1), "site_id"]) & held_sites:
            raise ValueError("Inner training has a held-out physical site")
        if set(frame.iloc[predict].loc[lambda f: f.label.eq(1), "site_id"]) - held_sites:
            raise ValueError("An inner prediction has a positive from a different sector")
        yield fit, predict


def make_rf(seed):
    return RandomForestClassifier(n_estimators=128, min_samples_leaf=4, max_depth=12,
                                  class_weight="balanced_subsample", n_jobs=4, random_state=seed)


def fit_stack(frame, scores):
    if not frame.partition.eq("train").all() or len(frame) != len(scores):
        raise ValueError("Stacking accepts outer train cross-fit predictions only")
    eligible = frame.eligible_supervised.to_numpy() & frame.label.isin((0, 1)).to_numpy()
    eligible &= np.isfinite(scores).all(axis=1)
    if set(frame.label[eligible]) != {0, 1}:
        raise ValueError("OOF stacking must observe both classes")
    return LogisticRegression(C=1.0, max_iter=1000).fit(scores[eligible], frame.label[eligible]), int(eligible.sum())


def waves(root, frame, channels):
    """Read only specified windows and preserve absolute sensor amplitude."""
    indices = np.asarray(channels) - 1
    starts = frame.start_idx.to_numpy(dtype=int)
    ends = frame.end_idx.to_numpy(dtype=int)
    lengths = np.unique(ends - starts)
    if len(lengths) != 1 or lengths[0] <= 0:
        raise ValueError("Expected one positive fixed window length")
    result = np.empty((len(frame), len(channels), lengths[0]), dtype=np.float32)
    for run, rows in frame.groupby("run_id").indices.items():
        raw = np.load(root / "runs" / run / "acceleration.npy", mmap_mode="r", allow_pickle=False)
        if raw.ndim != 2 or raw.shape[1] <= max(indices):
            raise ValueError(f"Invalid waveform channels for {run}")
        for row in rows:
            if not 0 <= starts[row] < ends[row] <= len(raw):
                raise ValueError(f"Window outside native samples for {run}")
            result[row] = raw[starts[row]:ends[row], indices].T
    if not np.isfinite(result).all():
        raise ValueError("Waveforms contain nonfinite samples")
    return result


def spatial_pairs(frame, sites, seed, *, background=False):
    """One equal-weight sampled near/far pair per eligible site and traversal."""
    site_coords = sites.set_index("id").chainage_m
    rng = np.random.default_rng(seed)
    near_rows, far_rows = [], []
    for _, run in frame.groupby("run_id", sort=True):
        for site in sorted(set(run.loc[run.eligible_supervised & run.label.eq(1), "site_id"])):
            distance = (run.chainage_m - site_coords.loc[site]).abs()
            near = run.eligible_supervised & run.label.eq(1) & run.site_id.eq(site) & distance.le(5.0)
            if background:
                far = run.eligible_supervised & run.label.eq(0) & distance.gt(20.0)
            else:
                far = run.label.ne(1) & distance.gt(5.0) & distance.le(20.0)
            if near.any() and far.any():
                near_rows.append(rng.choice(run.index[near]))
                far_rows.append(rng.choice(run.index[far]))
    if not near_rows:
        raise ValueError("No eligible training site/traversal pairs for ranking")
    return np.asarray(near_rows), np.asarray(far_rows)


def make_tcn(channels, *, multiscale=True):
    import torch
    from torch import nn

    class VibrationTCN(nn.Module):
        def __init__(self):
            super().__init__()
            # Receptive fields of 21, 53 and 117 native samples after a stride-4 stem.
            self.stem = nn.Sequential(nn.Conv1d(channels, 16, 5, stride=4, padding=2), nn.GELU())
            dilations = (1, 3, 7) if multiscale else (1, 1, 1)
            self.branches = nn.ModuleList(
                nn.Sequential(nn.Conv1d(16, 16, 5, dilation=d, padding=2 * d, groups=16),
                              nn.GELU(), nn.Conv1d(16, 8, 1), nn.GELU())
                for d in dilations
            )
            self.head = nn.Linear(48, 1)

        def forward(self, wave):
            stem = self.stem(wave)
            encoded = [branch(stem) for branch in self.branches]
            return self.head(torch.cat(
                [pool for branch in encoded for pool in (branch.mean(-1), branch.amax(-1))], dim=1
            )).squeeze(-1)

    return VibrationTCN()


def fit_tcn(frame, waveform, sites, seed, objective, cfg, device, checkpoint, identity):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torch.nn import functional as F

    if not frame.partition.eq("train").all() or not frame.index.equals(
            frame.reset_index(drop=True).index) or len(frame) != len(waveform):
        raise ValueError("Temporal fitting requires only aligned outer train rows")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    amp = device == "cuda"
    if amp:
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    model = make_tcn(waveform.shape[1], multiscale=objective != "single_scale").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    labeled = np.flatnonzero(frame.eligible_supervised & frame.label.isin((0, 1)))
    counts = frame.iloc[labeled].loc[lambda f: f.label.eq(1), "site_id"].value_counts()
    weights = np.ones(len(frame), dtype=np.float32)
    if objective not in ("bce", "single_scale"):
        positive = frame.eligible_supervised & frame.label.eq(1)
        weights[positive] = positive.sum() / len(counts) / frame.loc[positive, "site_id"].map(counts)
    mean = waveform.mean(axis=(0, 2), dtype=np.float64).astype("float32")
    scale = waveform.std(axis=(0, 2), dtype=np.float64).clip(1e-6).astype("float32")
    wave = torch.as_tensor((waveform - mean[None, :, None]) / scale[None, :, None], device=device)
    targets = torch.as_tensor(frame.label.to_numpy(dtype=np.float32), device=device)
    weight = torch.as_tensor(weights, device=device)
    first_epoch, train_s, peak_bytes = 0, 0.0, 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"Checkpoint lineage mismatch at {checkpoint.name}")
        model.load_state_dict(saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        first_epoch, train_s, peak_bytes = saved["epoch"], saved["train_s"], saved["peak_bytes"]
    ranked = objective in ("local_rank", "background_rank")
    for epoch in range(first_epoch, cfg["epochs"]):
        rng = np.random.default_rng(seed + 1031 * epoch)
        batches = np.array_split(rng.permutation(labeled), max(1, len(labeled) // cfg["batch_size"]))
        if ranked:
            near, far = spatial_pairs(frame, sites, seed + 1031 * epoch,
                                      background=objective == "background_rank")
            rank_batches = np.array_split(rng.permutation(len(near)), len(batches))
        for batch_number, rows in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(wave[rows]), targets[rows], weight[rows])
                if ranked and len(rank_batches[batch_number]):
                    pair_idx = rank_batches[batch_number]
                    logits = model(wave[np.r_[near[pair_idx], far[pair_idx]]]).float()
                    close, far_score = logits.chunk(2)
                    loss = loss + cfg["ranking_weight"] * F.softplus(
                        cfg["margin"] + far_score - close).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite temporal objective")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        if amp:
            torch.cuda.synchronize()
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated())
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(), optimizer=optimizer.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch + 1, identity=identity,
                        train_s=train_s + perf_counter() - started, peak_bytes=peak_bytes), temporary)
        os.replace(temporary, checkpoint)
    elapsed = train_s + (perf_counter() - started if first_epoch < cfg["epochs"] else 0)
    return model.eval(), mean, scale, dict(parameters=sum(p.numel() for p in model.parameters()),
                                           train_s=elapsed, peak_gpu_bytes=peak_bytes)


def predict_tcn(model, mean, scale, waveform, device):
    import torch

    started = perf_counter()
    with torch.inference_mode():
        batches = [torch.from_numpy(batch).to(device) for batch in
                   np.array_split((waveform - mean[None, :, None]) / scale[None, :, None],
                                  max(1, (len(waveform) + 255) // 256))]
        probability = torch.cat([model(batch).sigmoid() for batch in batches]).cpu().numpy()
    return probability, perf_counter() - started
