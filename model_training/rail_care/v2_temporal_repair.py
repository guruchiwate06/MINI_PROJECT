"""Matched training controls for the V2 temporal repair."""

import math
import os
import sys
from time import perf_counter

from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
import numpy as np

from run_fusion import TRAINING
from v2_models import make_tcn


def training_labels(frame):
    if not frame.partition.eq("train").all() or not np.array_equal(frame.index, np.arange(len(frame))):
        raise ValueError("Training requires aligned outer-train rows")
    keep = np.flatnonzero(frame.eligible_supervised & frame.label.isin((0, 1)))
    y = frame.label.to_numpy(dtype=np.float32)
    positives = int(y[keep].sum())
    negatives = len(keep) - positives
    if min(positives, negatives) < 1:
        raise ValueError("Both eligible training classes are required")
    return keep, y, positives, negatives


def model_for(architecture, channels):
    from torch import nn

    if architecture == "compact":
        return make_tcn(channels)
    if architecture in ("compact_skip", "compact_long"):
        class CompactControl(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = make_tcn(channels)
                if architecture == "compact_long":
                    for branch, dilation in zip(self.model.branches, (1, 7, 22), strict=True):
                        branch[0].dilation = (dilation,)
                        branch[0].padding = (2 * dilation,)

            def forward(self, x):
                import torch

                stem = self.model.stem(x)
                blocks = [branch(stem) for branch in self.model.branches]
                if architecture == "compact_skip":
                    blocks = [block + stem[:, :8] for block in blocks]
                return self.model.head(torch.cat(
                    [stat for block in blocks for stat in (block.mean(-1), block.amax(-1))], dim=1
                )).squeeze(-1)

        return CompactControl()
    if architecture not in ("historical", "narrow"):
        raise ValueError(f"Unknown encoder {architecture}")
    # The bounded replay and the training package occupy separate namespaces.
    for path in (str(TRAINING.parent), str(TRAINING)):
        if path not in sys.path:
            sys.path.insert(0, path)
    from model_training.railvivid.models import TemporalEncoder

    width, embedding = (64, 128) if architecture == "historical" else (24, 48)
    encoder = TemporalEncoder(channels, width, 4, 7, embedding, .2)
    # Preserve the historical pooling bins while avoiding the nondeterministic CUDA backward kernel.
    class DeterministicPool(nn.Module):
        def forward(self, tensor):
            import torch

            length = tensor.shape[-1]
            values = [tensor[..., i * length // 16:((i + 1) * length + 15) // 16].mean(-1)
                      for i in range(16)]
            return torch.stack(values, dim=-1)

    encoder.net[-1] = DeterministicPool()
    return nn.Sequential(encoder, nn.Linear(embedding, 1), nn.Flatten(0))


def moments(waveform):
    return (waveform.mean(axis=(0, 2), dtype=np.float64).astype("float32"),
            waveform.std(axis=(0, 2), dtype=np.float64).clip(1e-6).astype("float32"))


def prepare_wave(waveform, mean, scale, device):
    import torch

    if waveform.ndim != 3 or not np.isfinite(waveform).all():
        raise ValueError("Expected finite aligned waveform windows")
    return torch.as_tensor((waveform - mean[None, :, None]) / scale[None, :, None], device=device)


def logits(model, wave):
    import torch

    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch).float() for batch in wave.split(128)]).cpu().numpy()


def diagnostics(labels, logit):
    known = np.isin(labels, (0, 1))
    y, x = np.asarray(labels)[known], np.asarray(logit)[known]
    if not np.isfinite(x).all() or set(y) != {0, 1}:
        raise ValueError("Expected finite binary-labeled predictions")
    p = expit(x)
    pos, neg = x[y == 1], x[y == 0]
    return dict(ap=average_precision_score(y, p), auc=roc_auc_score(y, p), logit_std=float(x.std()),
                positive_fraction=float(y.mean()), positive_mean=float(expit(pos).mean()),
                negative_mean=float(expit(neg).mean()), positive_loss=float(np.logaddexp(0, -pos).mean()),
                negative_loss=float(np.logaddexp(0, neg).mean()),
                tp=int((pos >= 0).sum()), fn=int((pos < 0).sum()),
                tn=int((neg < 0).sum()), fp=int((neg >= 0).sum()))


def checkpoint_state(path, identity, *, device):
    import torch

    record = torch.load(path, map_location=device, weights_only=True)
    if record["identity"] != identity:
        raise ValueError(f"Checkpoint lineage mismatch for {path.name}")
    return record


def fit(frame, waveform, target_waveform, target_labels, arch, treatment, epochs, seed, device, path,
        identity, *, monitor=True):
    import torch
    from torch.nn import functional as F

    if len(frame) != len(waveform) or len(target_waveform) != len(target_labels):
        raise ValueError("Waveforms and labels have different row counts")
    if treatment not in ("bce", "weighted", "oversampled") or min(epochs) <= 0:
        raise ValueError("Unknown loss treatment or invalid epoch budget")
    keep, labels, positives, negatives = training_labels(frame)
    mean, scale = moments(waveform)
    wave = prepare_wave(waveform, mean, scale, device)
    target = prepare_wave(target_waveform, mean, scale, device)
    labels_tensor = torch.as_tensor(labels, device=device)
    factor = negatives / positives if treatment == "weighted" else 1.0
    pos_weight = torch.tensor(factor, device=device)
    torch.manual_seed(seed)
    model = model_for(arch, waveform.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    peak, train_seconds, curves, predictions = 0, 0.0, [], {}
    first = 0
    if path.exists():
        prior = checkpoint_state(path, identity, device=device)
        first = int(prior["epoch"])
        model.load_state_dict(prior["state"])
        optimizer.load_state_dict(prior["optimizer"])
        scaler.load_state_dict(prior["scaler"])
        curves, train_seconds, peak = prior["curves"], prior["train_seconds"], prior["peak"]
        predictions = {int(epoch): score.cpu().numpy() for epoch, score in prior["predictions"].items()}
    for epoch in range(first + 1, max(epochs) + 1):
        started = perf_counter()
        draw = seed + 1031 * (epoch - 1)
        rng = np.random.default_rng(draw)
        torch.manual_seed(draw)
        model.train()
        weights = np.where(labels[keep] == 1, .5 / positives, .5 / negatives)
        indices = (rng.choice(keep, size=len(keep), replace=True, p=weights)
                   if treatment == "oversampled" else rng.permutation(keep))
        gradients, steps, losses = [], [], []
        if amp:
            torch.cuda.reset_peak_memory_stats()
        for ids in np.array_split(indices, max(1, len(indices) // 128)):
            optimizer.zero_grad(set_to_none=True)
            earlier = [parameter.detach().clone() for parameter in model.parameters()] if monitor else []
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                pred = model(wave[ids])
                loss = F.binary_cross_entropy_with_logits(pred, labels_tensor[ids], pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss in {arch}/{treatment}, epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if monitor:
                gradients.append(float(torch.linalg.vector_norm(torch.stack(
                    [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]))))
                losses.append(float(loss.detach()))
            scaler.step(optimizer)
            scaler.update()
            if monitor:
                steps.append(float(torch.linalg.vector_norm(torch.stack(
                    [(p.detach() - start).float().norm() for p, start in zip(model.parameters(), earlier)]))))
        if amp:
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated())
        train_seconds += perf_counter() - started
        if monitor:
            train_metrics = diagnostics(labels[keep], logits(model, wave[keep]))
            valid_metrics = diagnostics(target_labels, logits(model, target))
            curves.append(dict(epoch=epoch, loss=float(np.mean(losses)),
                               median_grad_norm=float(np.median(gradients)),
                               median_step_norm=float(np.median(steps)),
                               **{f"train_{key}": value for key, value in train_metrics.items()},
                               **{f"validation_{key}": value for key, value in valid_metrics.items()}))
        if epoch in epochs:
            predictions[epoch] = logits(model, target)
            snapshot = path.with_stem(f"{path.stem}_e{epoch}")
            temp_snapshot = snapshot.with_suffix(".tmp")
            torch.save(dict(identity=identity, epoch=epoch, state=model.state_dict()), temp_snapshot)
            os.replace(temp_snapshot, snapshot)
        if epoch in epochs or epoch % 4 == 0:
            temp = path.with_suffix(".tmp")
            torch.save(dict(identity=identity, epoch=epoch, state=model.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), curves=curves, train_seconds=train_seconds, peak=peak,
                            predictions={e: torch.from_numpy(x) for e, x in predictions.items()}), temp)
            os.replace(temp, path)
    started = perf_counter()
    result = logits(model, target)
    inference = perf_counter() - started
    np.testing.assert_allclose(result, predictions[max(epochs)], rtol=1e-4, atol=1e-5)
    return predictions, curves, dict(parameters=sum(p.numel() for p in model.parameters()),
                                     train_seconds=train_seconds, inference_seconds=inference,
                                     peak_cuda_bytes=peak, positives=positives, negatives=negatives,
                                     positive_weight=factor)


def predict_snapshot(path, identity, arch, train_wave, target_wave, device):
    model = model_for(arch, train_wave.shape[1]).to(device)
    model.load_state_dict(checkpoint_state(path, identity, device=device)["state"])
    mean, scale = moments(train_wave)
    return logits(model, prepare_wave(target_wave, mean, scale, device))


def probability(logit, treatment, positives, negatives):
    # Both weighted BCE and balanced resampling change the training prior.
    shift = math.log(negatives / positives) if treatment != "bce" else 0.0
    return expit(logit - shift)
