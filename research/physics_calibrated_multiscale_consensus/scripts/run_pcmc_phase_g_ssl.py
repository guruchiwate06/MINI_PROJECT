"""PCMC Phase G: Conditional Inductive Self-Supervised Feasibility Probe on RTX 5070 (DEV Only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "model_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model_training"))

from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_PCMC_PRIVATE,
    DEFAULT_WAVEFORMS,
    FOLDS,
    PCMC_EVIDENCE_DIR,
    SEEDS,
    evaluate_score_table_modes,
    load_pcmc_window_splits,
    query_gpu_telemetry,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from run_track_ot_v2 import configure
from v2_models import inner_partitions

CLEAN_CH_IDX = [0, 2, 3, 4, 5]  # Exclude documented noisy Ch2


class MaskedWaveformEncoder(nn.Module):
    """Compact inductive 1D masked-patch autoencoder trained purely unlabeled on outer-train waveforms."""

    def __init__(self, in_ch: int = 5, emb_dim: int = 16) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(in_ch, 16, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(16, 24, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv1d(24, emb_dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(emb_dim, 24, kernel_size=5, stride=2, padding=2, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(24, 16, kernel_size=7, stride=4, padding=3, output_padding=3),
            nn.GELU(),
            nn.ConvTranspose1d(16, in_ch, kernel_size=9, stride=4, padding=4, output_padding=1),
        )

    def forward_embed(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        # Pool mean + std across time cleanly -> (B, 2*emb_dim)
        return torch.cat([z.mean(dim=-1), z.std(dim=-1, unbiased=False)], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x)
        recon = self.dec(z)[:, :, : x.shape[-1]]
        return recon, torch.cat([z.mean(dim=-1), z.std(dim=-1, unbiased=False)], dim=1)


def _load_windows_tensor(df: pd.DataFrame, run_cache: dict[str, np.ndarray]) -> np.ndarray:
    """Extract per-window DC-removed, per-run-MAD-normalized 5-channel (N, 5, 1000) float32 tensor."""
    n = len(df)
    out = np.empty((n, len(CLEAN_CH_IDX), 1000), dtype=np.float32)
    rids = df["run_id"].to_numpy()
    starts = df["start_idx"].to_numpy(np.int64)
    for rid in np.unique(rids):
        arr = run_cache[str(rid)]
        # Robust per-run channel MAD scale computed strictly within traversal (unlabeled!)
        ch_sub = arr[:, CLEAN_CH_IDX].astype(np.float32)
        ch_med = np.median(ch_sub, axis=0, keepdims=True)
        ch_mad = np.maximum(1e-4, np.median(np.abs(ch_sub - ch_med), axis=0, keepdims=True))
        m = np.flatnonzero(rids == rid)
        for i_w in m:
            s0 = int(starts[i_w])
            seg = (ch_sub[s0 : s0 + 1000] - ch_med) / ch_mad
            out[i_w] = np.clip(seg.T, -10.0, 10.0)
    return out


def main() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    ef_sum = pd.read_json(PCMC_EVIDENCE_DIR / "phase_ef_summary.json", typ="series").to_dict() if (PCMC_EVIDENCE_DIR / "phase_ef_summary.json").exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Phase G SSL Probe on {device} ({query_gpu_telemetry()})", flush=True)

    windows_df = pd.read_csv(DEFAULT_ARTIFACTS / "railvivid_v1" / "windows.csv")
    run_cache = {
        str(rid): np.asarray(np.load(DEFAULT_WAVEFORMS / "runs" / str(rid) / "acceleration.npy"), dtype=np.float32)
        for rid in sorted(windows_df["run_id"].unique())
    }

    ssl_rows = []
    # Run once per outer fold with seed=42 for crisp inductive representation probe strictly on DEV (never opens test!)
    for fold in FOLDS:
        seed = 42
        torch.manual_seed(1000 + fold)
        np.random.seed(1000 + fold)
        tr_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_train_oof.pkl")
        oo, va, _ = load_pcmc_window_splits(fold, seed)
        tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        va_sids = set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        str_df = sites.loc[sites["id"].isin(tr_sids)].copy()
        sva_df = sites.loc[sites["id"].isin(va_sids)].copy()

        X_tr_raw = torch.from_numpy(_load_windows_tensor(tr_full, run_cache)).to(device)
        X_oo_raw = torch.from_numpy(_load_windows_tensor(oo, run_cache)).to(device)
        X_va_raw = torch.from_numpy(_load_windows_tensor(va, run_cache)).to(device)

        model = MaskedWaveformEncoder(in_ch=len(CLEAN_CH_IDX), emb_dim=16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        bs = 256
        n_tr = X_tr_raw.shape[0]

        # Strictly unlabeled masked contiguous chunk reconstruction (25 epochs ~ 2s/fold on RTX 5070)
        model.train()
        for ep in range(25):
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, bs):
                xb = X_tr_raw[perm[i : i + bs]]
                x_masked = xb.clone()
                # Mask two 60-sample (30 ms) segments per window
                s1 = int(torch.randint(0, 880, (1,)).item())
                s2 = int(torch.randint(0, 880, (1,)).item())
                x_masked[:, :, s1 : s1 + 60] = 0.0
                x_masked[:, :, s2 : s2 + 60] = 0.0
                recon, _ = model(x_masked)
                loss = ((recon[:, :, s1 : s1 + 60] - xb[:, :, s1 : s1 + 60]) ** 2).mean() + (
                    (recon[:, :, s2 : s2 + 60] - xb[:, :, s2 : s2 + 60]) ** 2
                ).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            Z_tr = model.forward_embed(X_tr_raw).cpu().numpy()
            Z_oo = model.forward_embed(X_oo_raw).cpu().numpy()
            Z_va = model.forward_embed(X_va_raw).cpu().numpy()

        # Linear probe strictly on complementary inner-folds for OOF + full train for Val
        oof_mask = tr_full["inner_fold"].to_numpy(int) >= 0
        p_oo_ssl = np.zeros(len(tr_full), dtype=float)
        parts = list(inner_partitions(tr_full, str_df))
        y_tr_all = tr_full["label"].to_numpy(int)
        elig_tr = tr_full["eligible_supervised"].to_numpy(bool) & np.isin(y_tr_all, (0, 1))
        for _, (itr, iva) in enumerate(parts):
            em = elig_tr[itr]
            sc = StandardScaler().fit(Z_tr[itr][em])
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
            clf.fit(sc.transform(Z_tr[itr][em]), y_tr_all[itr][em])
            p_oo_ssl[iva] = clf.predict_proba(sc.transform(Z_tr[iva]))[:, 1]
        p_oo_ssl_sub = p_oo_ssl[oof_mask]

        sc_f = StandardScaler().fit(Z_tr[elig_tr])
        clf_f = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed)
        clf_f.fit(sc_f.transform(Z_tr[elig_tr]), y_tr_all[elig_tr])
        p_va_ssl = clf_f.predict_proba(sc_f.transform(Z_va))[:, 1]

        # Compare linear probe window AUC + recovery vs rf18_ens9 and 0.85*ens9 + 0.15*ssl on DEV!
        s_oo = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_oof_stab.pkl")["p_ens9_mean"].to_numpy()
        s_va = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_va_stab.pkl")["p_ens9_mean"].to_numpy()

        el_oo = oo["eligible_supervised"].to_numpy(bool) & np.isin(oo["label"].to_numpy(int), (0, 1))
        y_oo = oo.loc[el_oo, "label"].to_numpy(int)
        el_va = va["eligible_supervised"].to_numpy(bool) & np.isin(va["label"].to_numpy(int), (0, 1))
        y_va = va.loc[el_va, "label"].to_numpy(int)

        for tag_m, p_o_m, p_v_m in (
            ("ssl_linear_only", p_oo_ssl_sub, p_va_ssl),
            ("rf18_ens9", s_oo, s_va),
            ("blend_85_ens9_15_ssl", 0.85 * s_oo + 0.15 * p_oo_ssl_sub, 0.85 * s_va + 0.15 * p_va_ssl),
        ):
            r_v1 = evaluate_score_table_modes(va, p_v_m, sva_df, radius_m=10.0, refine_centroid_m=2.5, budget=1)
            r_o3 = evaluate_score_table_modes(oo, p_o_m, str_df, radius_m=10.0, refine_centroid_m=2.5, budget=3)
            ssl_rows.append(
                dict(
                    fold=fold,
                    model=tag_m,
                    oof_win_auc=round(float(roc_auc_score(y_oo, p_o_m[el_oo])), 4),
                    oof_win_ap=round(float(average_precision_score(y_oo, p_o_m[el_oo])), 4),
                    val_win_auc=round(float(roc_auc_score(y_va, p_v_m[el_va])), 4),
                    val_k1_hits=r_v1["peak_scaff_greedy"],
                    val_k1_opps=r_v1["peak_scaff_opps"],
                    oof_k3_hits=r_o3["peak_scaff_greedy"],
                    oof_k3_opps=r_o3["peak_scaff_opps"],
                )
            )

    ssl_df = pd.DataFrame(ssl_rows)
    agg = (
        ssl_df.groupby("model", as_index=False)
        .agg(
            mean_oof_win_auc=("oof_win_auc", "mean"),
            mean_oof_win_ap=("oof_win_ap", "mean"),
            mean_val_win_auc=("val_win_auc", "mean"),
            val_k1_hits=("val_k1_hits", "sum"),
            val_k1_opps=("val_k1_opps", "sum"),
            oof_k3_hits=("oof_k3_hits", "sum"),
            oof_k3_opps=("oof_k3_opps", "sum"),
        )
    )
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_g_ssl_dev.csv", agg)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_g_ssl_folds_dev.csv", ssl_df)
    write_json_lf(
        PCMC_EVIDENCE_DIR / "phase_g_summary.json",
        {
            "device": str(device),
            "prior_phase_ef_gate": ef_sum,
            "gpu_telemetry": query_gpu_telemetry(),
            "elapsed_seconds": stop_timer(t0),
        },
    )
    print(f"Phase G SSL probe on {device} done in {stop_timer(t0):.2f}s")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
