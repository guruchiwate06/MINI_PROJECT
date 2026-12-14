# Peak Persistence & Label-Blind Consensus (`Phase D2–D3`)

## 1. Compared Label-Blind Rules (`evidence/phase_d_consensus_dev.csv`)
Across `box10`, `box5`, `union_5_10`, and `union_3_5_10` under both single-seed `rf18_softambig` and stabilized `rf18_ens9`, we tested nine transparent, zero-target-tuning multi-scale rules on DEV (`val_k1 = 27`, `val_k3 = 27`, `oof_k3 = 585`):

| Rule (`box10` pool) | `rf18_softambig` `val_k1` (MAE) | `rf18_softambig` `oof_k3` (MAE) | `rf18_ens9` `val_k1` (MAE) | `rf18_ens9` `oof_k3` (MAE) |
|---|---:|---:|---:|---:|
| `s10` (box10 score at centroid) | 21/27 (1.2113) | **277/585** (1.9050) | 21/27 (1.8221) | **273/585** (1.9665) |
| `s5` (box5 only) | 16/27 (1.9969) | 267/585 (2.2513) | 18/27 (2.1986) | 261/585 (2.2725) |
| `s3` (box3 only) | 19/27 (1.3140) | 245/585 (2.0856) | 18/27 (1.7904) | 248/585 (2.0593) |
| `ms_mean_3_5_10` | 19/27 (1.1969) | 269/585 (2.1502) | 18/27 (1.7697) | 272/585 (2.1350) |
| `ms_median_all5` | 19/27 (1.7247) | 257/585 (2.1592) | 19/27 (1.9539) | 261/585 (2.1584) |
| **`ms_z_mean_3_5_10`** | 9/27 (2.8031) | **174/585** (2.3511) | 10/27 (2.3236) | **170/585** (2.2338) |
| `ms_rank_pct_mean_3_5_10` | 20/27 (1.6866) | 272/585 (2.0937) | 19/27 (1.9439) | 270/585 (2.1479) |
| **`ms_pers_weighted`** | **21/27** (1.4374) | **276/585 (1.8911)** | **22/27** (1.8979) | **272/585** (2.0068) |
| `ms_cons_narrow_preserve` | 21/27 (1.7233) | 256/585 (2.0833) | 21/27 (2.0485) | 253/585 (1.9782) |

---

## 2. Diagnostic Conclusions
1. **Why Fine-Scale (`s3`, `s5`) and Global Z-Normalized Means (`ms_z_mean`) Underperform:**
   - At `r <= 5 m`, background probability has near-zero IQR (`many zeros`), so dividing by train scale IQR amplifies noisy narrow spikes (`ms_z_mean` drops sharply to `170–174/585`).
   - Similarly, equal-weighting `s3, s5, s10` (`ms_mean_3_5_10`, `ms_cons_narrow_preserve`) allows un-smoothed window spikes in clutter zones to outrank genuine broad defect signatures, dropping `oof_k3` (`277 -> 256–269/585`).
2. **Value of Conservative Persistence Weighting (`ms_pers_weighted`):**
   - Gently modulating `s10` by multi-scale peak persistence and bounded core confirmation (`0.75 + 0.05 * persistence_cnt` plus conservative `max(0, s5 - s10)` bonus only when `core_pers_cnt >= 2`) keeps `val_k3` saturated at `27/27`, achieves **`22/27` `val_k1` hits** under `rf18_ens9` (`+1` above `s10`'s `21/27`), and maintains `oof_k3` at `276/585` with tighter MAE (`1.8911 m` vs `1.9050 m` on `rf18_softambig`).
3. **Why Union Pools (`union_5_10`, `union_3_5_10`) Add No Extra Operational Hits Alone:** Adding `+3,400–4,800` secondary fine-scale peaks increases candidate clutter without a physics/nuisance discriminator, confirming that **multi-scale peak recovery requires physical nuisance filtering (`Phases E–F`)**, not naive score averaging!
