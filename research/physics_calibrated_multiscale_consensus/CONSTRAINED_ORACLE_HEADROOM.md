# Constrained Oracle Headroom (`Phase D4`, Three-Tier Analysis)

> **[NONDEPLOYABLE DIAGNOSTIC DISCLOSURE]:** All oracle quantities below inspect ground-truth site positions and **CANNOT BE DEPLOYED** operationally. Pool availability (`Tier 1`) and constrained combinatorial optima (`Tier 2`) serve exclusively as diagnostic upper bounds to separate candidate extraction gaps from budget/spacing limits (`K=3`, `>20 m`) and ranking failure (`Tier 3`).

---

## 1. Strict Separation of the Three Quantities (`evidence/phase_d_oracle_headroom_dev.csv`)

On DEV (`train_inner_oof` `585` site-traversal opportunities across `9` fold-seeds; `outer_val` `27` opportunities):

| Detector Source | Candidate Pool | DEV OOF Candidates | **Tier 1: Pool Availability** [NONDEPLOYABLE] | **Tier 2: Exact Feasible (`K=3`, `>20m`) Oracle** [NONDEPLOYABLE] | **Tier 3: Operational Label-Blind Achieved** | Val Tier 1 / Tier 2 / Tier 3 |
|---|---|---:|---:|---:|---:|---|
| `rf18_softambig` | `box10` | 10,620 | 561 / 585 (`95.9%`) | **351 / 585 (`60.0%`)** | 277 / 585 (`47.4%`) | `27 / 27 / 27` |
| `rf18_softambig` | `box5` | 11,880 | 545 / 585 (`93.2%`) | 350 / 585 (`59.8%`) | 265 / 585 (`45.3%`) | `27 / 27 / 27` |
| `rf18_softambig` | `union_5_10` | 14,057 | 572 / 585 (`97.8%`) | **351 / 585 (`60.0%`)** | 277 / 585 (`47.4%`) | `27 / 27 / 27` |
| `rf18_softambig` | `union_3_5_10` | 15,402 | **582 / 585 (`99.5%`)** | **351 / 585 (`60.0%`)** | 277 / 585 (`47.4%`) | `27 / 27 / 27` |
| `rf18_ens9` | `box10` | 10,551 | 558 / 585 (`95.4%`) | **351 / 585 (`60.0%`)** | 273 / 585 (`46.7%`) | `27 / 27 / 27` |
| `rf18_ens9` | `box5` | 11,899 | 540 / 585 (`92.3%`) | **351 / 585 (`60.0%`)** | 255 / 585 (`43.6%`) | `27 / 27 / 26` |
| `rf18_ens9` | `union_5_10` | 14,141 | 570 / 585 (`97.4%`) | **351 / 585 (`60.0%`)** | 273 / 585 (`46.7%`) | `27 / 27 / 27` |
| `rf18_ens9` | `union_3_5_10` | 15,428 | 577 / 585 (`98.6%`) | **351 / 585 (`60.0%`)** | 273 / 585 (`46.7%`) | `27 / 27 / 27` |

*(Held-out `test` Tier 1/2/3 oracle bounds are intentionally withheld until Phase K single locked replay to prevent any pre-freeze test exposure.)*

---

## 2. Critical Scientific Insights from Separating Tiers 1, 2, and 3
1. **`582/585` (`99.5%`) Availability Does NOT Mean `582/585` Feasible Recovery:**
   - Outer-train traversals pass **`5` physical training sites per traversal**, whereas operational referral budget is strictly **`K = 3` per traversal**. Thus `Tier 2` exact combinatorial optimization (`K=3`, `>20 m` spacing) hits a hard mathematical ceiling of **`351 / 585` (`60.0%`, `39 * 9 = 351`)** across `box10`, `union_5_10`, and `union_3_5_10`!
2. **`box10` ALREADY Contains `100%` of the Feasible `Tier 2` Ceiling on DEV (`351/351`):**
   - Increasing pool availability from `561` (`box10`) to `582` (`union_3_5_10`) adds zero feasible `K=3` headroom on DEV (`351 -> 351`), whereas raising **operational ranking quality (`Tier 3 -> Tier 2` gap: `273–277` -> `351`, `+74–78` OOF hits!)** is where virtually all genuine headroom resides!
3. Therefore, ranking discrimination (distinguishing real track impacts from vehicle/track clutter) dominates candidate availability on DEV; multi-scale `union_5_10` / `box5` remains tested alongside `box10` ONLY if physical ranking suppresses the extra clutter candidates cleanly.
