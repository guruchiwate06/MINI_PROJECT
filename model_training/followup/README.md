# Rail-VIVID follow-up experiments

The RTX 5070 results are pinned to `12f871b902f157155e1362ed1a607a0e996730a6` on `model-training-track-ot-plus-plus`. The visual-control CSV from that commit matches the copy retrieved through Opera. The associated report and provenance are in `model_training/reports/visual_control_study`.

## Score-only replay on either laptop

Run from the repository root using an environment with NumPy, pandas, SciPy, and scikit-learn. Git checkout already supplies the tracked prediction and split files. The scripts use the frozen scorer under this directory so the original training branch evaluator remains available.

```powershell
$f = 'model_training/followup'
python "$f/fixed_pass_replay.py" --scorer "$f/bounded_source" --artifacts model_training/artifacts --output fixed_pass_replay
python "$f/robustness_bounded_replay.py" --scorer "$f/bounded_source" --artifacts model_training/artifacts --output robustness_bounded_replay
```

The fixed-budget replay evaluates 1,890 subset, budget, and tolerance outcomes and produces summaries for each held-out site. Under a three-location budget at 5 m, average matches per list increased from 0.815 to 1.333 for TCN and decreased from 0.370 to 0.333 for TRACK-OT++ as the number of passes rose from one to three. At 10 m, both models improved. Three passes cost three times as much acquisition distance on the same scored route.

The robustness replay verifies nine clean and 72 stress snapshots against their published hashes and covers the same test observations for each stress and its reference. Under the bounded validation policy, mean AP fell by 0.1730 without vibration and by 0.0554 without vision. Synthetic image shifts changed scores asymmetrically. The shifts describe sensitivity to inputs on these cohorts. Physical alignment error requires independently identified landmarks.

## DINOv2 operating-point replay on the training laptop

The published camera-only and late-fusion CSV uses the training branch's historical event scorer. Its window AP results are directly comparable across methods on the matched rows. The per-window vision scores and DINOv2 cache were excluded from Git. Recover the exact operating-point comparison by replaying the original camera study with its verified local DINOv2 cache and RF artifacts available:

```powershell
$f = 'model_training/followup'
python "$f/vision_bounded_replay.py" --training-root model_training --scorer "$f/bounded_source" --output vision_bounded_replay
```

The wrapper checks that AP, Brier score, and ROC AUC reproduce the archived study, then writes a bounded-scoring table and compressed input score trace. The training checkout needs the original cache fingerprint `278cf8c9dd03df3b88ae` under `artifacts/railvivid_v1/vision`. Avoid adding source images, embeddings, checkpoints, or unpublished manuscript files to the handoff branch.

## Raw camera and multi-site calibration on the RTX 5070

Supply the local Rail-VIVID root on the training machine. The root must contain the relative image paths recorded in the published manifests. Install the training environment's existing CUDA-enabled PyTorch and torchvision, plus Pillow and requests. The supervised visual head uses train-only fitting and validation-only calibration.

```powershell
$f = 'model_training/followup'
python "$f/prepare_camera.py" --artifacts model_training/artifacts --images-root $RailVividImageRoot --device cuda --output followup_camera_cache
python "$f/evaluate_camera.py" --scorer "$f/bounded_source" --artifacts model_training/artifacts --camera followup_camera_cache --output followup_camera_report
python "$f/rf_multisite_calibration.py" --scorer "$f/bounded_source" --artifacts model_training/artifacts --output followup_multisite_report
```

The geometric lower-frame crop tests sensitivity to context and may retain cones. Label true cone removal only when independent training-side annotations and a held-out masking quality check support that label. The multi-site RF pilot holds the fitted forests and test cohort fixed between calibration arms. The extra sites and additional validation distance change together.

## Independent evaluation

Before opening new labeled test outcomes, freeze the exact detector and code revision, one previously unused corridor, sensor-to-site mapping, one-to-one scoring rule, three referrals per covered route, and primary 5 m tolerance. Treat 10 m and other budgets as sensitivity analyses. Calibrate automatic alerts on separate runs with multiple sites and sufficient distance to resolve the chosen alert rate. Record a common-coverage manifest and report per-site outcomes with corridor-level uncertainty when enough independent corridors exist.

DR-Train provides service vibration, GPS, and maintenance records. A section- and time-blocked maintenance experiment can test the workload protocol on that dataset with a separate target definition. A direct transfer test of the Rail-VIVID camera detector requires synchronized imagery and independently surveyed point targets.
