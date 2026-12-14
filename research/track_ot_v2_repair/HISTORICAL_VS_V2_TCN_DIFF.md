# Historical versus compact V2 temporal encoder

| Setting | Archived TCN | Original V2 BCE |
| --- | --- | --- |
| Inputs | Six ordered channels, 1,000 native samples | Same |
| Normalization | Fit on the union of native training intervals | Fit over training windows, including repeated samples in overlaps |
| Stem | Kernel 15, stride 4, width 64, GroupNorm and GELU | Kernel 5, stride 4, width 16 and GELU |
| Temporal path | Four residual blocks, two kernel-seven convolutions each, dilations 1, 2, 4, 8, GroupNorm, GELU, dropout 0.2 | Parallel depthwise kernel-five branches at dilations 1, 3, 7 with pointwise mixing |
| Local receptive fields | Maximum 735 native samples before pooling | 21, 53 and 117 samples before pooling |
| Head | Projection to 128 features, 16 pooled tokens and mean pooling | Average and peak per branch, 48 features |
| Objective | BCE, positive weight negative count divided by positive count | Unweighted BCE |
| Optimizer | AdamW, LR 0.001, weight decay 0.0001, cosine annealing, gradient clipping at 1 | AdamW, LR 0.001, constant LR, default weight decay 0.01 |
| Augmentation | Window gain and additive noise, seeded by window ID and epoch | No waveform augmentation |
| Schedule | Batch 64, up to 80 epochs, patience 12 on validation AP, restored best checkpoint, temperature scaling | Approximately batch 128, eight epochs, no validation checkpoint or temperature fit |
| Observed training length | 16–27 epochs across the nine plain TCN fits | 8 epochs |

The factorial reuses the exact residual encoder and width from the archived implementation. Its four cells share the compact V2 optimizer, training rows, normalization, training length and schedule. This isolates encoder topology plus capacity, and the effect of positive weighting. The archived reference preserves the original full recipe, including augmentation and checkpoint selection.

Archived maximum validation AP appeared at epochs 4–15. The logged training lengths include the patience tail, so they are unsuitable as evidence that every fit needed more than eight epochs. Fold 1 archived maximum validation AP was 0.995–1.000, fold 2 was 0.338–0.502 and fold 3 was 0.421–0.503. That spread is a reason to inspect fold-specific effects.

[Archived architecture](../../model_training/railvivid/models.py) · [Historical trainer](../../model_training/railvivid/training.py) · [Example pinned fit](../../model_training/artifacts/experiments/fold1_tcn_s42/config.json)
