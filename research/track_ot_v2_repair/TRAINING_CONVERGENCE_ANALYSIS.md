# Training convergence analysis

Check the same weighted trajectory at 8, 16 and 32 epochs. Compact weighted uses all three seeds throughout. Historical weighted uses all seeds through epoch 16 and seed 42 only at epoch 32. A three-seed average must be compared with the same three-seed cohort. This stage logs unweighted classwise scoring losses and ranks in addition to the optimized objective.

[Learning curve renderer](plot_learning_curves.py)

| Weighted encoder | 8 epochs | 16 epochs | 32 epochs |
| --- | ---: | ---: | ---: |
| Compact, nine fits | 0.617 | 0.722 | 0.784 |
| Historical residual, nine fits | 0.917 | 0.932 | unavailable |
| Historical residual, seed 42 | 0.914 | 0.941 | 0.936 |

More epochs clearly improve the weighted compact model in this interval, although 32 epochs still trail the eight-epoch residual controls. The historical weighted seed-42 AP falls from 0.600 at epoch 16 to 0.508 at epoch 32 as train AUC increases from 0.936 to 0.957. This provides an early warning of overfitting for that cohort.

![Matched training and validation AUC trajectories](figures/learning_curves.png)
