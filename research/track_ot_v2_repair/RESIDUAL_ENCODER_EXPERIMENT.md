# Residual encoder experiment

The historical residual model uses the repository encoder. The narrow variant keeps the same depth, dilations, dropout and receptive field, with 24 channels and a 48-dimensional embedding. The compact skip variant adds the first eight stem activation channels to each projected branch without changing the number of learned parameters. The compact long variant widens the dilation schedule to 1, 7 and 22 without changing depth, pooling, width or parameter count. Its longest receptive field is 357 native samples.

These controls distinguish a simple skip or wider field from the bundled historical design. The difference between compact and full historical variants also contains the effects of normalization, pooling, serial versus parallel processing and many more parameters.

| Encoder with weighted BCE, eight epochs | Parameters | Development AP | Development AUC |
| --- | ---: | ---: | ---: |
| Compact | 1,241 | 0.231 | 0.617 |
| Compact with skip | 1,241 | 0.222 | 0.644 |
| Compact with longer dilation | 1,241 | 0.215 | 0.622 |
| Narrow residual | 36,313 | 0.624 | 0.937 |
| Historical residual | 245,313 | 0.553 | 0.917 |

The narrow residual model recovers strong temporal ranking with 85% fewer parameters than the full historical encoder. On the matched eight-epoch fits, median training time was 2.88 s for the narrow weighted model versus 3.44 s for the unweighted full residual. Peak CUDA allocation was about 283 MiB versus 415 MiB. These timings exclude checkpoint I/O, evaluation and waveform reads. The isolated compact edits recover only a fraction of the ranking gap. [Resource evidence](evidence/development/resources.csv)
