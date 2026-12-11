# Residual encoder experiment

The historical residual model uses the repository encoder. The narrow variant keeps the same depth, dilations, dropout and receptive field, with 24 channels and a 48-dimensional embedding. The compact skip variant adds the first eight stem activation channels to each projected branch without changing the number of learned parameters. The compact long variant widens the dilation schedule to 1, 7 and 22 without changing depth, pooling, width or parameter count. Its longest receptive field is 357 native samples.

These controls distinguish a simple skip or wider field from the bundled historical design. The difference between compact and full historical variants also contains the effects of normalization, pooling, serial versus parallel processing and many more parameters.
