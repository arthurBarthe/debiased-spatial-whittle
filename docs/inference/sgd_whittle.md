# Stochastic gradient descent

### ::: debiased_spatial_whittle.inference.sgd_whittle
    options:
        members: false

This module provides a stochastic gradient descent (SGD) implementation
of the Debiased Whittle likelihood, for scaling to very large grids. It provides
``FrequencyIndexDataset``, a PyTorch Dataset of frequency indices,
``StochasticDebiasedWhittle``, a stochastic version of the Debiased Whittle
likelihood extracting values at specific frequency indices, and ``SGDTrainer``,
a training algorithm based on ``torch.optim.SGD``.

#### ::: debiased_spatial_whittle.inference.sgd_whittle
    options:
        show_root_heading: false
        show_root_toc_entry: false
