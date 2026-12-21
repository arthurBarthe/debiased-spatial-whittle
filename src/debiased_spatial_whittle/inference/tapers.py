"""Backward-compatibility shim: data windows moved to ``inference.windows``."""

from debiased_spatial_whittle.inference.windows import (
    ConstantWindow,
    HanningWindow,
    Window,
)

Taper = Window
ConstantTaper = ConstantWindow
HanningTaper = HanningWindow
