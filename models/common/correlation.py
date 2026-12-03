
#!/usr/bin/env python

"""
CPU-compatible DM-VTON correlation operation.
Preserves the original 7x7 correlation volume behavior.
"""

import torch
import torch.nn.functional as F


def FunctionCorrelation(tenFirst, tenSecond, intStride):
    if tenFirst.ndim != 4 or tenSecond.ndim != 4:
        raise ValueError("Inputs must have shape [N, C, H, W]")

    if tenFirst.shape != tenSecond.shape:
        raise ValueError("Both inputs must have identical shapes")

    if intStride < 1:
        raise ValueError("intStride must be at least 1")

    if tenFirst.device != tenSecond.device:
        raise ValueError("Both inputs must be on the same device")

    n, channels, height, width = tenFirst.shape
    stride = intStride

    # Sample the first feature map at the original stride.
    first = tenFirst[:, :, ::stride, ::stride].contiguous()

    out_h, out_w = first.shape[2], first.shape[3]

    # Pad the second feature map with zeros.
    pad = 3 * stride
    second = F.pad(
        tenSecond,
        (pad, pad, pad, pad),
        mode="constant",
        value=0
    )

    correlations = []

    # Original channel order: vertical offset first,
    # horizontal offset second.
    for dy in range(-3, 4):
        for dx in range(-3, 4):

            start_y = pad + dy * stride
            start_x = pad + dx * stride

            shifted = second[
                :,
                :,
                start_y:start_y + out_h * stride:stride,
                start_x:start_x + out_w * stride:stride
            ]

            correlation = (
                first * shifted
            ).sum(dim=1, keepdim=True) / channels

            correlations.append(correlation)

    return torch.cat(correlations, dim=1)


class ModuleCorrelation(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, tenFirst, tenSecond, intStride):
        return FunctionCorrelation(
            tenFirst, tenSecond, intStride
        )
