"""Tensor-wise uniform quantization utilities.

Status: Stage 3 scaffold only. No paper results are claimed by this placeholder.
"""

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class QuantParams:
    scale: torch.Tensor
    zero_point: torch.Tensor
    qmin: int
    qmax: int


def init_uniform_params(x: torch.Tensor, num_bits: int) -> QuantParams:
    qmin, qmax = 0, (1 << num_bits) - 1
    x_min = torch.min(x).detach()
    x_max = torch.max(x).detach()
    scale = (x_max - x_min).clamp_min(torch.finfo(x.dtype).eps) / float(qmax - qmin)
    zero_point = torch.round(qmin - x_min / scale).clamp(qmin, qmax)
    return QuantParams(scale=scale, zero_point=zero_point, qmin=qmin, qmax=qmax)


def fake_quantize(x: torch.Tensor, params: QuantParams) -> Tuple[torch.Tensor, torch.Tensor]:
    q = torch.round(x / params.scale + params.zero_point).clamp(params.qmin, params.qmax)
    x_hat = params.scale * (q - params.zero_point)
    return q, x_hat
