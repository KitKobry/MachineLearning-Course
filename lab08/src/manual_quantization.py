from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import torch


def _quant_dequant_per_tensor(weight: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (2 ** (bits - 1)) - 1
    scale = weight.abs().max().clamp_min(torch.finfo(weight.dtype).eps) / qmax
    quantized = torch.round(weight / scale).clamp(-qmax, qmax)
    return quantized * scale


def _quant_dequant_per_channel(weight: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (2 ** (bits - 1)) - 1
    # Output-channel dimension is dimension 0 for Conv2d/Linear weights.
    reduce_dims = tuple(range(1, weight.ndim))
    maxima = weight.abs().amax(dim=reduce_dims, keepdim=True)
    scales = maxima.clamp_min(torch.finfo(weight.dtype).eps) / qmax
    quantized = torch.round(weight / scales).clamp(-qmax, qmax)
    return quantized * scales


def analyze_weight(weight: torch.Tensor, tensor_name: str = "weight") -> list[dict]:
    weight = weight.detach().cpu().float()
    rows = []
    for bits in (8, 4, 2):
        for scheme, fn in (
            ("per_tensor", _quant_dequant_per_tensor),
            ("per_channel", _quant_dequant_per_channel),
        ):
            reconstructed = fn(weight, bits)
            mse = torch.mean((weight - reconstructed) ** 2).item()
            max_abs_error = torch.max(torch.abs(weight - reconstructed)).item()
            rows.append({
                "tensor": tensor_name,
                "bits": bits,
                "scheme": scheme,
                "mse": mse,
                "max_abs_error": max_abs_error,
            })
    return rows


def save_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
