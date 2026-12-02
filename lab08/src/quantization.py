from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
        if checkpoint and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            return checkpoint
    raise ValueError("Unsupported checkpoint format: expected a state_dict or a checkpoint dictionary.")


def load_fashion_model(checkpoint_path: Path, cfg: dict):
    import sys
    lab07_src = Path("lab07/src").resolve()
    if str(lab07_src) not in sys.path:
        sys.path.insert(0, str(lab07_src))
    from models import FashionCNN

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = extract_state_dict(checkpoint)
    # Infer the actual channel widths from each checkpoint. This is required
    # because the structured-pruned and distilled Lab 7 models are smaller
    # than the original teacher/baseline architecture.
    channels = (
        int(state["conv1.weight"].shape[0]),
        int(state["conv2.weight"].shape[0]),
        int(state["conv3.weight"].shape[0]),
    )
    hidden = int(state["fc1.weight"].shape[0])
    model = FashionCNN(channels, hidden)
    # Accommodate DataParallel checkpoints.
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def evaluate(model, loader, device="cpu"):
    model.eval()
    correct = total = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    elapsed = time.perf_counter() - start
    return {
        "accuracy": correct / max(total, 1),
        "latency_ms_per_image": elapsed * 1000 / max(total, 1),
        "samples": total,
    }


def model_file_size_bytes(model) -> int:
    import io
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def dynamic_quantize(model):
    # Dynamic quantization is applied to Linear layers; convolution layers remain FP32.
    return torch.ao.quantization.quantize_dynamic(
        copy.deepcopy(model).cpu().eval(),
        {nn.Linear},
        dtype=torch.qint8,
    )


def static_quantize_fx(model, calibration_loader, backend: str, calibration_samples: int):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

    if backend not in torch.backends.quantized.supported_engines:
        raise RuntimeError(
            f"Quantization backend '{backend}' is unsupported. "
            f"Supported: {torch.backends.quantized.supported_engines}"
        )
    torch.backends.quantized.engine = backend
    qconfig_mapping = get_default_qconfig_mapping(backend)
    example_inputs = (torch.randn(1, 1, 28, 28),)
    prepared = prepare_fx(copy.deepcopy(model).cpu().eval(), qconfig_mapping, example_inputs)

    seen = 0
    with torch.inference_mode():
        for images, _ in calibration_loader:
            remaining = calibration_samples - seen
            if remaining <= 0:
                break
            images = images[:remaining].cpu()
            prepared(images)
            seen += images.size(0)
    if seen == 0:
        raise RuntimeError("Calibration loader yielded no images.")
    converted = convert_fx(prepared)
    return converted.eval(), seen

class OnnxCompatibleFashionCNN(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        m = self.model

        x = m.pool(m.relu(m.conv1(x)))
        x = m.pool(m.relu(m.conv2(x)))
        x = m.pool(m.relu(m.conv3(x)))

        # Explicit equivalent of AdaptiveAvgPool2d((4, 4))
        rows = []

        for i in range(4):
            row = []
            h0 = (i * 3) // 4
            h1 = ((i + 1) * 3 + 3) // 4

            for j in range(4):
                w0 = (j * 3) // 4
                w1 = ((j + 1) * 3 + 3) // 4

                cell = x[:, :, h0:h1, w0:w1].mean(dim=(2, 3))
                row.append(cell)

            rows.append(torch.stack(row, dim=-1))

        x = torch.stack(rows, dim=-2)
        x = x.flatten(1)

        return m.fc2(m.relu(m.fc1(x)))

def measure_onnx(model, test_loader, output_path: Path, opset: int, tolerance: float):
    import json
    result = {"exported": False, "runtime_available": False}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.randn(1, 1, 28, 28)
    try:
        torch.onnx.export(
            OnnxCompatibleFashionCNN(model.cpu().eval()), example, str(output_path),
            input_names=["images"], output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
        )
        result["exported"] = True
        result["onnx_path"] = str(output_path)
        try:
            import onnxruntime as ort
            import numpy as np
            session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
            images, _ = next(iter(test_loader))
            sample = images[:min(32, len(images))].cpu()
            with torch.inference_mode():
                torch_output = model(sample).cpu().numpy()
            ort_output = session.run(["logits"], {"images": sample.numpy().astype(np.float32)})[0]
            max_diff = float(np.max(np.abs(torch_output - ort_output)))
            result.update({
                "runtime_available": True,
                "max_abs_difference": max_diff,
                "tolerance": tolerance,
                "within_tolerance": max_diff <= tolerance,
            })
            # Warm-up and timed runs on the same batch.
            for _ in range(5):
                session.run(["logits"], {"images": sample.numpy().astype(np.float32)})
            t0 = time.perf_counter()
            for _ in range(30):
                session.run(["logits"], {"images": sample.numpy().astype(np.float32)})
            result["onnx_latency_ms_per_image"] = (
                (time.perf_counter() - t0) * 1000 / (30 * len(sample))
            )
        except Exception as exc:
            result["runtime_error"] = str(exc)
    except Exception as exc:
        result["export_error"] = str(exc)
    return result
