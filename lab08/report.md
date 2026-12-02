# Lab 8 — Quantization and Export

**Student:** Bohdan Nikolenko
**Student ID:** 72612

## 1. Manual Quantization

The `conv1.weight` tensor was quantized symmetrically using 8-bit, 4-bit and 2-bit representations. Zero-point was set to 0. Both per-tensor and per-channel scaling were evaluated.

### Results

| Bits | Scaling | MSE | Maximum Absolute Error |
|---:|---|---:|---:|
| 8 | Per-tensor | 0.000001264 | 0.001909 |
| 8 | Per-channel | 0.000000534 | 0.001782 |
| 4 | Per-tensor | 0.000424424 | 0.034461 |
| 4 | Per-channel | 0.000198136 | 0.031640 |
| 2 | Per-tensor | 0.023423173 | 0.240820 |
| 2 | Per-channel | 0.011552660 | 0.239474 |

### Analysis

Quantization error increases as the bit width decreases. The 8-bit representation produces the smallest reconstruction error, while 2-bit quantization introduces significantly more distortion.

Per-channel scaling consistently achieves lower MSE than per-tensor scaling. This happens because each output channel can use its own scale, adapting better to differences in weight distributions.

**Conclusion:** Per-channel quantization provides better reconstruction accuracy at all tested bit widths.

## 2. Post-Training Dynamic Quantization

Dynamic INT8 quantization was applied to the Linear layers of the Fashion-MNIST models. The experiment was performed using the CPU backend.

### Results

| Model | Accuracy | Latency (ms/image) | Size (MB) |
|---|---:|---:|---:|
| Baseline | 91.13% | 0.723 | 4.59 |
| Baseline + Dynamic | 91.05% | 0.999 | 1.43 |
| Pruned + Dynamic | 91.61% | 1.027 | 1.01 |
| Distilled + Dynamic | 89.93% | 0.708 | 0.18 |

### Analysis

Dynamic quantization significantly reduces model size while maintaining similar accuracy.

The baseline model size decreases from approximately 4.59 MB to 1.43 MB. However, dynamic quantization does not improve inference latency on the tested CPU. This indicates that reduced model size does not necessarily translate into faster execution.

## 3. Static Post-Training Quantization

Static quantization was applied to the baseline model using 500 randomly selected training images for calibration.

### Results

| Metric | Baseline | Static Quantization |
|---|---:|---:|
| Accuracy | 91.13% | 91.18% |
| Latency (ms/image) | 0.723 | 0.827 |
| Model size (MB) | 4.59 | 1.17 |

### Calibration

The calibration subset contained 500 randomly selected images from the training dataset. A fixed random seed of 42 was used to make the selection reproducible.

Calibration data should represent the real inference input distribution because activation ranges are estimated from these samples. An unrepresentative calibration subset can produce inaccurate ranges and negatively affect quantized model performance.

### Analysis

Static quantization reduced the model size by approximately 74.5% while maintaining almost identical accuracy.

However, inference latency was slightly higher than the FP32 baseline on the tested CPU.

**Conclusion:** Static quantization provides substantial storage savings with negligible accuracy loss, although it did not improve CPU inference speed in this experiment.

## 4. ONNX Export and Validation

The original FP32 baseline model was exported to ONNX using opset 17.

ONNX Runtime was used to compare its outputs with the original PyTorch model.

### Results

| Metric | Result |
|---|---:|
| Export | Successful |
| ONNX Runtime | Successful |
| Maximum absolute difference | 0.000003815 |
| Allowed tolerance | 0.0001 |
| Validation | PASS |
| ONNX latency | 0.505 ms/image |

### Analysis

The maximum absolute difference between PyTorch and ONNX Runtime outputs was approximately 3.81 × 10⁻⁶, which is significantly below the required tolerance of 10⁻⁴.

The ONNX model therefore produces numerically equivalent outputs within the specified tolerance.

**Conclusion:** ONNX export and numerical validation were successful.

## 5. Combined Compression Comparison

The following table compares the baseline, pruned, distilled, dynamic quantized and static quantized models.

### Full comparison

| Variant | Accuracy | Latency (ms/image) | Size (MB) |
|---|---:|---:|---:|
| Baseline | 91.13% | 0.723 | 4.59 |
| Pruned | 91.59% | 0.572 | 3.38 |
| Distilled | 90.00% | 0.445 | 0.48 |
| Baseline + Dynamic | 91.05% | 0.999 | 1.43 |
| Baseline + Static | 91.18% | 0.827 | 1.17 |
| Pruned + Dynamic | 91.61% | 1.027 | 1.01 |
| Distilled + Dynamic | 89.93% | 0.708 | 0.18 |

All models were evaluated on the same Fashion-MNIST test set containing 10,000 images.

### Analysis

The pruned model combined with dynamic quantization achieved the highest accuracy of 91.61%, while reducing serialized model size to approximately 1.01 MB.

The distilled model achieved the lowest inference latency among the tested PyTorch variants, at approximately 0.445 ms per image.

The distilled model combined with dynamic quantization achieved the smallest serialized size, approximately 179.5 KB, although its accuracy was slightly lower.

The results demonstrate that different compression techniques offer different trade-offs between accuracy, latency and storage requirements.

### Deployment decisions

| Target | Selected variant | Reason |
|---|---|---|
| Cloud | Baseline | Preserves accuracy; cloud-specific throughput was not benchmarked |
| Edge | Pruned | Good balance of accuracy, size and measured CPU latency |
| Mobile | Distilled + Dynamic Quantization | Smallest model size; requires compatible runtime validation |
| TinyML | No fully validated variant | Further integer quantization and memory/operator validation are required |

The deployment choices are based on the measured results and the expected resource constraints. Actual performance on target hardware may differ.

## 6. Individual Project Milestone — Lab 4 Pipeline

The Adult Income classification pipeline was implemented using the OpenML Adult v2 dataset.

The dataset contains 48,842 samples. Two additional features were engineered:

- `capital_net`: capital gain minus capital loss.
- `hours_per_age`: hours worked per week divided by age plus one.

A stratified 70/30 train-test split was used. Preprocessing was fitted only on the training data to prevent data leakage.

The selected baseline model was Logistic Regression with `max_iter=2000`.

### Results

| Metric | Result |
|---|---:|
| Accuracy | 85.69% |
| Precision | 75.22% |
| Recall | 59.93% |
| F1-score | 66.71% |
| ROC-AUC | 90.85% |

The trained pipeline was saved as `results/project_baseline.joblib`, and the evaluation metrics were saved as `results/metrics.json`.

The metrics were freshly computed for this milestone and may differ from the original Lab 4 results because of the dataset version and experimental pipeline configuration.

## 7. Final Conclusions

The experiments demonstrated the effects of manual quantization, dynamic quantization, static quantization and ONNX export on model accuracy, size and inference latency.

The main findings are:

1. Per-channel scaling consistently reduced manual quantization MSE compared with per-tensor scaling.
2. Dynamic quantization significantly reduced model size, but did not improve CPU inference latency in this experiment.
3. Static quantization reduced baseline model size by approximately 74.5% while maintaining accuracy.
4. The pruned model combined with dynamic quantization achieved the highest accuracy of 91.61%.
5. ONNX export was successful, and numerical agreement with PyTorch was verified within the required tolerance.
6. The Adult Income project baseline and its metrics were successfully generated.

Overall, the best deployment model depends on the target platform and whether accuracy, latency or storage constraints are the highest priority.

## Reproducibility

All experiments were executed using PyTorch 2.3.1 on CPU.

Random seed: 42.

The main experiment script is located at `src/main.py`. Configuration parameters are stored in `config.yaml`.

Generated results are available in `results/`, and comparison visualizations are stored in `figures/`.
