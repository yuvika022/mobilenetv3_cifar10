# Compact MobileNetV3 on CIFAR-10 — Experimental Summary

## 1. Experimental Setup

| Parameter | Value |
| :--- | :--- |
| Architecture | Compact MobileNetV3 (Stem + 4 `bneck` blocks + Lightweight Head) |
| Dataset | CIFAR-10 (50,000 training / 10,000 test, 32x32 RGB, 10 classes) |
| Epochs per Run | 2 |
| Batch Size | 128 |
| Random Seed | 42 |
| Device | `mps` |
| Loss Function | CrossEntropyLoss |
| Trainable Parameters | 187,706 |
| Approximate MACs | 4,399,040 (4.399M MAdds) |

## 2. Results Comparison (All 6 Runs)

| Optimizer | Learning Rate | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) | Final Test Loss | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SGD (mom=0.0) | `1e-3` | 12.23% | 13.39% | **13.39%** | 2.3014 | 1m 21s |
| SGD (mom=0.9) | `1e-3` | 16.18% | 17.99% | **18.29%** | 2.2597 | 1m 24s |
| Adam | `1e-3` | 51.17% | 54.33% | **54.33%** | 1.2479 | 1m 28s |
| SGD (mom=0.0) | `1e-5` | 9.56% | 7.70% | **7.70%** | 2.3027 | 1m 19s |
| SGD (mom=0.9) | `1e-5` | 9.43% | 7.93% | **7.93%** | 2.3026 | 1m 21s |
| Adam | `1e-5` | 20.59% | 22.38% | **22.38%** | 2.0276 | 1m 24s |

## 3. Analytical Observations

1. **Overall Best Configuration:** `Adam` at `lr=1e-3` achieved the highest test accuracy of **54.33%** (final test accuracy 54.33%, final test loss 1.2479).
2. **Learning Rate (`1e-3` vs `1e-5`):** Across every optimizer, `lr=1e-3` substantially outperformed `lr=1e-5` within 2 epochs. At `1e-5`, weight updates are too small for plain SGD (`7.70%` best test acc) and SGD with momentum (`7.93%` best test acc) to converge from scratch. Adam at `1e-5` (`22.38%`) still makes steady progress thanks to per-parameter adaptive step sizes, though it remains well below `1e-3` (`54.33%`).
3. **Optimizer Dynamics (`SGD` vs `SGD + Momentum` vs `Adam`):** At `lr=1e-3`, Adam (`54.33%`) adapts step sizes across depthwise, pointwise, and SE layers and converges rapidly. Adding momentum (`0.9`) to SGD (`18.29%`) dramatically accelerates convergence compared to vanilla SGD without momentum (`13.39%`) by damping oscillations and accumulating velocity along consistent gradient directions.

## 4. Generated Artifacts

- `test_accuracy_vs_epoch.png` — Test accuracy comparison across all 6 runs (300 DPI)
- `loss_vs_epoch_by_lr.png` — Training & test loss curves grouped by learning rate (300 DPI)
- `accuracy_summary_bar.png` — Best vs. final test accuracy bar chart (300 DPI)
