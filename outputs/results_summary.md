# Compact MobileNetV3 on CIFAR-10 — Experimental Summary

## 1. Experimental Setup

| Parameter | Value |
| :--- | :--- |
| Architecture | Compact MobileNetV3 (Stem + 4 `bneck` blocks + Lightweight Head) |
| Dataset | CIFAR-10 (50,000 training / 10,000 test, 32x32 RGB, 10 classes) |
| Epochs per Run | 150 |
| Batch Size | 128 |
| Random Seed | 42 |
| Device | `mps` |
| Loss Function | CrossEntropyLoss |
| Trainable Parameters | 187,706 |
| Approximate MACs | 4,399,040 (4.399M MAdds) |

## 2. Results Comparison (All 6 Runs)

| Optimizer | Learning Rate | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) | Final Test Loss | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SGD (mom=0.0) | `1e-3` | 43.88% | 44.12% | **44.12%** | 1.4804 | 2h 01m 13s |
| SGD (mom=0.9) | `1e-3` | 74.64% | 73.01% | **73.01%** | 0.7622 | 4h 03m 09s |
| Adam | `1e-3` | 93.27% | 81.27% | **81.27%** | 0.7644 | 9h 58m 39s |
| SGD (mom=0.0) | `1e-5` | 12.35% | 11.41% | **11.50%** | 2.3017 | 20h 07m 37s |
| SGD (mom=0.9) | `1e-5` | 16.68% | 18.24% | **18.38%** | 2.2813 | 2h 08m 47s |
| Adam | `1e-5` | 55.55% | 56.66% | **56.66%** | 1.2067 | 2h 10m 44s |

## 3. Analytical Observations

1. **Overall Best Configuration:** `Adam` at `lr=1e-3` achieved the highest test accuracy of **81.27%** (final test accuracy 81.27%, final test loss 0.7644).
2. **Learning Rate (`1e-3` vs `1e-5`):** Across every optimizer, `lr=1e-3` substantially outperformed `lr=1e-5` within 150 epochs. At `1e-5`, weight updates are too small for plain SGD (`11.50%` best test acc) and SGD with momentum (`18.38%` best test acc) to converge from scratch. Adam at `1e-5` (`56.66%`) still makes steady progress thanks to per-parameter adaptive step sizes, though it remains well below `1e-3` (`81.27%`).
3. **Optimizer Dynamics (`SGD` vs `SGD + Momentum` vs `Adam`):** At `lr=1e-3`, Adam (`81.27%`) adapts step sizes across depthwise, pointwise, and SE layers and converges rapidly. Adding momentum (`0.9`) to SGD (`73.01%`) dramatically accelerates convergence compared to vanilla SGD without momentum (`44.12%`) by damping oscillations and accumulating velocity along consistent gradient directions.

## 4. Generated Artifacts

- `test_accuracy_vs_epoch.png` — Test accuracy comparison across all 6 runs (300 DPI)
- `loss_vs_epoch_by_lr.png` — Training & test loss curves grouped by learning rate (300 DPI)
- `accuracy_summary_bar.png` — Best vs. final test accuracy bar chart (300 DPI)
