# Rockburst simulation results

Metrics are replicate means on independent synthetic test windows. Precision, recall and F1 use the alert class.

## Sample sizes

| Scenario | Replicate | Candidate training windows | Received training windows | Test windows |
| --- | ---: | ---: | ---: | ---: |
| nominal | 17 | 57,600 | 57,600 | 7,200 |
| nominal | 29 | 57,600 | 57,563 | 7,200 |
| nominal | 43 | 57,600 | 57,594 | 7,200 |
| stressed | 17 | 57,600 | 46,335 | 7,200 |
| stressed | 29 | 57,600 | 45,398 | 7,200 |
| stressed | 43 | 57,600 | 42,198 | 7,200 |

## Prediction and privacy

| Scenario | Method | Noise | Accuracy | Precision | Recall | F1 mean ± SD | F1 loss | Mean worst-site ε |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | centralized | 0 | 0.847 | 0.825 | 0.793 | 0.809 ± 0.005 | — | — |
| nominal | local | 0 | 0.842 | 0.827 | 0.777 | 0.801 ± 0.004 | — | — |
| nominal | fedavg | 0 | 0.846 | 0.837 | 0.779 | 0.805 ± 0.012 | — | — |
| nominal | fixed | 1.2 | 0.837 | 0.813 | 0.781 | 0.797 ± 0.015 | +0.008 | 2.031 |
| nominal | adaptive | 1.2 | 0.832 | 0.810 | 0.770 | 0.789 ± 0.012 | +0.016 | 2.031 |
| nominal | adaptive_scaled | 1.2 | 0.838 | 0.811 | 0.785 | 0.798 ± 0.013 | +0.007 | 2.031 |
| stressed | centralized | 0 | 0.847 | 0.824 | 0.797 | 0.810 ± 0.011 | — | — |
| stressed | local | 0 | 0.844 | 0.821 | 0.790 | 0.805 ± 0.007 | — | — |
| stressed | fedavg | 0 | 0.847 | 0.816 | 0.809 | 0.812 ± 0.006 | — | — |
| stressed | fixed | 1.2 | 0.829 | 0.802 | 0.774 | 0.787 ± 0.014 | +0.025 | 2.331 |
| stressed | adaptive | 1.2 | 0.822 | 0.796 | 0.761 | 0.778 ± 0.014 | +0.035 | 2.331 |
| stressed | adaptive_scaled | 1.2 | 0.828 | 0.800 | 0.772 | 0.785 ± 0.014 | +0.027 | 2.331 |

Positive F1 loss indicates lower utility than paired non-private FedAvg. Each ε averages the maximum site budget in each replicate at δ = 10⁻⁵.

## Network

| Scenario | Traffic | Delivery ratio | Packets lost | Latency (ms) | Offered (kb/s) | Delivered (kb/s) | Duration (s) | Tunnel energy (J) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | all | 0.99970 | 6.0 | 1.66 | 65.43 | 65.40 | 606.60 | 2489.18 |
| nominal | down | 0.98148 | 0.7 | 14.83 | 0.33 | 0.32 | 606.60 | — |
| nominal | sensor | 0.99976 | 4.8 | 1.61 | 64.79 | 64.77 | 606.60 | — |
| nominal | up | 0.98401 | 0.6 | 14.86 | 0.31 | 0.31 | 606.60 | — |
| stressed | all | 0.78438 | 4323.9 | 9.28 | 151.85 | 119.08 | 261.00 | 1076.20 |
| stressed | down | 0.92284 | 2.8 | 82.20 | 0.76 | 0.70 | 261.00 | — |
| stressed | sensor | 0.78395 | 4318.8 | 8.98 | 150.49 | 117.83 | 261.00 | — |
| stressed | up | 0.91531 | 2.3 | 82.10 | 0.60 | 0.55 | 261.00 | — |

Network metrics average over mines and replicates. All federated methods use the same trace and fixed-size weights per scenario and replicate. Privacy changes the parameter values, while network traffic and energy remain identical in each comparison.

## Audit findings

- **Privacy accounting.** Each mine accumulates its own Rényi DP history across all 12 rounds. The sampler and accountant use the same inclusion probability, `min(256, N) / N`, with `N` equal to delivered windows. A local epoch takes `ceil(N / min(256, N))` steps. Incomplete downloads skip training, and failed uploads leave the optimizer steps in the history. At noise multiplier 1.2, the exact-rate mean of the per-seed worst-site ε values is 2.031 nominally and 2.331 under stress. The original loader-derived run reported 2.018 and 2.295 for its original sampling rates. [Per-site reconstruction](accountant_checks.csv)
- **Learning-rate compensation.** Multiplying the adaptive learning rate by `0.95 / C` raised mean alert F1 by 0.0087 nominally and 0.0078 under stress. The remaining gap relative to fixed clipping was +0.0012 nominally and −0.0020 under stress. These are descriptive results from three matched replicates at noise multiplier 1.2. Adaptive C ranged from 0.365 to 0.950. The optimizer log records the actual threshold, learning rate, Poisson inclusion probability, step count, and sampled clipping fraction for each trained site-round. Clipping fractions are synthetic-data diagnostics outside the DP release. [Paired results](paired_f1.csv) · [Site-round log](participation.csv)
- **Leakage and comparison.** Input features end at time zero. The future shock, projected stress, and sampled rock strength determine the label. Perturbing the future shock changed labels while leaving the features identical. Held-out windows come from a separate seed namespace, and the regression test found no overlap with generated training windows for any of the three seeds. Each arm starts from the same model and shares the local-epoch setting, trace, and evaluation windows in its replicate.
- **Network mapping and throughput.** Each sensor window has one sequence per mine. Each update requires all three chunks in its direction. The model carries 2,008 raw parameter bytes and 36 application-header bytes per complete transfer. The stressed network offers 150.49 kb/s of sensor traffic over a mean duration of 261.0 s, while the nominal network offers 64.79 kb/s over 606.6 s. The 12 ms versus 30 ms sensor intervals explain why stressed delivered throughput reaches 117.83 kb/s despite lower delivery. [Network measurements](network.csv)
- **Independent-loss baseline.** The Bernoulli run uses the observed per-mine and per-replicate delivery ratios as packet success probabilities for sensors and both model directions. It keeps the three-chunk gate and uses the same model, synthetic windows, and training schedule. Mean alert F1 was 0.810 nominally and 0.776 under stress, compared with 0.805 and 0.812 on the ns-3 traces. This comparison combines differences in which windows arrive and when complete model updates are accepted. [Per-seed baseline](bernoulli.csv)
