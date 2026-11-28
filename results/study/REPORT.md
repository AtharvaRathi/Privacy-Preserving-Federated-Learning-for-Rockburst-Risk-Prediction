# Rockburst simulation results

This report records the original run and its loader-derived Poisson sampling rates. The [privacy accounting follow-up](../privacy-audit/REPORT.md) uses the exact delivered-window sampling rate and includes learning-rate compensation.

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

| Scenario | Method | Noise | Accuracy | Precision | Recall | F1 | F1 loss | Mean worst-site ε |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | centralized | 0 | 0.847 | 0.825 | 0.793 | 0.809 | — | — |
| nominal | local | 0 | 0.842 | 0.827 | 0.777 | 0.801 | — | — |
| nominal | fedavg | 0 | 0.846 | 0.837 | 0.779 | 0.805 | — | — |
| nominal | fixed | 0.8 | 0.837 | 0.815 | 0.777 | 0.796 | +0.009 | 4.958 |
| nominal | adaptive | 0.8 | 0.832 | 0.809 | 0.771 | 0.789 | +0.016 | 4.958 |
| nominal | fixed | 1.2 | 0.837 | 0.813 | 0.782 | 0.797 | +0.008 | 2.018 |
| nominal | adaptive | 1.2 | 0.833 | 0.811 | 0.771 | 0.791 | +0.015 | 2.018 |
| nominal | fixed | 1.8 | 0.837 | 0.817 | 0.776 | 0.796 | +0.009 | 1.095 |
| nominal | adaptive | 1.8 | 0.832 | 0.810 | 0.770 | 0.789 | +0.016 | 1.095 |
| stressed | centralized | 0 | 0.847 | 0.824 | 0.797 | 0.810 | — | — |
| stressed | local | 0 | 0.844 | 0.821 | 0.790 | 0.805 | — | — |
| stressed | fedavg | 0 | 0.847 | 0.816 | 0.809 | 0.812 | — | — |
| stressed | fixed | 0.8 | 0.829 | 0.802 | 0.773 | 0.787 | +0.025 | 5.612 |
| stressed | adaptive | 0.8 | 0.824 | 0.797 | 0.762 | 0.779 | +0.033 | 5.612 |
| stressed | fixed | 1.2 | 0.829 | 0.803 | 0.772 | 0.787 | +0.025 | 2.295 |
| stressed | adaptive | 1.2 | 0.823 | 0.796 | 0.761 | 0.778 | +0.034 | 2.295 |
| stressed | fixed | 1.8 | 0.828 | 0.804 | 0.767 | 0.785 | +0.027 | 1.228 |
| stressed | adaptive | 1.8 | 0.823 | 0.795 | 0.764 | 0.779 | +0.033 | 1.228 |

Positive F1 loss indicates lower utility than paired non-private FedAvg. Each ε averages the maximum site budget in each replicate at δ = 10⁻⁵.

## Network

| Scenario | Traffic | Delivery ratio | Packets lost | Latency (ms) | Throughput (kb/s) | Tunnel energy (J) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | all | 0.99970 | 6.0 | 1.66 | 65.40 | 2489.18 |
| nominal | down | 0.98148 | 0.7 | 14.83 | 0.32 | — |
| nominal | sensor | 0.99976 | 4.8 | 1.61 | 64.77 | — |
| nominal | up | 0.98401 | 0.6 | 14.86 | 0.31 | — |
| stressed | all | 0.78438 | 4323.9 | 9.28 | 119.08 | 1076.20 |
| stressed | down | 0.92284 | 2.8 | 82.20 | 0.70 | — |
| stressed | sensor | 0.78395 | 4318.8 | 8.98 | 117.83 | — |
| stressed | up | 0.91531 | 2.3 | 82.10 | 0.55 | — |

Network metrics average over mines and replicates. All federated methods use the same trace and fixed-size weights per scenario and replicate. Privacy changes the parameter values, while network traffic and energy remain identical in each comparison.

## Interpretation of this run

- Every scenario and replicate retained more than 20,000 unique training windows after packet loss. The smallest training set was 42,198 windows in stressed replicate 43. Each replicate used 7,200 held-out windows, shared across its two network scenarios.
- Standard FedAvg reached mean alert F1 of 0.805 in nominal conditions and 0.812 under stress. Its accuracy was 84.6% and 84.7%, respectively.
- Fixed clipping had higher mean alert F1 than depth-aware clipping at each matched noise multiplier. At a multiplier of 1.2 it achieved F1 of 0.797 nominally and 0.787 under stress, with mean worst-site ε of 2.018 and 2.295.
- The expanded study also changed the batch size, held-out sample count, and simulated acquisition duration. A comparison with the earlier pilot reflects all four changes.
