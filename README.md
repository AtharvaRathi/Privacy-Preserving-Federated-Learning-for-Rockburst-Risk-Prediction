# Privacy-Preserving Federated Learning for Rockburst Risk Prediction

This simulation evaluates binary rockburst alerts across three virtual mines with different depths, geology, and sensor delivery rates. It combines a PyTorch temporal CNN, Flower FedAvg, Opacus Gaussian DP-SGD, and an ns-3 multihop tunnel network. The supplied results are a synthetic proof of concept.

## Final study results

The 12-round study uses three replicates, each with 57,600 candidate training windows and 7,200 held-out synthetic windows. Every run retained more than 20,000 training windows after simulated packet loss.

| Network condition | Usable training windows per replicate | FedAvg accuracy | FedAvg alert F1 |
| --- | ---: | ---: | ---: |
| Nominal | 57,563–57,600 | 84.6% | 0.805 |
| Stressed | 42,198–46,335 | 84.7% | 0.812 |

Accuracy and F1 are means over three replicates. Fixed clipping achieved higher mean alert F1 than depth-aware clipping at each matched noise multiplier in this study.

[Full study report](results/study/REPORT.md) · [Sample sizes by mine](results/study/sample_sizes.csv) · [Prediction summary](results/study/score_summary.csv) · [Privacy budgets](results/study/privacy_summary.csv) · [Network summary](results/study/network_summary.csv)

![Mean alert F1 by federated round in nominal and stressed conditions](results/study/learning_curves.png)

[Privacy–utility plot](results/study/privacy_utility.png) · [Sensor network plot](results/study/sensor_network.png)

## Privacy accounting audit

[Follow-up report](results/privacy-audit/REPORT.md) · [Per-seed paired F1](results/privacy-audit/paired_f1.csv) · [Site accountant checks](results/privacy-audit/accountant_checks.csv) · [Bernoulli baseline](results/privacy-audit/bernoulli.csv)

The current runner uses the exact Poisson inclusion probability `q = min(256, N)/N` for each trained site, where `N` counts delivered windows. It takes `ceil(N / min(256, N))` optimizer steps per local epoch. A one-window site has `q = 1` and one step per epoch. A site with zero received windows or an incomplete model download takes zero steps. Each site's RDP accountant accumulates every optimizer step across rounds, including rounds with partial or failed uploads. The per-replicate result is the maximum of the sites' final budgets. The original results in `results/study` used Opacus's loader-derived `q = 1 / ceil(N / min(256, N))`.

The adaptive scaled arm uses `0.24 × 0.95 / C` as its learning rate. Fixed clipping and unscaled adaptive clipping use 0.24. All arms share initialization, synthetic train/test partitions, network traces and local-epoch settings per replicate. The scaling experiment varies the learning rate at the same clipping threshold and noise multiplier as unscaled adaptive clipping.

The packet trace uses a global sequence within an ns-3 mine simulation. For sensor packets, window index `i` is sent by sensor `i % 4` (zero-based). For model packets, direction and zero-based round identify a transfer, and send order identifies its chunks. The 502 float32 weights occupy 2,008 raw bytes, split into 1,000, 1,000 and 8 data bytes. The ns-3 application attaches a 12-byte sequence/timestamp header to each chunk. UDP/IP and lower-layer headers are outside the reported application throughput, and PyTorch checkpoint files also contain storage metadata.

For the focused follow-up with existing traces:

```bash
python -m rockburst.experiment --replay-traces results/study/traces \
  --noise-levels 1.2 --log-clipping --output runs/privacy-audit
python -m unittest discover -s tests -v
```

The optional clipping fractions describe the sampled gradients before noise. Use these diagnostics only with synthetic data. They are outside the computed privacy guarantee.

## Run the study

Install Python 3.9–3.12, a C++ compiler, CMake and Ninja. Download and extract the [ns-3.43 release archive](https://www.nsnam.org/releases/ns-allinone-3.43.tar.bz2), then configure the inner ns-3 source tree.

```bash
cd /path/to/ns-allinone-3.43/ns-3.43
./ns3 configure --build-profile=release \
  --enable-modules=applications,internet,mobility,wifi,energy,point-to-point
```

From this project directory, install the Python dependencies and start the study. The runner copies its C++ scenario into the ns-3 scratch directory and compiles it. Use a writable ns-3 source tree and a fresh output directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m rockburst.experiment --ns3 /path/to/ns-allinone-3.43/ns-3.43 \
  --output runs/reproduction
```

The default study uses seeds 17, 29 and 43, 12 federated rounds, one local epoch per round, and a target batch size of 256 windows. For a shorter run with the same per-mine sample counts, pass `--seeds 17 --rounds 2 --output runs/smoke`. Seeds reproduce the synthetic windows, initial weights and network trials. DP sampling and noise draw from independently initialized, unrecorded generators, so private results vary between runs.

## Experimental design

1. **Generate independent seismic windows.** Mines A, B and C sit at 550, 1,050 and 1,650 m and generate 16,800, 19,200 and 21,600 candidate training windows, respectively. Each replicate therefore starts with 57,600 candidate windows, and each mine has 2,400 independently generated test windows (7,200 per replicate). Within a replicate, both network scenarios use the same underlying synthetic windows and test sets. The training sets differ according to packet delivery, and the report lists the usable counts by scenario and replicate. A window contains 12 time steps of tangential stress (MPa), vibration (mm/s), acoustic emission counts, and microseismic energy (J). A shared latent stress process, mine-specific offsets, channel noise and an independent future shock create variability. The label uses future stress and synthetic rock strength. The model receives only observations through the current time step. Stress range and distribution parameters, strength statistics and the stress ratio reference draw on Table 1 of [Data Preprocessing and Machine Learning Modeling for Rockburst Assessment](https://doi.org/10.3390/su151813282). Channel transfer functions, site parameters, time units and labeling are simulation assumptions. The source study provides rock mechanics summaries and does not calibrate the synthetic IoT waveforms.
2. **Simulate acquisition and backhaul.** Four Wi-Fi sensor/relay nodes forward each frame along static next-hop routes to a gateway and wired local server. The federated server uses a separate packet-loss backhaul. The model uses log-distance attenuation, Nakagami fading, and Wi-Fi radio energy states in [ns-3.43](https://www.nsnam.org/docs/release/3.43/models/html/index.html). Stressed conditions increase sensor spacing, attenuation, traffic rate, backhaul delay and packet loss while reducing backhaul bandwidth. Depth influences spacing and backhaul packet error rate through scenario assumptions. Each site has its own simulated channel and federated endpoint. The model excludes cross-site RF contention and shared backhaul congestion. Each tunnel radio starts with a 10 kJ energy source to accommodate the longer acquisition period.
3. **Replay packet outcomes during training.** Successfully received sensor frames select the available local training windows. Each round begins with a model broadcast. A client trains when all downlink chunks arrive and has at least one available window. The server aggregates only fully delivered uploads and carries the prior global model through empty rounds. Packet sizes track float32 model weights plus a 12-byte sequence/timestamp header per chunk. ns-3 transmits representative packets, and Python replays their delivery for model aggregation. The study uses Flower's weighted FedAvg aggregation primitive in-process. Raw federated training and test windows stay in site partitions, and the server aggregation function receives only model arrays and public counts. The pooled centralized baseline intentionally combines synthetic training partitions offline.
4. **Compare privacy and prediction.** The five method types are local-only, centralized, non-private FedAvg, fixed-clipping private FedAvg, and depth-aware private FedAvg. The two privacy methods each sweep noise multipliers 0.8, 1.2 and 1.8. All methods share a model initialization and test windows per replicate. The local and centralized references run the full nominal epoch budget. The centralized reference pools the same delivered training windows. The test windows are evaluated offline independently of sensor delivery. Reported F1 loss subtracts the private method's pooled or site-specific F1 from the paired non-private FedAvg F1.

## Privacy mechanism and scope

Each site applies Poisson-sampled Gaussian DP-SGD before sharing model weights. Opacus clips each per-window gradient to L2 norm C and adds Gaussian noise with standard deviation C × noise multiplier to the gradient sum before normalization. Fixed clipping uses C = 0.95. Adaptive clipping uses:

```text
C = clamp(0.95 - 0.00027 × (depth_m - 550) - 0.55 × (1 - sensor_PDR), 0.30, 0.95)
```

The rule is a prespecified experimental heuristic based on public topology and packet outcomes. At a fixed multiplier, changing C affects gradient clipping and absolute noise together. The two mechanisms therefore have identical accounted privacy when participation and sampling match. Float32 payload size is fixed for this study, so a change in clipping alone cannot save bytes or radio energy. The scenarios test how link conditions affect privacy accounting through available samples and participation, and utility through both factors.

The privacy unit is one synthetic labeled window in a public received-slot schedule. The adjacency used for Opacus accounting is the addition or removal of one window's contribution, represented by replacing it with a zero-gradient dummy in the same slot. The training loss supports dummy labels of −1, with the denominator counting sampled slots. Sampling and aggregation use the public slot count. The Opacus Rényi DP accountant composes steps across every attempted upload for each site and converts to ε at δ = 10⁻⁵. Counting all attempted uploads covers the possibility that some chunks are observed even when an update is rejected. Budgets apply to one method and scenario run and would compose if multiple private runs on the same data were released. Whole-mine confidentiality, private metadata, and real deployments are outside this privacy model. The reported research budgets assume ideal randomness. The implementation uses Opacus's experimental non-cryptographic RNG mode.

The package is a single-process simulator. Offline performance metrics use synthetic held-out labels, and the run includes explicitly non-private baselines. The ε column describes the private model-training mechanism under the stated assumptions.

## Outputs

[Study report](results/study/REPORT.md) summarizes the supplied run. Every run writes the following artifacts.

| Artifact | Contents |
| --- | --- |
| `manifest.json` | Seeds, rounds, per-mine sizes, batch size, model size, input schema and DP settings |
| `sample_sizes.csv` | Candidate, received training and held-out test window counts by mine, scenario and replicate |
| `scores.csv`, `score_summary.csv` | Site and pooled accuracy, precision, recall, F1, paired F1 loss and replicate F1 spread |
| `rounds.csv`, `participation.csv` | Learning curves, delivery decisions, clipping and noise |
| `privacy.csv`, `privacy_summary.csv` | Site-specific ε and worst-site summary by experiment |
| `network.csv`, `network_summary.csv` | Delivery ratio, counts and loss, mean and p95 latency, delivered throughput and tunnel radio energy |
| `traces/` | Per-packet send and delivery times from ns-3 |
| `models/` | Federated PyTorch checkpoints |
| `*.png` | Convergence, privacy–utility and sensor network figures |

Throughput is delivered application bytes divided by simulated run duration. Packet delivery ratio uses attempted datagrams as the denominator. Latency is measured for delivered datagrams. Energy sums the five tunnel Wi-Fi radio energy models, including idle time. The two scenarios may have different simulated durations.

## Run inference

Generate a small synthetic example and classify it with one of the private checkpoints. The input shape is `(windows, 4, 12)`, in channel order stress, vibration, acoustic emissions, microseismic energy.

```bash
mkdir -p runs

python -c 'import numpy as np; from rockburst.data import MINES, generate; np.save("runs/example.npy", generate(MINES[0], 5, 301)[0])'
python -m rockburst.infer results/study/models/nominal-17-adaptive-1.2.pt runs/example.npy
```

The CLI prints normal or alert together with a model score for each window. This score is a softmax output from a synthetic model and has no field calibration.
