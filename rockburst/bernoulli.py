"""Compare traced FedAvg with independent losses calibrated to saved ns-3 traces."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import MINES, TEST_WINDOWS_PER_MINE, dataset, generate
from .experiment import SCENARIOS
from .learning import federated, model, weights
from .transport import read_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True, help="Completed follow-up results")
    parser.add_argument("--traces", type=Path, required=True, help="Original ns-3 traces")
    parser.add_argument("--output", type=Path, required=True, help="New CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    scores = pd.read_csv(args.audit / "scores.csv").query("mine == 'pooled' and method == 'fedavg'")
    traced_updates = (pd.read_csv(args.audit / "rounds.csv").query("method == 'fedavg'")
                      .groupby(["scenario", "seed"])["updates"].sum())
    manifest = json.loads((args.audit / "manifest.json").read_text())
    rounds, epochs = manifest["rounds"], manifest["local_epochs"]
    torch.set_num_threads(2)
    nbytes = sum(arr.nbytes for arr in weights(model()))
    chunks = (nbytes + 999) // 1000
    rows = []
    for row in scores.itertuples():
        seed, scenario = row.seed, row.scenario
        torch.manual_seed(seed)
        initial = model()
        sites = []
        trace_windows = 0
        for i, mine in enumerate(MINES):
            trace = args.traces / f"{scenario}-{seed}-{mine.name}.csv"
            ids, _, _, stats = read_trace(trace, mine.windows, rounds, nbytes)
            trace_windows += len(ids)
            sensor, downlink, uplink = (stat["pdr"] for stat in stats[:3])
            rng = np.random.default_rng([seed, i, SCENARIOS.index(scenario), 2])
            mask = rng.random(mine.windows) < sensor
            down = (rng.random((rounds, chunks)) < downlink).all(axis=1)
            # For a trace with no attempts, retain its absence of uplink evidence.
            up = down & (rng.random((rounds, chunks)) < uplink).all(axis=1)
            raw, labels = generate(mine, mine.windows, [seed, i, 0])
            test = dataset(*generate(mine, TEST_WINDOWS_PER_MINE, [seed, i, 1]))
            sites.append((mine, dataset(raw[mask], labels[mask]), test, down, up))
        _, history, _, _ = federated(initial, sites, rounds, epochs, "fedavg", 0, seed)
        rows.append({
            "scenario": scenario, "seed": seed, "ns3_f1": row.f1,
            "bernoulli_f1": history[-1]["f1"], "ns3_training_windows": trace_windows,
            "bernoulli_training_windows": sum(len(site[1]) for site in sites),
            "ns3_accepted_updates": traced_updates.loc[scenario, seed],
            "bernoulli_accepted_updates": sum(r["updates"] for r in history),
        })
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
