"""Run the trace-driven study and save its research outputs."""
import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from .data import CHANNELS, MINES, STEPS, TEST_WINDOWS_PER_MINE, dataset, generate
from .learning import BATCH_SIZE, DELTA, PRIVATE_METHODS, federated, fit, metrics, model, predict, weights
from .transport import configure, read_trace, simulate

SCENARIOS = ("nominal", "stressed")
NOISE_LEVELS = (0.8, 1.2, 1.8)


def setup_sites(ns3, replay, output, scenario, seed, rounds, model_bytes):
    sites, network = [], []
    for i, mine in enumerate(MINES):
        path = output / "traces" / f"{scenario}-{seed}-{mine.name}.csv"
        if replay is None:
            ids, down, up, rows = simulate(ns3, mine, scenario, seed * 10 + i,
                                            rounds, model_bytes, path)
        else:
            shutil.copyfile(replay / path.name, path)
            ids, down, up, rows = read_trace(path, mine.windows, rounds, model_bytes)
        raw, labels = generate(mine, mine.windows, [seed, i, 0])
        test = dataset(*generate(mine, TEST_WINDOWS_PER_MINE, [seed, i, 1]))
        sites.append((mine, dataset(raw[ids], labels[ids]), test, down, up))
        network.extend({"scenario": scenario, "seed": seed, "mine": mine.name,
                        "depth_m": mine.depth_m, **row} for row in rows)
    return sites, network


def record(scores, context, method, noise, predictions):
    label = {**context, "method": method, "noise": noise}
    scores.append({**label, "mine": "pooled", **metrics(predictions)})
    scores.extend({**label, "mine": mine.name, **metrics([prediction])}
                  for mine, prediction in zip(MINES, predictions))


def run(args):
    torch.set_num_threads(2)
    if args.ns3 is not None:
        configure(args.ns3)
    args.output.mkdir(parents=True, exist_ok=False)
    for folder in ("traces", "models"):
        (args.output / folder).mkdir()
    scores, histories, networks, audits, budgets, sample_sizes = [], [], [], [], [], []
    model_bytes = sum(value.nbytes for value in weights(model()))
    for seed in args.seeds:
        for scenario in SCENARIOS:
            print(f"Running {scenario}, replicate {seed}", flush=True)
            torch.manual_seed(seed)
            initial = model()
            sites, network = setup_sites(args.ns3, args.replay_traces, args.output, scenario, seed,
                                         args.rounds, model_bytes)
            networks.extend(network)
            context = {"seed": seed, "scenario": scenario}
            sample_sizes.extend({
                **context, "mine": mine.name, "candidate_train_windows": mine.windows,
                "received_train_windows": len(train), "test_windows": len(test),
            } for mine, train, test, _, _ in sites)
            print(f"  Usable training windows: {sum(len(site[1]) for site in sites):,}", flush=True)
            tests = [site[2] for site in sites]
            generator = torch.Generator().manual_seed(seed)
            populated = [site[1] for site in sites if len(site[1])]
            epochs = args.rounds * args.epochs
            central = fit(initial, ConcatDataset(populated), generator, epochs) if populated else initial
            record(scores, context, "centralized", 0.0, [predict(central, test) for test in tests])
            local = [fit(initial, train, generator, epochs) if len(train) else initial
                     for _, train, _, _, _ in sites]
            record(scores, context, "local", 0.0, [predict(net, test) for net, test in zip(local, tests)])

            methods = [("fedavg", 0.0)]
            methods.extend((method, noise) for noise in args.noise_levels
                           for method in PRIVATE_METHODS)
            for method, noise in methods:
                result, history, audit, epsilons = federated(
                    initial, sites, args.rounds, args.epochs, method, noise, seed, args.log_clipping
                )
                record(scores, context, method, noise, [predict(result, test) for test in tests])
                label = {**context, "method": method, "noise": noise}
                histories.extend({**label, **row} for row in history)
                audits.extend({**label, **row} for row in audit)
                budgets.extend({**label, "mine": mine.name, "epsilon": epsilon,
                                "delta": DELTA if epsilon is not None else None}
                               for mine, epsilon in zip(MINES, epsilons))
                name = f"{scenario}-{seed}-{method}-{noise:g}.pt"
                torch.save(result.state_dict(), args.output / "models" / name)

    table = pd.DataFrame(scores)
    reference = table.loc[table.method == "fedavg"].set_index(["seed", "scenario", "mine"])["f1"]
    table["f1_loss_vs_fedavg"] = [
        reference.loc[row.seed, row.scenario, row.mine] - row.f1
        if row.method in PRIVATE_METHODS else np.nan
        for row in table.itertuples()
    ]
    tables = {
        "scores": table, "rounds": pd.DataFrame(histories), "network": pd.DataFrame(networks),
        "participation": pd.DataFrame(audits), "privacy": pd.DataFrame(budgets),
        "sample_sizes": pd.DataFrame(sample_sizes),
    }
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    manifest = {
        "seeds": args.seeds, "rounds": args.rounds, "local_epochs": args.epochs,
        "scenarios": SCENARIOS, "noise_levels": args.noise_levels, "delta": DELTA,
        "candidate_train_windows_per_mine": {mine.name: mine.windows for mine in MINES},
        "test_windows_per_mine": TEST_WINDOWS_PER_MINE,
        "target_batch_size": BATCH_SIZE,
        "replayed_traces": args.replay_traces is not None,
        "synthetic_only_clipping_diagnostics": args.log_clipping,
        "model_bytes": model_bytes, "steps": STEPS, "channels": CHANNELS,
        "package_versions": {
            package: version(package) for package in
            ("numpy", "pandas", "matplotlib", "scikit-learn", "torch", "flwr", "opacus")
        },
        "privacy_randomness": "Independent unrecorded per-site PyTorch generator seeds",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    from .report import create_report
    create_report(args.output, tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transport = parser.add_mutually_exclusive_group(required=True)
    transport.add_argument("--ns3", type=Path, help="Configured ns-3.43 source tree")
    transport.add_argument("--replay-traces", type=Path, help="Directory of saved ns-3 traces")
    parser.add_argument("--noise-levels", type=float, nargs="+", default=NOISE_LEVELS)
    parser.add_argument("--log-clipping", action="store_true",
                        help="Log unprivatized gradient diagnostics for synthetic data only")
    parser.add_argument("--output", type=Path, default=Path("runs/study"), help="New output directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1 or args.epochs < 1 or min(args.seeds) < 1:
        parser.error("Rounds, epochs, and seeds must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct replicate seeds")
    if any(not np.isfinite(n) or n <= 0 for n in args.noise_levels) or len(set(args.noise_levels)) != len(args.noise_levels):
        parser.error("Noise levels must be positive, finite and distinct")
    if args.ns3 is not None:
        args.ns3 = args.ns3.expanduser().resolve()
        if not (args.ns3 / "ns3").is_file() or not (args.ns3 / "scratch").is_dir():
            parser.error("--ns3 must point to an ns-3 source tree")
    if args.replay_traces is not None and not args.replay_traces.is_dir():
        parser.error("--replay-traces must point to a directory of saved traces")
    args.output = args.output.expanduser().resolve()
    if args.output.exists():
        parser.error("--output must be a new directory")
    run(args)


if __name__ == "__main__":
    main()
