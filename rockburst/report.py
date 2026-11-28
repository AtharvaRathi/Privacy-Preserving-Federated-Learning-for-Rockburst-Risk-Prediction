"""Summarize completed simulations and produce static experiment figures."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_report(output, tables):
    pooled = tables["scores"].query("mine == 'pooled'")
    group = pooled.groupby(["scenario", "method", "noise"], sort=False)
    avg = group[["accuracy", "precision", "recall", "f1", "f1_loss_vs_fedavg"]].mean()
    avg["f1_sd"] = group["f1"].std()
    avg.to_csv(output / "score_summary.csv")
    private = tables["privacy"].dropna(subset=["epsilon"])
    worst = private.groupby(["scenario", "method", "noise", "seed"])["epsilon"].max()
    budget = worst.groupby(level=[0, 1, 2]).agg(["mean", "max"])
    budget.to_csv(output / "privacy_summary.csv")
    network = tables["network"]
    network_stats = network.groupby(["scenario", "traffic"]).mean(numeric_only=True)
    network_stats.drop(columns=["seed", "depth_m"]).to_csv(output / "network_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (scenario, frame) in zip(axes, tables["rounds"].groupby("scenario", sort=False)):
        for (method, noise), series in frame.groupby(["method", "noise"], sort=False):
            if noise in (0, 1.2):
                curve = series.groupby("round")["f1"].mean()
                ax.plot(curve.index, curve, marker=".", label=method)
        ax.set(title=scenario.capitalize(), xlabel="Federated round", ylim=(0, 1))
    axes[0].set_ylabel("Mean pooled F1")
    axes[1].legend()
    save(fig, output / "learning_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (scenario, frame) in zip(axes, pooled.groupby("scenario", sort=False)):
        for method, marker in (("fixed", "o"), ("adaptive", "s"), ("adaptive_scaled", "^")):
            if (scenario, method) not in budget.index.droplevel("noise"):
                continue
            epsilon = budget.loc[(scenario, method), "mean"]
            utility = frame.loc[frame.method == method].groupby("noise")["f1"].mean()
            ax.plot(epsilon, utility.reindex(epsilon.index), marker=marker, label=method)
        ax.axhline(frame.loc[frame.method == "fedavg", "f1"].mean(),
                   color="0.4", linestyle=":", label="FedAvg")
        ax.set(title=scenario.capitalize(), xlabel="Mean worst-site epsilon", ylim=(0, 1))
    axes[0].set_ylabel("Mean pooled F1")
    axes[1].legend()
    save(fig, output / "privacy_utility.png")

    sensor = network.query("traffic == 'sensor'").groupby(["mine", "scenario"]).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, column, label in zip(axes, ("pdr", "latency_ms"),
                                 ("Delivery ratio", "Mean delivered latency (ms)")):
        sensor[column].unstack().plot.bar(ax=ax, rot=0, ylabel=label, xlabel="Mine")
    axes[0].set_ylim(0, 1)
    save(fig, output / "sensor_network.png")

    lines = [
        "# Rockburst simulation results", "",
        "Metrics are replicate means on independent synthetic test windows. Precision, recall and F1 use the alert class.",
        "", "## Sample sizes", "",
        "| Scenario | Replicate | Candidate training windows | Received training windows | Test windows |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    totals = tables["sample_sizes"].groupby(["scenario", "seed"]).sum(numeric_only=True)
    for (scenario, seed), row in totals.iterrows():
        lines.append(f"| {scenario} | {seed} | {row.candidate_train_windows:,} | "
                     f"{row.received_train_windows:,} | {row.test_windows:,} |")
    lines += [
        "", "## Prediction and privacy", "",
        "| Scenario | Method | Noise | Accuracy | Precision | Recall | F1 mean ± SD | F1 loss | Mean worst-site ε |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, row in avg.iterrows():
        scenario, method, noise = index
        epsilon = f"{budget.loc[index, 'mean']:.3f}" if index in budget.index else "—"
        loss = f"{row.f1_loss_vs_fedavg:+.3f}" if index in budget.index else "—"
        f1 = f"{row.f1:.3f} ± {row.f1_sd:.3f}" if group.size().loc[index] > 1 else f"{row.f1:.3f}"
        lines.append(f"| {scenario} | {method} | {noise:g} | {row.accuracy:.3f} | "
                     f"{row.precision:.3f} | {row.recall:.3f} | {f1} | {loss} | {epsilon} |")
    lines += ["", "Positive F1 loss indicates lower utility than paired non-private FedAvg. "
              "Each ε averages the maximum site budget in each replicate at δ = 10⁻⁵.", "",
              "## Network", "",
              "| Scenario | Traffic | Delivery ratio | Packets lost | Latency (ms) | Offered (kb/s) | Delivered (kb/s) | Duration (s) | Tunnel energy (J) |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (scenario, traffic), row in network_stats.iterrows():
        energy = f"{row.tunnel_radio_energy_j:.2f}" if traffic == "all" else "—"
        lines.append(f"| {scenario} | {traffic} | {row.pdr:.5f} | {row.packets_lost:.1f} | "
                     f"{row.latency_ms:.2f} | {row.offered_kbps:.2f} | {row.throughput_kbps:.2f} | {row.simulation_seconds:.2f} | {energy} |")
    lines += ["", "Network metrics average over mines and replicates. All federated methods use "
              "the same trace and fixed-size weights per scenario and replicate. Privacy changes "
              "the parameter values, while network traffic and energy remain identical in each comparison.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
