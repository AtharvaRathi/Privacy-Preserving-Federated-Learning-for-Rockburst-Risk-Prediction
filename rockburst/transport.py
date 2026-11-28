"""Build and consume per-mine packet traces from ns-3."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[1] / "network" / "rockburst-tunnel.cc"


def configure(ns3):
    target = ns3 / "scratch" / SOURCE.name
    if not target.exists() or target.read_bytes() != SOURCE.read_bytes():
        shutil.copyfile(SOURCE, target)
    subprocess.run([str(ns3 / "ns3"), "build", "rockburst-tunnel"], cwd=ns3, check=True)


def simulate(ns3, mine, scenario, seed, rounds, model_bytes, output):
    flags = {
        "windows": mine.windows,
        "rounds": rounds,
        "depth": mine.depth_m,
        "scenario": scenario,
        "seed": seed,
        "modelBytes": model_bytes,
    }
    # ns-3 CommandLine string conversion truncates values at whitespace.
    with tempfile.TemporaryDirectory(prefix="rockburst-") as temp:
        trace_path = Path(temp) / "trace.csv"
        flags["output"] = trace_path
        command = [str(ns3 / "ns3"), "run", "--no-build", "rockburst-tunnel", "--"]
        command.extend(f"--{key}={value}" for key, value in flags.items())
        subprocess.run(command, cwd=ns3, check=True)
        shutil.copyfile(trace_path, output)
    return read_trace(output, mine.windows, rounds, model_bytes)


def read_trace(path, windows, rounds, model_bytes):
    trace = pd.read_csv(path)
    summary = trace.loc[trace.kind == "summary"].iloc[0]
    packets = trace.loc[trace.kind != "summary"]
    fragments = (model_bytes + 999) // 1000
    expected_sizes = [min(1000, model_bytes - i * 1000) + 12 for i in range(fragments)]
    if int(summary.bytes) != fragments or not packets.kind.isin(("sensor", "up", "down")).all():
        raise ValueError(f"Invalid transfer schema in {path}")
    sensor = packets.loc[packets.kind == "sensor"]
    if not np.array_equal(sensor["index"], np.arange(windows)):
        raise ValueError(f"Sensor sequence must uniquely enumerate candidate windows in {path}")
    complete = {}
    for kind in ("down", "up"):
        groups = {r: group for r, group in packets.loc[packets.kind == kind].groupby("index")}
        expected = set(range(rounds)) if kind == "down" else set(np.flatnonzero(complete["down"]))
        if groups.keys() != expected:
            raise ValueError(f"Unexpected {kind} round schedule in {path}")
        complete[kind] = np.zeros(rounds, dtype=bool)
        for r, group in groups.items():
            # The sender logs once per chunk in order. The receiver deduplicates by packet sequence.
            if group.sort_values("sent_s").bytes.tolist() != expected_sizes:
                raise ValueError(f"Invalid {kind} chunk sequence in round {r} of {path}")
            complete[kind][r] = (group.received_s >= 0).all()
    down, up = complete["down"], complete["up"]
    sensor_ids = sensor.loc[sensor.received_s >= 0, "index"].to_numpy(dtype=int)
    metrics = []
    for kind in ("sensor", "down", "up", "all"):
        sent = packets if kind == "all" else packets.loc[packets.kind == kind]
        got = sent.loc[sent.received_s >= 0]
        delay = (got.received_s - got.sent_s) * 1000
        metrics.append({
            "traffic": kind,
            "packets_sent": len(sent),
            "packets_received": len(got),
            "packets_lost": len(sent) - len(got),
            "pdr": len(got) / len(sent) if len(sent) else np.nan,
            "latency_ms": delay.mean(),
            "latency_p95_ms": delay.quantile(0.95),
            "throughput_kbps": got.bytes.sum() * 8 / summary.sent_s / 1000,
            "offered_kbps": sent.bytes.sum() * 8 / summary.sent_s / 1000,
            "delivered_udp_bytes": got.bytes.sum(),
            "tunnel_radio_energy_j": summary.received_s if kind == "all" else np.nan,
            "simulation_seconds": summary.sent_s,
        })
    return sensor_ids, down, up, metrics
