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
    trace = pd.read_csv(output)
    summary = trace.loc[trace.kind == "summary"].iloc[0]
    packets = trace.loc[trace.kind != "summary"]
    delivered = packets.loc[packets.received_s >= 0]
    received = {
        kind: delivered.loc[delivered.kind == kind].groupby("index").size().to_dict()
        for kind in ("up", "down")
    }
    fragments = int(summary.bytes)
    down = np.array([received["down"].get(r, 0) == fragments for r in range(rounds)])
    up = np.array([received["up"].get(r, 0) == fragments for r in range(rounds)])
    sensor_ids = delivered.loc[delivered.kind == "sensor", "index"].to_numpy(dtype=int)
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
            "tunnel_radio_energy_j": summary.received_s if kind == "all" else np.nan,
            "simulation_seconds": summary.sent_s,
        })
    return sensor_ids, down, up, metrics
