"""Generate independent seismic windows for three virtual mines."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import TensorDataset

CHANNELS = ("stress_mpa", "vibration_mm_s", "acoustic_hits", "microseismic_energy_j")
STEPS = 12
TEST_WINDOWS_PER_MINE = 2400


@dataclass(frozen=True)
class Mine:
    name: str
    depth_m: int
    windows: int
    geology: float


MINES = (
    Mine("A", 550, 16800, -0.25),
    Mine("B", 1050, 19200, 0.05),
    Mine("C", 1650, 21600, 0.35),
)


def generate(mine, count, seed):
    """Return raw windows and labels for the subsequent synthetic interval."""
    rng = np.random.default_rng(seed)
    pressure = rng.normal(mine.geology, 0.78, count)
    trend = rng.normal(0.07 + mine.geology / 3, 0.35, count)
    time = np.linspace(-1, 0, STEPS)
    phase = pressure[:, None] + trend[:, None] * time
    phase += rng.normal(0, 0.18, phase.shape)
    # Stress distribution anchored to Table 1 of doi:10.3390/su151813282.
    sigma = np.sqrt(np.log1p((48.07 / 57.73) ** 2))
    mu = np.log(57.73) - sigma**2 / 2
    stress = np.clip(np.exp(mu + sigma * phase), 2.6, 297.8)
    strength = np.clip(rng.normal(119.34 + 20 * mine.geology, 46.91, count), 20, 304.2)
    vibration = np.exp(0.05 + 0.75 * phase + rng.normal(0, 0.31, phase.shape))
    hits = rng.poisson(np.exp(1.45 + 0.55 * phase))
    energy = np.exp(2.8 + 1.1 * phase + rng.normal(0, 0.43, phase.shape))

    future = pressure + 1.1 * trend + rng.normal(0, 0.38, count)
    projected_stress = np.exp(mu + sigma * future)
    score = future + 0.32 * np.log(projected_stress / strength / 0.54)
    label = (score > 0.36).astype(np.int64)
    raw = np.stack((stress, vibration, hits, energy), axis=1).astype(np.float32)
    return raw, label


def dataset(raw, label):
    # Fixed, public transforms avoid fitting preprocessing to private data.
    transformed = np.log1p(raw)
    center = np.array([4.0, 0.72, 1.65, 2.85], dtype=np.float32)[None, :, None]
    return TensorDataset(torch.from_numpy(transformed - center), torch.from_numpy(label))
