"""Classify an array of seismic windows using a saved checkpoint."""
import argparse

import numpy as np
import torch

from .data import CHANNELS, STEPS, dataset
from .learning import model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("windows", help="NumPy .npy array with shape (N, 4, 12)")
    args = parser.parse_args()
    raw = np.load(args.windows, allow_pickle=False)
    if (raw.ndim != 3 or raw.shape[1:] != (len(CHANNELS), STEPS) or not len(raw)
            or not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw)
            or not np.isfinite(raw).all() or (raw < 0).any()
            or (raw > np.finfo(np.float32).max).any()):
        parser.error("Expected a non-empty (N, 4, 12) array of finite non-negative readings")
    inputs, _ = dataset(raw.astype(np.float32), np.zeros(len(raw), dtype=np.int64)).tensors
    net = model()
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    net.eval()
    print("window,alert_probability,prediction")
    with torch.inference_mode():
        scores = net(inputs).softmax(dim=1)[:, 1]
    for i, probability in enumerate(scores.tolist()):
        print(f"{i},{probability:.6f},{'alert' if probability > 0.5 else 'normal'}")


if __name__ == "__main__":
    main()
