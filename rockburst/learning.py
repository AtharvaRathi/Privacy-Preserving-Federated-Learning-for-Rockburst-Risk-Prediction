"""Site-local optimization and model-only Flower FedAvg."""
import copy

import numpy as np
import torch
from flwr.server.strategy.aggregate import aggregate
from opacus import PrivacyEngine
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

DELTA = 1e-5
BATCH_SIZE = 256


def model():
    return nn.Sequential(
        nn.Conv1d(4, 12, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv1d(12, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(3),
        nn.Flatten(),
        nn.Linear(24, 2),
    )


def fit(start, data, generator, epochs, privacy=None, noise=None, clip=None):
    net = copy.deepcopy(start).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.24)
    loader = DataLoader(data, batch_size=min(BATCH_SIZE, len(data)), shuffle=True, generator=generator)
    if privacy is not None:
        net, optimizer, loader = privacy.make_private(
            module=net,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=noise,
            max_grad_norm=clip,
            noise_generator=generator,
        )
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            # Poisson sampling can return an empty batch. Step still adds noise.
            scores = net(x)
            if len(y):
                loss = F.cross_entropy(scores, y, ignore_index=-1, reduction="sum") / len(y)
            else:
                loss = scores.sum()
            loss.backward()
            optimizer.step()
    return net.to_standard_module() if privacy is not None else net


def weights(net):
    return [tensor.detach().cpu().numpy().copy() for tensor in net.state_dict().values()]


def fedavg(net, updates):
    if updates:
        combined = aggregate(updates)
        net.load_state_dict({
            key: torch.from_numpy(value) for key, value in zip(net.state_dict(), combined)
        })


@torch.no_grad()
def predict(net, data):
    net.eval()
    x, y = data.tensors
    return y.numpy(), net(x).argmax(dim=1).numpy()


def metrics(predictions):
    true, pred = (np.concatenate(parts) for parts in zip(*predictions))
    precision, recall, f1, _ = precision_recall_fscore_support(
        true, pred, average="binary", zero_division=0
    )
    return dict(accuracy=accuracy_score(true, pred), precision=precision, recall=recall, f1=f1)


def adaptive_clip(depth_m, sensor_pdr):
    # Public calibration only. For a given noise multiplier, C changes signal
    # clipping and absolute noise together and cancels out of the RDP formula.
    return float(np.clip(0.95 - 0.00027 * (depth_m - 550) - 0.55 * (1 - sensor_pdr),
                         0.30, 0.95))


def federated(start, sites, rounds, epochs, method, noise, seed):
    net = copy.deepcopy(start)
    generators = [torch.Generator().manual_seed(seed + i) for i in range(len(sites))]
    private = method in ("fixed", "adaptive")
    if private:
        for generator in generators:
            generator.seed()

    engines = [PrivacyEngine(accountant="rdp") for _ in sites] if private else [None] * len(sites)
    history = []
    audit = []
    for r in range(rounds):
        updates = []
        for i, (mine, training, _, down, up) in enumerate(sites):
            clip = adaptive_clip(mine.depth_m, len(training) / mine.windows)
            if method == "fixed":
                clip = 0.95
            trained = bool(len(training) and down[r])
            accepted = bool(trained and up[r])
            if trained:
                local = fit(net, training, generators[i], epochs, engines[i], noise, clip)
                if accepted:
                    updates.append((weights(local), len(training)))
            audit.append({
                "round": r + 1, "mine": mine.name, "depth_m": mine.depth_m,
                "training_windows": len(training), "down_complete": bool(down[r]),
                "trained": trained, "up_complete": bool(up[r]), "accepted": accepted,
                "clip": clip if private else None,
                "noise_std_sum": noise * clip if private else None,
            })
        fedavg(net, updates)
        history.append({
            "round": r + 1, "updates": len(updates),
            **metrics([predict(net, test) for _, _, test, _, _ in sites]),
        })
    epsilons = [
        engine.get_epsilon(DELTA) if len(engine.accountant) else 0.0 for engine in engines
    ] if private else [None] * len(sites)
    return net, history, audit, epsilons
