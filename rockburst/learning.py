"""Site-local optimization and model-only Flower FedAvg."""
import copy
import math

import numpy as np
import torch
from flwr.server.strategy.aggregate import aggregate
from opacus.accountants import RDPAccountant
from opacus.grad_sample import GradSampleModule
from opacus.optimizers import DPOptimizer
from opacus.utils.uniform_sampler import UniformWithReplacementSampler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

DELTA = 1e-5
BATCH_SIZE = 256
FIXED_CLIP = 0.95
LEARNING_RATE = 0.24
PRIVATE_METHODS = ('fixed', 'adaptive', 'adaptive_scaled')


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


def fit(start, data, generator, epochs, privacy=None, noise=None, clip=None,
        learning_rate=LEARNING_RATE, diagnostics=None, log_clipping=False):
    net = copy.deepcopy(start).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate)
    batch_size = min(BATCH_SIZE, len(data))
    if privacy is None:
        loader = DataLoader(data, batch_size=batch_size, shuffle=True, generator=generator)
    else:
        sample_rate = batch_size / len(data)
        sampler = UniformWithReplacementSampler(
            num_samples=len(data), sample_rate=sample_rate, generator=generator,
            steps=math.ceil(len(data) / batch_size),
        )
        net = GradSampleModule(net)
        optimizer = DPOptimizer(
            optimizer, noise_multiplier=noise, max_grad_norm=clip,
            expected_batch_size=batch_size, generator=generator,
        )
        optimizer.attach_step_hook(privacy.get_optimizer_hook_fn(sample_rate=sample_rate))
    steps = sampled = clipped = 0
    for _ in range(epochs):
        if privacy is not None:
            loader = (data[indices] for indices in sampler)
        for x, y in loader:
            optimizer.zero_grad()
            scores = net(x)
            loss = F.cross_entropy(scores, y, ignore_index=-1, reduction="sum") / max(len(y), 1)
            loss.backward()
            if privacy is not None and log_clipping and len(y):
                norms = torch.stack([
                    p.grad_sample.flatten(start_dim=1).norm(2, dim=1)
                    for p in net.parameters()
                ]).norm(2, dim=0)
                clipped += (norms > clip).sum().item()
                sampled += len(y)
            optimizer.step()
            steps += 1
    if diagnostics is not None:
        diagnostics.update(optimizer_steps=steps,
                           sample_rate=sample_rate if privacy is not None else None,
                           expected_batch_size=batch_size,
                           sampled_gradients=sampled if privacy is not None and log_clipping else None,
                           clipped_gradients=clipped if privacy is not None and log_clipping else None,
                           clipped_fraction=clipped / sampled if sampled else None)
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


def federated(start, sites, rounds, epochs, method, noise, seed, log_clipping=False):
    net = copy.deepcopy(start)
    generators = [torch.Generator().manual_seed(seed + i) for i in range(len(sites))]
    private = method in PRIVATE_METHODS
    if private:
        for generator in generators:
            generator.seed()

    accountants = [RDPAccountant() for _ in sites] if private else [None] * len(sites)
    history = []
    audit = []
    for r in range(rounds):
        updates = []
        for i, (mine, training, _, down, up) in enumerate(sites):
            clip = adaptive_clip(mine.depth_m, len(training) / mine.windows)
            if method == "fixed":
                clip = FIXED_CLIP
            trained = bool(len(training) and down[r])
            accepted = bool(trained and up[r])
            lr = LEARNING_RATE * FIXED_CLIP / clip if method == "adaptive_scaled" else LEARNING_RATE
            details = {"optimizer_steps": 0, "sample_rate": None, "expected_batch_size": None}
            if trained:
                local = fit(net, training, generators[i], epochs, accountants[i], noise, clip,
                            lr, details, log_clipping=log_clipping)
                if accepted:
                    updates.append((weights(local), len(training)))
            audit.append({
                "round": r + 1, "mine": mine.name, "depth_m": mine.depth_m,
                "training_windows": len(training), "down_complete": bool(down[r]),
                "trained": trained, "up_complete": bool(up[r]), "accepted": accepted,
                "clip": clip if private and trained else None,
                "learning_rate": lr if trained else None,
                **details,
                "noise_std_sum": noise * clip if private and trained else None,
            })
        fedavg(net, updates)
        history.append({
            "round": r + 1, "updates": len(updates),
            **metrics([predict(net, test) for _, _, test, _, _ in sites]),
        })
    epsilons = [
        accountant.get_epsilon(DELTA) if len(accountant) else 0.0 for accountant in accountants
    ] if private else [None] * len(sites)
    return net, history, audit, epsilons
