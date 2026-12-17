"""Model and data functions from the public December 14 project notebook (unchanged)."""
from pathlib import Path
import hashlib
from urllib.request import urlretrieve
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
SEED = 42
MC_PASSES = 128
DROPOUT_RATE = 0.1


def fit_classifier(points, labels, hidden_size, *, seed=SEED + 2, epochs=600):
    torch.manual_seed(seed)
    layers = [nn.Dropout(DROPOUT_RATE)]
    if hidden_size:
        layers += [nn.Linear(2, hidden_size), nn.Tanh(), nn.Dropout(DROPOUT_RATE)]
    model = nn.Sequential(*layers, nn.Linear(hidden_size or 2, 2))

    inputs = torch.from_numpy(points)
    targets = torch.from_numpy(labels)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(model(inputs), targets).backward()
        optimizer.step()
    return model.eval()


def entropy(probabilities):
    return -torch.special.xlogy(probabilities, probabilities).sum(dim=-1)


@torch.inference_mode()
def mc_probabilities(model, points, *, seed=SEED + 4):
    torch.manual_seed(seed)
    inputs = torch.from_numpy(points)
    # Layers before the first dropout have the same output on every pass.
    layers = list(model)
    first_mask = next((i for i, layer in enumerate(layers) if isinstance(layer, nn.Dropout)), len(layers))
    for layer in layers[:first_mask]:
        inputs = layer(inputs)
    draws = []
    for _ in range(MC_PASSES):
        values = inputs
        for layer in layers[first_mask:]:
            if isinstance(layer, nn.Dropout):
                # Each pass uses one shared mask for all points.
                mask = nn.functional.dropout(torch.ones_like(values[:1]), p=layer.p, training=True)
                values = values * mask
            else:
                values = layer(values)
        draws.append(values.softmax(dim=-1))

    return torch.stack(draws)


def nll_per_point(probabilities, labels):
    correct_class_p = probabilities[np.arange(len(labels)), labels]
    return -np.log(np.clip(correct_class_p, 1e-12, 1))


def decompose(draws):
    p = draws.double().mean(0)
    hp = entropy(p)
    hc = entropy(draws.double()).mean(0)
    bald = hp - hc
    assert bald.min() > -1e-7 and torch.isfinite(hp).all()
    return p.numpy(), {"Confidence": (1-p.max(-1).values).numpy(),
                       "Entropy": hp.numpy(), "Conditional": hc.numpy(),
                       "BALD": bald.numpy()}


def class_one_probability(points, ambiguity):
    signal = np.tanh(2 * points[:, 0]) * np.tanh(2 * points[:, 1])
    return 0.5 + (0.5 - ambiguity) * signal


def sample_training_points(size, coverage, seed):
    rng = np.random.default_rng(seed)
    quadrant_signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float32)
    weights = np.array([1.0, 1.0, 1.0, coverage])
    quadrant = rng.choice(4, size=size, p=weights / weights.sum())
    magnitudes = rng.uniform(0, 2, size=(size, 2)).astype(np.float32)
    return magnitudes * quadrant_signs[quadrant]


def digit_fit(x, y, seed, *, width=128):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(784, width), nn.ReLU(), nn.Dropout(.25), nn.Linear(width, 10))
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    for epoch in range(35):
        for ids in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(net(x[ids]), y[ids]).backward()
            opt.step()
    return net.eval()
