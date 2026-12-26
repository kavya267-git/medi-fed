"""Record-level DP-SGD for a hospital's local training (Abadi et al., "Deep Learning with Differential Privacy", 2016).

At every optimiser step:

1. a batch is drawn by **Poisson sampling**: each training record is included independently with probability
   ``q = batch_size / n`` (what the RDP accountant assumes);
2. the gradient of every record in the batch is computed **separately** and clipped to L2 norm ``clip_norm`` (C);
3. the clipped gradients are summed and Gaussian noise with standard deviation ``noise_multiplier * C`` is added
   to every coordinate;
4. the noisy sum is divided by the expected batch size ``q * n`` and handed to the optimiser (Adam). Anything the
   optimiser does with it afterwards is post-processing.

The privacy cost of the round, ``epochs * ceil(n / batch_size)`` steps of the sampled Gaussian mechanism, is
recorded by the hospital's ``RDPAccountant`` (``ml/privacy/accountant.py``). The protected unit is one patient
record of this hospital.

What the guarantee does not cover, stated plainly:
- batch-normalisation layers are frozen (evaluation mode) during DP-SGD, so their running statistics are not
  updated from the data and are sent as received;
- class weighting is switched off under DP-SGD (the weights are computed from the data, which would add a
  privacy cost the accountant does not count);
- the TabNet sparsity regulariser is not applied under DP-SGD (it is a data-dependent term outside the clipping);
- FedProx's proximal term is applied after the noise: it depends only on the model, not on the records.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Iterator, Optional

import numpy as np

MECHANISM = "DP-SGD (RDP accountant)"
DEFAULT_CLIP_NORM = 1.0
DEFAULT_NOISE_MULTIPLIER = 1.1
DEFAULT_TARGET_DELTA = 1e-5
DEFAULT_MAX_EPSILON = 10.0


class PrivacyBudgetExhausted(RuntimeError):
    """This hospital's privacy budget would be exceeded by the round; the message says by how much."""


@dataclass
class DPSGDConfig:
    clip_norm: float = DEFAULT_CLIP_NORM
    noise_multiplier: float = DEFAULT_NOISE_MULTIPLIER
    target_delta: float = DEFAULT_TARGET_DELTA
    max_epsilon: float = DEFAULT_MAX_EPSILON

    def validate(self) -> None:
        if not self.clip_norm > 0:
            raise ValueError("clip_norm must be positive")
        if not self.noise_multiplier > 0:
            raise ValueError("noise_multiplier must be positive for DP-SGD")
        if not 0 < self.target_delta < 1:
            raise ValueError("target_delta must be between 0 and 1")
        if not self.max_epsilon > 0:
            raise ValueError("max_epsilon must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "DPSGDConfig":
        payload = payload or {}
        known = {k: float(payload[k]) for k in ("clip_norm", "noise_multiplier", "target_delta", "max_epsilon") if k in payload}
        if "delta" in payload and "target_delta" not in known:
            known["target_delta"] = float(payload["delta"])
        return cls(**known)


# ---------------------------------------------------------------------------------------------------- pieces
def sampling_rate(n: int, batch_size: int) -> float:
    """Probability that one record is in a step's batch."""
    if n < 1:
        raise ValueError("No training records")
    return min(1.0, batch_size / n)


def steps_per_round(n: int, batch_size: int, local_epochs: int) -> int:
    """Optimiser steps in one round: ``ceil(n / batch_size)`` per epoch."""
    return int(local_epochs) * max(1, math.ceil(n / batch_size))


def noise_std(clip_norm: float, noise_multiplier: float) -> float:
    """Standard deviation of the Gaussian noise added to the sum of clipped gradients: sigma = z * C."""
    return float(noise_multiplier) * float(clip_norm)


def classic_gaussian_sigma(epsilon: float, delta: float, clip_norm: float) -> float:
    """The classical calibration of the Gaussian mechanism for one release with sensitivity C:
    ``sigma = C * sqrt(2 ln(1.25 / delta)) / epsilon`` (Dwork and Roth, 2014, Theorem 3.22; valid for epsilon < 1).

    Shown for reference. DP-SGD sets the noise by the noise multiplier and lets the RDP accountant compute the
    epsilon over all steps, which is much tighter than adding this per step."""
    if not (epsilon > 0 and 0 < delta < 1 and clip_norm > 0):
        raise ValueError("epsilon and clip_norm must be positive and delta between 0 and 1")
    return clip_norm * math.sqrt(2 * math.log(1.25 / delta)) / epsilon


def clip_per_sample(grads: np.ndarray, clip_norm: float) -> tuple:
    """Clip every row (one record's flattened gradient) to L2 norm ``clip_norm``. Returns (clipped, norms)."""
    grads = np.asarray(grads, dtype=np.float64)
    norms = np.linalg.norm(grads.reshape(len(grads), -1), axis=1)
    factors = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
    return grads * factors.reshape((-1,) + (1,) * (grads.ndim - 1)), norms


def poisson_batches(n: int, q: float, steps: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Indices of each step's batch: every record included independently with probability q."""
    for _ in range(steps):
        yield np.flatnonzero(rng.random(n) < q)


def round_report(config: DPSGDConfig, n: int, batch_size: int, local_epochs: int, epsilon: float, rounds: int,
                 clipped_share: Optional[float] = None) -> dict:
    """What the hospital tells the coordinator about the round's privacy (aggregates only)."""
    return {
        "enabled": True,
        "mechanism": MECHANISM,
        "clip_norm": config.clip_norm,
        "noise_multiplier": config.noise_multiplier,
        "noise_std": noise_std(config.clip_norm, config.noise_multiplier),
        "sampling_rate": round(sampling_rate(n, batch_size), 6),
        "steps": steps_per_round(n, batch_size, local_epochs),
        "delta": config.target_delta,
        "max_epsilon": config.max_epsilon,
        "epsilon_spent": round(float(epsilon), 6),
        "rounds_with_dp": int(rounds),
        "clipped_share": None if clipped_share is None else round(float(clipped_share), 4),
    }


# ---------------------------------------------------------------------------------------------------- numpy MLP
def mlp_clipped_sum(adapter, params: dict, xb: np.ndarray, yb: np.ndarray, clip_norm: float) -> tuple:
    """For the two-layer MLP: the sum of the records' gradients (of the cross-entropy, each record separately),
    each clipped to ``clip_norm``, and every record's gradient norm before clipping. Exact; the norms use
    ||outer(a, b)||^2 = ||a||^2 ||b||^2, so no per-record copy of the weights is built.
    Returns ``(clipped_sum, norms, probs)``."""
    hidden, probs = adapter._forward(params, xb)
    gl = probs.copy()
    gl[np.arange(len(yb)), yb] -= 1.0  # per-record gradient of the loss w.r.t. the logits
    gh = (gl @ params["W2"].T) * (hidden > 0)
    sq = (
        np.sum(hidden**2, axis=1) * np.sum(gl**2, axis=1) + np.sum(gl**2, axis=1)
        + np.sum(xb**2, axis=1) * np.sum(gh**2, axis=1) + np.sum(gh**2, axis=1)
    )
    norms = np.sqrt(sq)
    factor = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
    glc, ghc = gl * factor[:, None], gh * factor[:, None]
    grads = {"W2": hidden.T @ glc, "b2": glc.sum(axis=0), "W1": xb.T @ ghc, "b1": ghc.sum(axis=0)}
    return grads, norms, probs


def train_numpy_mlp(adapter, weights, dataset, config, dp: DPSGDConfig):
    """DP-SGD for the numpy-reference two-layer MLP. Per-record gradients are exact and their norms are computed
    in closed form, so no per-record copy of the weights is materialised."""
    from ml.common.types import TrainResult

    started = time.perf_counter()
    features = adapter._prepare(dataset.X).astype(np.float64)
    labels = np.asarray(dataset.y, dtype=np.int64)
    n = len(labels)
    if n < 2:
        raise ValueError("Local training needs at least 2 samples")
    q = sampling_rate(n, config.batch_size)
    steps_epoch = max(1, math.ceil(n / config.batch_size))
    params = {k: np.asarray(v, dtype=np.float64).copy() for k, v in weights.items()}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(p) for k, p in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    rng = np.random.default_rng(config.seed)
    sigma = noise_std(dp.clip_norm, dp.noise_multiplier)
    step, history, clipped, seen_total = 0, [], 0, 0
    for epoch in range(config.local_epochs):
        loss_sum, correct, seen = 0.0, 0, 0
        for batch in poisson_batches(n, q, steps_epoch, rng):
            grads = {k: np.zeros_like(p) for k, p in params.items()}
            if len(batch):
                xb, yb = features[batch], labels[batch]
                grads, norms, probs = mlp_clipped_sum(adapter, params, xb, yb, dp.clip_norm)
                loss_sum += float(-np.sum(np.log(np.clip(probs[np.arange(len(yb)), yb], 1e-12, 1.0))))
                correct += int(np.sum(np.argmax(probs, axis=1) == yb))
                seen += len(batch)
                clipped += int(np.sum(norms > dp.clip_norm))
                seen_total += len(batch)
            step += 1
            for key in params:
                noisy = (grads[key] + rng.normal(0.0, sigma, size=params[key].shape)) / (q * n)
                m[key] = beta1 * m[key] + (1 - beta1) * noisy
                v[key] = beta2 * v[key] + (1 - beta2) * noisy**2
                m_hat = m[key] / (1 - beta1**step)
                v_hat = v[key] / (1 - beta2**step)
                params[key] -= config.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        history.append({"epoch": epoch + 1, "loss": loss_sum / max(seen, 1), "accuracy": correct / max(seen, 1)})
    return TrainResult(
        weights={k: p.astype(np.float32) for k, p in params.items()},
        num_samples=n,
        history=history,
        duration_seconds=time.perf_counter() - started,
        dp_clipped_share=clipped / max(seen_total, 1),
    )


# ---------------------------------------------------------------------------------------------------- PyTorch
def train_torch(adapter, weights, dataset, config, dp: DPSGDConfig):
    """DP-SGD for a PyTorch adapter. Per-record gradients come from ``torch.func`` (vmap over grad); a model whose
    layers vmap cannot batch (an LSTM, for example) falls back to one backward pass per record, which gives the
    same gradients more slowly."""
    import torch
    import torch.nn as nn
    from torch.func import functional_call, grad, vmap

    from ml.common.torch_adapter import resolve_device, state_dict_to_weights
    from ml.common.types import TrainResult

    started = time.perf_counter()
    n = len(dataset)
    if n < 2:
        raise ValueError("Local training needs at least 2 samples")
    torch.manual_seed(config.seed)
    device = resolve_device()
    model = adapter.load_model(weights).to(device)
    model.train()
    for module in model.modules():  # frozen batch normalisation: no statistics taken from the records
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
    names = [name for name, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config.learning_rate)
    anchor = [p.detach().clone() for p in trainable] if config.proximal_mu > 0 else None
    labels = np.asarray(dataset.y, dtype=np.int64)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    q = sampling_rate(n, config.batch_size)
    steps_epoch = max(1, math.ceil(n / config.batch_size))
    rng = np.random.default_rng(config.seed)
    sigma = noise_std(dp.clip_norm, dp.noise_multiplier)
    generator = torch.Generator(device="cpu").manual_seed(config.seed + 7)

    def one_loss(params, buffers, x, y):
        out = functional_call(model, (params, buffers), (x.unsqueeze(0),))
        return loss_fn(out, y.unsqueeze(0))

    per_record = vmap(grad(one_loss), in_dims=(None, None, 0, 0), randomness="different")
    use_vmap = True
    history, clipped, seen_total = [], 0, 0
    for epoch in range(config.local_epochs):
        loss_sum, correct, seen = 0.0, 0, 0
        for batch in poisson_batches(n, q, steps_epoch, rng):
            summed = [torch.zeros_like(p) for p in trainable]
            if len(batch):
                inputs = adapter.to_input(dataset.X[batch]).to(device)
                targets = torch.from_numpy(labels[batch]).to(device)
                params = {k: p.detach() for k, p in zip(names, trainable)}
                buffers = {k: b.detach() for k, b in model.named_buffers()}
                grads = None
                if use_vmap:
                    try:
                        g = per_record(params, buffers, inputs, targets)
                        grads = [g[k] for k in names]
                    except (RuntimeError, NotImplementedError):
                        use_vmap = False
                if grads is None:
                    rows = []
                    for i in range(len(batch)):
                        model.zero_grad(set_to_none=True)
                        loss_fn(model(inputs[i : i + 1]), targets[i : i + 1]).backward()
                        rows.append([p.grad.detach().clone() for p in trainable])
                    grads = [torch.stack([r[j] for r in rows]) for j in range(len(trainable))]
                flat = torch.cat([g.reshape(len(batch), -1) for g in grads], dim=1)
                norms = flat.norm(dim=1)
                factor = torch.clamp(dp.clip_norm / (norms + 1e-12), max=1.0)
                clipped += int((norms > dp.clip_norm).sum().item())
                seen_total += len(batch)
                summed = [(g * factor.view((-1,) + (1,) * (g.dim() - 1))).sum(dim=0) for g in grads]
                with torch.no_grad():
                    logits = model(inputs)
                    loss_sum += float(loss_fn(logits, targets).item())
                    correct += int((logits.argmax(dim=1) == targets).sum().item())
                    seen += len(batch)
            optimizer.zero_grad(set_to_none=True)
            for p, s, k in zip(trainable, summed, range(len(trainable))):
                noise = torch.normal(0.0, sigma, size=p.shape, generator=generator).to(p.device)
                p.grad = (s + noise) / (q * n)
                if anchor is not None:
                    p.grad = p.grad + config.proximal_mu * (p.detach() - anchor[k])
            optimizer.step()
        history.append({"epoch": epoch + 1, "loss": loss_sum / max(seen, 1), "accuracy": correct / max(seen, 1)})
    model.eval()
    return TrainResult(
        weights=state_dict_to_weights(model.state_dict()),
        num_samples=n,
        history=history,
        duration_seconds=time.perf_counter() - started,
        dp_clipped_share=clipped / max(seen_total, 1),
    )


def train_dp_sgd(adapter, weights, dataset, config, dp: DPSGDConfig):
    """Dispatch to the backend's DP-SGD loop."""
    dp.validate()
    if getattr(adapter, "backend", "") == "pytorch":
        return train_torch(adapter, weights, dataset, config, dp)
    return train_numpy_mlp(adapter, weights, dataset, config, dp)

