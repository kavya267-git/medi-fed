"""Rényi differential privacy (RDP) accountant for DP-SGD, kept by each hospital.

DP-SGD (``ml/privacy/dp_sgd.py``) releases, at every optimiser step, the sum of the per-record gradients of a
Poisson-sampled batch, each clipped to norm ``C``, plus Gaussian noise of standard deviation ``sigma * C``. One
step is the **sampled Gaussian mechanism** with sampling rate ``q`` and noise multiplier ``sigma``. Its RDP at an
integer order ``alpha`` (Mironov, Talwar and Zhang, "Rényi Differential Privacy of the Sampled Gaussian
Mechanism", 2019, Section 3.3) is

    RDP(alpha) = 1 / (alpha - 1) * log sum_{k=0..alpha} C(alpha, k) (1 - q)^(alpha - k) q^k exp((k^2 - k) / (2 sigma^2))

and with ``q = 1`` (every record in every step) it is the plain Gaussian mechanism, ``alpha / (2 sigma^2)``.
RDP composes by addition, so ``T`` steps cost ``T * RDP(alpha)`` at every order. The (epsilon, delta) guarantee
after any number of steps is the best over the orders of the conversion of Balle et al. (2020, Theorem 21):

    epsilon = RDP(alpha) + log((alpha - 1) / alpha) - (log delta + log alpha) / (alpha - 1)

The protected unit is **one patient record** of this hospital's training data (add/remove adjacency), for every
round the hospital took part in with DP-SGD. The state is saved in the hospital's own storage (``save``/``load``)
so the budget survives restarts; only the resulting (epsilon, delta) is reported to the coordinator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

#: Integer Rényi orders from 2 to 256.
DEFAULT_ORDERS: tuple = tuple(range(2, 257))
STATE_VERSION = 1


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi, lo = max(a, b), min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


def sampled_gaussian_rdp(q: float, noise_multiplier: float, order: int) -> float:
    """RDP at one integer ``order`` of one step of the sampled Gaussian mechanism."""
    if not 0 <= q <= 1:
        raise ValueError("The sampling rate q must be between 0 and 1")
    if noise_multiplier <= 0:
        return math.inf
    if int(order) != order or order < 2:
        raise ValueError("Orders must be integers of at least 2")
    order = int(order)
    if q == 0:
        return 0.0
    if q == 1:
        return order / (2 * noise_multiplier**2)
    log_a = -math.inf
    log_q, log_1q = math.log(q), math.log1p(-q)
    for k in range(order + 1):
        term = (
            math.lgamma(order + 1) - math.lgamma(k + 1) - math.lgamma(order - k + 1)
            + k * log_q + (order - k) * log_1q
            + (k * k - k) / (2 * noise_multiplier**2)
        )
        log_a = _log_add(log_a, term)
    return log_a / (order - 1)


def rdp_vector(q: float, noise_multiplier: float, steps: int, orders: Sequence[int] = DEFAULT_ORDERS) -> np.ndarray:
    """RDP of ``steps`` steps at every order (composition by addition)."""
    return np.array([steps * sampled_gaussian_rdp(q, noise_multiplier, a) for a in orders], dtype=np.float64)


def rdp_to_dp(rdp: Sequence[float], delta: float, orders: Sequence[int] = DEFAULT_ORDERS) -> tuple:
    """(epsilon, best order) for the given delta, from RDP at each order (Balle et al., 2020, Theorem 21)."""
    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1")
    orders_arr = np.asarray(orders, dtype=np.float64)
    rdp_arr = np.asarray(rdp, dtype=np.float64)
    eps = rdp_arr + np.log((orders_arr - 1) / orders_arr) - (math.log(delta) + np.log(orders_arr)) / (orders_arr - 1)
    eps = np.where(np.isnan(eps), np.inf, eps)
    best = int(np.argmin(eps))
    return max(float(eps[best]), 0.0), int(orders_arr[best])


def rdp_state(accountant: "RDPAccountant") -> dict:
    """What a hospital may tell the coordinator about its accountant: the RDP at each order 2-256 (``rdp``).

    It depends only on the noise multiplier, sampling rate and number of steps of each round, never on a record,
    and lets the coordinator compute, with ``rdp_vector`` and ``rdp_to_dp``, what a next round would bring the
    hospital to. Empty when the accountant uses other orders.
    """
    if tuple(accountant.orders) != DEFAULT_ORDERS:
        return {}
    return {"rdp": [float(x) for x in accountant.rdp]}


@dataclass
class RoundCharge:
    round_id: str
    sampling_rate: float
    noise_multiplier: float
    steps: int
    epsilon_after: float


@dataclass
class RDPAccountant:
    """Cumulative privacy spent by one hospital on one dataset (one modality), across rounds."""

    delta: float = 1e-5
    orders: tuple = DEFAULT_ORDERS
    rdp: np.ndarray = field(default=None)
    rounds: List[RoundCharge] = field(default_factory=list)

    def __post_init__(self):
        if self.rdp is None:
            self.rdp = np.zeros(len(self.orders), dtype=np.float64)
        self.rdp = np.asarray(self.rdp, dtype=np.float64)

    # --------------------------------------------------------------- spending
    def epsilon(self, delta: Optional[float] = None) -> float:
        """Epsilon spent so far (0 when nothing has been spent)."""
        if not np.any(self.rdp):
            return 0.0
        return rdp_to_dp(self.rdp, delta or self.delta, self.orders)[0]

    def preview(self, sampling_rate: float, noise_multiplier: float, steps: int) -> float:
        """Epsilon this hospital would have spent after one more round with these settings (nothing is recorded)."""
        added = rdp_vector(sampling_rate, noise_multiplier, steps, self.orders)
        return rdp_to_dp(self.rdp + added, self.delta, self.orders)[0]

    def step(self, round_id: str, sampling_rate: float, noise_multiplier: float, steps: int) -> float:
        """Record one round of DP-SGD; returns the cumulative epsilon."""
        self.rdp = self.rdp + rdp_vector(sampling_rate, noise_multiplier, steps, self.orders)
        epsilon = self.epsilon()
        self.rounds.append(RoundCharge(round_id, float(sampling_rate), float(noise_multiplier), int(steps), epsilon))
        return epsilon

    def report(self) -> Dict[str, object]:
        return {
            "epsilon": round(self.epsilon(), 6),
            "delta": self.delta,
            "rounds": len(self.rounds),
            "accountant": "RDP (sampled Gaussian mechanism), orders 2-256",
        }

    # --------------------------------------------------------------- storage
    def to_dict(self) -> dict:
        return {
            "version": STATE_VERSION,
            "delta": self.delta,
            "orders": list(self.orders),
            "rdp": self.rdp.tolist(),
            "rounds": [vars(r) for r in self.rounds],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "RDPAccountant":
        return cls(
            delta=float(payload.get("delta", 1e-5)),
            orders=tuple(int(a) for a in payload.get("orders", DEFAULT_ORDERS)),
            rdp=np.asarray(payload.get("rdp") or np.zeros(len(payload.get("orders", DEFAULT_ORDERS))), dtype=np.float64),
            rounds=[RoundCharge(**r) for r in payload.get("rounds", [])],
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, delta: float = 1e-5) -> "RDPAccountant":
        """The saved state, or a fresh accountant with ``delta`` when there is none yet."""
        path = Path(path)
        if not path.exists():
            return cls(delta=delta)
        accountant = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if accountant.delta != delta:
            # A different target delta keeps the spending but reports for the new delta.
            accountant.delta = delta
        return accountant
