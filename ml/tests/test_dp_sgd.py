"""Record-level DP-SGD and the RDP accountant: clipping, noise calibration, composition and the budget."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.privacy.accountant import DEFAULT_ORDERS, RDPAccountant, rdp_to_dp, rdp_vector, sampled_gaussian_rdp
from ml.privacy.dp_sgd import (
    DPSGDConfig,
    classic_gaussian_sigma,
    clip_per_sample,
    noise_std,
    poisson_batches,
    sampling_rate,
    steps_per_round,
)


# ---------------------------------------------------------------------------------------------------- clipping
def test_per_sample_clipping_bounds_every_record():
    rng = np.random.default_rng(0)
    grads = rng.normal(0, 5, size=(64, 300))
    grads[:5] *= 0.001  # a few small gradients stay as they are
    clipped, norms = clip_per_sample(grads, clip_norm=1.0)
    after = np.linalg.norm(clipped, axis=1)
    assert np.all(after <= 1.0 + 1e-9)
    assert np.allclose(clipped[:5], grads[:5])  # below the bound: unchanged
    big = norms > 1.0
    assert np.allclose(after[big], 1.0)  # above the bound: scaled to exactly C
    # Direction is kept.
    cos = np.sum(clipped[big] * grads[big], axis=1) / (after[big] * norms[big])
    assert np.allclose(cos, 1.0)
    # Sensitivity: the clipped sum changes by at most C when one record is removed.
    assert np.linalg.norm(clipped.sum(0) - clipped[1:].sum(0)) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------------------------------- noise
def test_noise_calibration_matches_the_formulas():
    assert noise_std(1.0, 1.1) == pytest.approx(1.1)
    assert noise_std(0.5, 2.0) == pytest.approx(1.0)
    eps, delta, c = 0.5, 1e-5, 1.0
    assert classic_gaussian_sigma(eps, delta, c) == pytest.approx(c * math.sqrt(2 * math.log(1.25 / delta)) / eps)
    assert classic_gaussian_sigma(1.0, 1e-5, 2.0) == pytest.approx(2 * classic_gaussian_sigma(1.0, 1e-5, 1.0))
    with pytest.raises(ValueError):
        classic_gaussian_sigma(0, 1e-5, 1.0)


def test_sampling_and_steps():
    assert sampling_rate(1000, 32) == pytest.approx(0.032)
    assert sampling_rate(10, 32) == 1.0
    assert steps_per_round(1000, 32, 2) == 2 * 32  # ceil(1000 / 32) = 32 per epoch
    batches = list(poisson_batches(10_000, 0.05, 20, np.random.default_rng(1)))
    assert len(batches) == 20
    assert abs(np.mean([len(b) for b in batches]) - 500) < 40  # expected batch size q * n


# ---------------------------------------------------------------------------------------------------- accountant
def test_rdp_of_the_sampled_gaussian_mechanism():
    sigma = 1.1
    # Without subsampling it is the Gaussian mechanism: alpha / (2 sigma^2).
    for a in (2, 8, 64):
        assert sampled_gaussian_rdp(1.0, sigma, a) == pytest.approx(a / (2 * sigma**2))
    # At order 2 the binomial sum is 1 + q^2 (e^{1/sigma^2} - 1), exactly.
    q = 0.01
    assert sampled_gaussian_rdp(q, sigma, 2) == pytest.approx(math.log1p(q**2 * (math.exp(1 / sigma**2) - 1)))
    # Subsampling only ever helps, and no noise means no guarantee.
    assert sampled_gaussian_rdp(q, sigma, 16) < sampled_gaussian_rdp(1.0, sigma, 16)
    assert sampled_gaussian_rdp(q, 0.0, 16) == math.inf
    assert sampled_gaussian_rdp(0.0, sigma, 16) == 0


def test_ten_rounds_compose_by_addition_and_convert_to_epsilon():
    q, sigma, steps, delta = 0.032, 1.1, 64, 1e-5
    accountant = RDPAccountant(delta=delta)
    for r in range(10):
        accountant.step(f"r{r}", q, sigma, steps)
    one_round = rdp_vector(q, sigma, steps)
    assert np.allclose(accountant.rdp, 10 * one_round)
    # The epsilon is the best order of the Balle et al. (2020) conversion, computed here independently.
    orders = np.array(DEFAULT_ORDERS, dtype=float)
    expected = np.min(10 * one_round + np.log((orders - 1) / orders) - (math.log(delta) + np.log(orders)) / (orders - 1))
    assert accountant.epsilon() == pytest.approx(expected)
    # Epsilon grows with every round, and each round's charge is recorded.
    eps = [r.epsilon_after for r in accountant.rounds]
    assert all(b > a for a, b in zip(eps, eps[1:]))
    assert accountant.report()["rounds"] == 10


def test_full_batch_gaussian_matches_its_closed_form():
    # q = 1, one step: RDP(alpha) = alpha / (2 sigma^2); the conversion is then a minimum over a smooth function.
    sigma, delta = 4.0, 1e-5
    eps, order = rdp_to_dp(rdp_vector(1.0, sigma, 1), delta)
    a = np.array(DEFAULT_ORDERS, dtype=float)
    brute = np.min(a / (2 * sigma**2) + np.log((a - 1) / a) - (math.log(delta) + np.log(a)) / (a - 1))
    assert eps == pytest.approx(brute) and 2 <= order <= 256
    assert eps < 2.0  # a strong single Gaussian release (sigma = 4) costs about 1.1


def test_preview_does_not_spend_and_state_survives_a_restart(tmp_path):
    accountant = RDPAccountant(delta=1e-5)
    accountant.step("r1", 0.05, 1.1, 40)
    before = accountant.epsilon()
    preview = accountant.preview(0.05, 1.1, 40)
    assert preview > before and accountant.epsilon() == before
    path = tmp_path / "privacy" / "ehr.json"
    accountant.save(path)
    loaded = RDPAccountant.load(path)
    assert loaded.epsilon() == pytest.approx(before) and len(loaded.rounds) == 1
    assert RDPAccountant.load(tmp_path / "none.json").epsilon() == 0.0


def test_dp_sgd_config_validates_and_reads_round_settings():
    c = DPSGDConfig.from_dict({"enabled": True, "clip_norm": 0.5, "noise_multiplier": 1.3, "delta": 1e-6})
    assert (c.clip_norm, c.noise_multiplier, c.target_delta, c.max_epsilon) == (0.5, 1.3, 1e-6, 10.0)
    with pytest.raises(ValueError, match="noise_multiplier"):
        DPSGDConfig(noise_multiplier=0).validate()
    assert DPSGDConfig() == DPSGDConfig(1.0, 1.1, 1e-5, 10.0)


# ---------------------------------------------------------------------------------------------------- training
@pytest.fixture(scope="module")
def hospital(tmp_path_factory):
    from ml.simulation.hospitals import SIMULATED_HOSPITALS, generate_hospital_data

    root = tmp_path_factory.mktemp("dpsgd")
    generate_hospital_data(root, SIMULATED_HOSPITALS[0], seed=2, modalities=["diabetes"])
    return root / SIMULATED_HOSPITALS[0].hospital_id


def test_mlp_per_record_gradients_are_exact_and_clipped(hospital):
    from ml.privacy.dp_sgd import mlp_clipped_sum
    from ml.registry import get_adapter
    from ml.training.local_trainer import load_training_splits

    adapter = get_adapter("diabetes", "numpy-reference")
    train, _, _ = load_training_splits(hospital, "diabetes")
    params = {k: np.asarray(v, dtype=np.float64) for k, v in adapter.init_weights(3).items()}
    xb = adapter._prepare(train.X[:12]).astype(np.float64)
    yb = np.asarray(train.y[:12])
    clipped, norms, _ = mlp_clipped_sum(adapter, params, xb, yb, clip_norm=0.5)

    # Brute force: each record's gradient by central finite differences of its own loss.
    def loss(p, i):
        _, probs = adapter._forward(p, xb[i : i + 1])
        return -math.log(max(probs[0, yb[i]], 1e-12))

    expected_sum = {k: np.zeros_like(v) for k, v in params.items()}
    for i in range(len(yb)):
        g = {}
        for k, v in params.items():
            g[k] = np.zeros_like(v)
            for idx in np.ndindex(v.shape):
                up = {kk: vv.copy() for kk, vv in params.items()}
                down = {kk: vv.copy() for kk, vv in params.items()}
                up[k][idx] += 1e-5
                down[k][idx] -= 1e-5
                g[k][idx] = (loss(up, i) - loss(down, i)) / 2e-5
        norm = math.sqrt(sum(float(np.sum(x**2)) for x in g.values()))
        assert norms[i] == pytest.approx(norm, rel=1e-4)
        for k in g:
            expected_sum[k] += g[k] * min(1.0, 0.5 / norm)
    for k in params:
        assert np.allclose(clipped[k], expected_sum[k], atol=1e-5)


@pytest.mark.parametrize("backend", ["numpy-reference", "pytorch"])
def test_dp_sgd_training_learns_and_reports_clipping(hospital, backend):
    import importlib.util

    from ml.common.types import TrainConfig
    from ml.registry import get_adapter
    from ml.training.local_trainer import train_on_local_data

    # Check for PyTorch itself, not resolve_backend(): the backend tests set ML_BACKEND=numpy-reference for the
    # whole session, which skipped this test in a full run even with PyTorch installed.
    if backend == "pytorch" and importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is not installed")
    adapter = get_adapter("diabetes", backend)
    out = train_on_local_data(hospital, "diabetes", adapter.init_weights(0), TrainConfig(6, 32, 0.003, 0), backend,
                              dp_sgd=DPSGDConfig(clip_norm=1.0, noise_multiplier=1.1))
    losses = [h["loss"] for h in out.history]
    assert losses[-1] < losses[0]  # learns despite the noise
    assert 0.0 <= out.dp_clipped_share <= 1.0
    assert set(out.weights) == set(adapter.init_weights(0))


def test_the_node_refuses_a_round_past_its_budget_and_keeps_its_spending(hospital):
    from ml.privacy.dp_sgd import PrivacyBudgetExhausted
    from ml.training.hospital_node import HospitalNode

    node = HospitalNode("hospital_a", hospital, transport=None, backend="numpy-reference")
    info = {"modality": "diabetes", "training": {"batch_size": 32, "local_epochs": 1},
            "differential_privacy": {"enabled": True, "clip_norm": 1.0, "noise_multiplier": 1.1, "delta": 1e-5,
                                     "mechanism": "dp-sgd", "max_epsilon": 10.0}}
    plan = node.check_privacy_budget("r1", info)
    assert plan["epsilon_before"] == 0 and 0 < plan["epsilon_after"] < 10
    accountant = node.accountant("diabetes")
    from ml.privacy.dp_sgd import sampling_rate, steps_per_round

    accountant.step("r1", sampling_rate(plan["n"], 32), 1.1, steps_per_round(plan["n"], 32, 1))
    accountant.save(node.privacy_dir / "diabetes.json")
    assert node.privacy_budget("diabetes")["rounds"] == 1  # kept in the hospital's own folder
    # A cap below what one more round costs: refused, with the numbers in the reason.
    tight = {**info, "differential_privacy": {**info["differential_privacy"], "max_epsilon": plan["epsilon_after"]}}
    with pytest.raises(PrivacyBudgetExhausted, match="privacy budget exhausted for DIABETES"):
        node.check_privacy_budget("r2", tight)
    # The hospital's own, stricter cap wins over the round's.
    node.max_epsilon = 0.1
    with pytest.raises(PrivacyBudgetExhausted):
        node.check_privacy_budget("r3", info)
    # Rounds without DP, or with the update-level mechanism, are not charged to the DP-SGD accountant.
    assert node.check_privacy_budget("r4", {**info, "differential_privacy": {"enabled": False}}) is None
