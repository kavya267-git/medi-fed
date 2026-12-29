"""What a stranger, or one dishonest hospital, can do to the server: lock others out, or fill its memory and disk."""

import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.federated.validation import UpdateRejected, validate_update
from app.main import create_app
from backend_test_helpers import DEMO_PASSWORD
from ml.common.weights import weights_to_bytes

ADMIN = "admin@fl-healthcare.demo"


@pytest.fixture()
def proxied(settings):
    """The API as it runs behind the tunnel, which adds the visitor's address to X-Forwarded-For."""
    with TestClient(create_app(settings.model_copy(update={"trust_proxy_headers": True}))) as client:
        yield client


def _login(client, password, address, email=ADMIN):
    return client.post(
        "/api/auth/demo-login", json={"email": email, "password": password}, headers={"X-Forwarded-For": address}
    )


def test_a_stranger_cannot_lock_the_admin_out(proxied):
    for _ in range(12):
        _login(proxied, "wrong-password-1", "203.0.113.9")
    assert _login(proxied, DEMO_PASSWORD, "203.0.113.9").status_code == 429  # the guesser waits
    assert _login(proxied, DEMO_PASSWORD, "198.51.100.7").status_code == 200  # the admin does not


def test_guessing_from_many_addresses_is_still_limited(proxied):
    answers = [_login(proxied, "wrong-password-1", f"203.0.113.{n % 20}").status_code for n in range(70)]
    assert answers[0] == 401 and answers[-1] == 429
    assert _login(proxied, "wrong-password-1", "192.0.2.200").status_code == 429


def test_a_made_up_forwarded_address_does_not_reset_the_limit(proxied):
    """A client can send its own X-Forwarded-For; the proxy adds the real address after it."""
    answers = [_login(proxied, "wrong-password-1", f"10.0.0.{n}, 203.0.113.9").status_code for n in range(12)]
    assert answers[-1] == 429


def test_an_update_that_unpacks_to_far_more_than_the_limit_is_refused():
    base = {"w": np.zeros(4, dtype=np.float32)}
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        array = io.BytesIO()
        np.save(array, np.zeros(5_000_000, dtype=np.float32))
        archive.writestr("w.npy", array.getvalue())
    assert len(packed.getvalue()) < 100_000  # small on the network, 20 MB in memory
    with pytest.raises(UpdateRejected, match="unpack"):
        validate_update(packed.getvalue(), 10, base, "sig", "label", None, max_bytes=1_000_000)


def test_an_ordinary_update_still_unpacks():
    from ml.common.weights import weights_from_bytes

    weights = {"w": np.arange(6, dtype=np.float32)}
    payload = weights_to_bytes(weights)
    assert np.array_equal(weights_from_bytes(payload, max_bytes=len(payload))["w"], weights["w"])


def test_an_oversized_upload_is_refused_before_it_is_stored(settings):
    with TestClient(create_app(settings.model_copy(update={"max_update_bytes": 100_000}))) as client:
        big = client.post(
            "/api/federated/rounds/any/updates",
            data={"hospital_id": "hospital_a", "num_samples": "1"},
            files={"weights": ("w.npz", b"0" * 3_000_000)},
        )
        assert big.status_code == 413 and "too large" in big.json()["detail"]
        small = client.post(
            "/api/federated/rounds/any/updates",
            data={"hospital_id": "hospital_a", "num_samples": "1"},
            files={"weights": ("w.npz", b"0" * 50_000)},
        )
        assert small.status_code == 403  # read, then refused for having no token


def test_an_oversized_request_without_a_declared_length_is_refused(client):
    def chunks():
        for _ in range(12):
            yield b" " * 1_000_000

    answer = client.post("/api/auth/demo-login", content=chunks(), headers={"Content-Type": "application/json"})
    assert answer.status_code == 413
