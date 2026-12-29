"""DEMO_LIMITED_ACCOUNTS: of the built-in demo accounts only the administrator and the hospital operators exist."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from backend_test_helpers import DEMO_PASSWORD, login

OTHER_BUILT_IN = ["coordinator@fl-healthcare.demo", "viewer@fl-healthcare.demo", "officer_north@fl-healthcare.demo"]
KEPT = ["admin@fl-healthcare.demo"] + [f"hospital_{letter}@fl-healthcare.demo" for letter in "abcd"]


def sign_in(client, email):
    return client.post("/api/auth/demo-login", json={"email": email, "password": DEMO_PASSWORD})


@pytest.fixture()
def limited(settings):
    with TestClient(create_app(settings.model_copy(update={"demo_limited_accounts": True}))) as test_client:
        yield test_client


def test_only_the_administrator_and_hospital_operators_remain(limited):
    headers = login(limited, "admin@fl-healthcare.demo")
    me = limited.get("/api/auth/me", headers=headers).json()
    assert (me["role"], me["display_name"]) == ("admin", "MEDIFED admin")
    for email in OTHER_BUILT_IN:
        response = sign_in(limited, email)
        assert response.status_code == 401, email
        assert response.json()["detail"] == "Incorrect email or password."
    listed = {u["email"] for u in limited.get("/api/users", headers=headers).json()}
    assert set(KEPT) <= listed
    assert not listed & set(OTHER_BUILT_IN)
    offered = [a["email"] for a in limited.get("/api/system/config").json()["demo_accounts"]]
    assert offered == KEPT
    for email in KEPT[1:]:
        assert sign_in(limited, email).status_code == 200, email


def test_a_session_issued_before_the_switch_ends(settings):
    with TestClient(create_app(settings)) as before:
        headers = login(before, "coordinator@fl-healthcare.demo")
    with TestClient(create_app(settings.model_copy(update={"demo_limited_accounts": True}))) as after:
        assert after.get("/api/auth/me", headers=headers).status_code == 401


def test_default_keeps_every_built_in_account(client):
    for email in OTHER_BUILT_IN:
        assert sign_in(client, email).status_code == 200, email


def test_built_in_hospital_operators_plan_their_own_hospital_when_limited(limited, client):
    operator = login(limited, "hospital_a@fl-healthcare.demo")
    assert limited.get("/api/auth/me", headers=operator).json()["plans_resources"] is True
    assert limited.get("/api/planning", headers=operator).status_code == 200
    # Without the setting, built-in operators still leave planning to their hospital managers.
    default_operator = login(client, "hospital_a@fl-healthcare.demo")
    assert client.get("/api/planning", headers=default_operator).status_code == 403
