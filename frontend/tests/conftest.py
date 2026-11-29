"""Fixtures shared by the dashboard page tests."""

import httpx
import pytest

import api_client


class _RefusingClient:
    """Stands in for httpx.Client when a test did not supply a transport: every request fails at once, with no socket and no setup cost."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def request(self, method, url, **kwargs):
        raise httpx.ConnectError("blocked: this test made a real network call without stubbing it")

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)


@pytest.fixture(autouse=True)
def never_reach_a_real_api(monkeypatch):
    """A dashboard test must not depend on what runs on the developer's laptop (their own API lives on 127.0.0.1:8000).

    Before this, a page that made one extra un-stubbed call took seconds to fail (Windows is slow to refuse a local connection, and
    creating an HTTP client costs about a second), which made tests slow and dependent on the machine. Now such a call fails instantly.
    Tests that need the API stub the client functions or pass their own `transport`, which still uses the real client.
    """
    real_client = httpx.Client

    def client(*args, **kwargs):
        return real_client(*args, **kwargs) if kwargs.get("transport") is not None else _RefusingClient()

    monkeypatch.setattr(api_client.httpx, "Client", client)


@pytest.fixture(scope="module")
def real_info():
    """The real output of the backend's /classify/model, so the page is tested against the true shape."""
    from backend.app.services.classifier import get_classifier

    return get_classifier().model_info()
