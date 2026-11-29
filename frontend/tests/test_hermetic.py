"""The dashboard tests never reach a real API: an un-stubbed call fails at once, and a test that brings its own transport still works."""

import time

import httpx

import api_client


def test_a_call_a_test_did_not_stub_fails_instantly_instead_of_reaching_a_real_api():
    api_client.in_demo_session()  # the first call imports Streamlit (about 1.5 s, once); that is not what is being timed
    started = time.perf_counter()
    result = api_client.check_api("http://127.0.0.1:8000")
    listing = api_client.list_demo_targets("http://127.0.0.1:8000")
    assert time.perf_counter() - started < 0.5  # a real attempt takes seconds on Windows
    assert result.ok is False and "Could not reach the API" in result.error
    assert listing.ok is False and "Could not reach the API" in listing.error


def test_a_test_that_supplies_its_own_transport_still_gets_a_real_client():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "ok"}))
    assert api_client.check_api("http://testserver", transport=transport).ok is True
