"""Fixtures shared by the dashboard page tests."""

import pytest


@pytest.fixture(scope="module")
def real_info():
    """The real output of the backend's /classify/model, so the page is tested against the true shape."""
    from backend.app.services.classifier import get_classifier

    return get_classifier().model_info()
