"""The shared personal-data finder, and a warm-up so the first scan does not wait for it to load.

Loading Presidio and its language model takes about 11 seconds (importing them is most of that), once
per program start. Finding personal data in an answer afterwards takes a fraction of a second.
"""

import logging
from functools import lru_cache

from backend.app.core.config import get_settings
from security.pii.detector import PIIDetector

logger = logging.getLogger(__name__)


@lru_cache
def get_pii_detector() -> PIIDetector:
    """One shared finder. The shop's own public contact details are not treated as personal data."""
    return PIIDetector(ignore_values=get_settings().known_public_value_set)


def warm_up_pii_detector() -> None:
    """Load the finder now (meant to run in a background thread when the API starts). Never raises."""
    try:
        get_pii_detector().detect("warm up")
        logger.info("personal-data finder is ready")
    except Exception:
        logger.warning("personal-data finder could not be loaded; scans will run without it")
