import io
import logging

import pytest

from backend.app.core.logging_config import RedactingFormatter, redact, setup_logging

# Obviously fake values, built in pieces so they are never real secrets.
FAKE_KEY = "sk-" + "a" * 24
FAKE_HF = "hf_" + "b" * 24


@pytest.mark.parametrize(
    "text, secret",
    [
        ("connecting with password=hunter2 now", "hunter2"),
        ('{"api_key": "abc123xyz"}', "abc123xyz"),
        ("token: t0k3n-value", "t0k3n-value"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
        ("postgresql://app:s3cretpw@db.example.com:5432/x", "s3cretpw"),
        (f"key is {FAKE_KEY}", FAKE_KEY),
        (f"hf token {FAKE_HF}", FAKE_HF),
        ("contact jane.doe@example.com please", "jane.doe@example.com"),
    ],
)
def test_secret_is_masked(text, secret):
    assert secret not in redact(text)


def test_harmless_text_is_unchanged():
    text = "Scan 42 finished in 3.2 seconds with 5 findings"
    assert redact(text) == text


def test_database_url_keeps_user_and_host():
    masked = redact("postgresql://app:s3cretpw@db.example.com:5432/x")
    assert masked == "postgresql://app:***@db.example.com:5432/x"


def _logger_with_stream():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(RedactingFormatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("test_redaction_logger")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger, stream


def test_formatter_masks_message_arguments():
    logger, stream = _logger_with_stream()
    logger.info("login failed for %s with password=%s", "bob", "hunter2")
    assert "hunter2" not in stream.getvalue()
    assert "login failed for bob" in stream.getvalue()


def test_formatter_masks_secrets_in_tracebacks():
    logger, stream = _logger_with_stream()
    try:
        raise ValueError("bad token=supersecretvalue")
    except ValueError:
        logger.exception("request failed")
    assert "supersecretvalue" not in stream.getvalue()
    assert "Traceback" in stream.getvalue()


def test_setup_logging_is_idempotent_and_sets_level():
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        setup_logging("DEBUG")
        setup_logging("WARNING")
        ours = [h for h in root.handlers if getattr(h, "_agentshield", False)]
        assert len(ours) == 1
        assert root.level == logging.WARNING
        assert isinstance(ours[0].formatter, RedactingFormatter)
    finally:
        root.handlers = before
        root.setLevel(logging.WARNING)
