"""Write Streamlit's secrets file (the [auth] section st.login reads) from environment variables.

    python frontend/dashboard/auth_secrets.py              # writes ~/.streamlit/secrets.toml, refuses to replace a different file
    python frontend/dashboard/auth_secrets.py --overwrite  # what the dashboard container does at every start

Streamlit reads its sign-in settings only from a secrets file, but hosting services hand secrets over as environment variables.
This bridges the two. The values never touch Git: they come from the environment, and the file is created readable by its owner only.
If the AUTH_* variables are not set it writes nothing and succeeds, so a dashboard without sign-in still starts (and then stays locked).
"""

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

GOOGLE_METADATA_URL = "https://accounts.google.com/.well-known/openid-configuration"
REQUIRED = ("AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET", "AUTH_COOKIE_SECRET", "AUTH_REDIRECT_URI")
MIN_COOKIE_SECRET = 16
DEFAULT_PATH = Path.home() / ".streamlit" / "secrets.toml"


class AuthConfigError(ValueError):
    pass


def _toml(value: str) -> str:
    # a JSON string is also a valid TOML basic string, and it escapes quotes, backslashes and control characters
    return json.dumps(value)


def build_secrets_toml(env: Mapping[str, str]) -> str | None:
    """The secrets file text, or None when sign-in is not configured. Raises AuthConfigError for a setting that is present but unsafe."""
    values = {name: env.get(name, "").strip() for name in REQUIRED}
    # The Google client is what the owner adds by hand. Without any part of it, sign-in is simply not set up yet, even if the host
    # already supplies the cookie secret and the redirect address (render.yaml does): write nothing, and the dashboard stays demo-only.
    if not (values["AUTH_GOOGLE_CLIENT_ID"] or values["AUTH_GOOGLE_CLIENT_SECRET"]):
        return None
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise AuthConfigError("these sign-in settings are missing: " + ", ".join(missing))
    redirect = values["AUTH_REDIRECT_URI"]
    local = redirect.startswith(("http://localhost", "http://127.0.0.1"))
    if not (redirect.startswith("https://") or local):
        raise AuthConfigError("AUTH_REDIRECT_URI must start with https:// (http:// is allowed only for localhost)")
    if not redirect.rstrip("/").endswith("/oauth2callback"):
        raise AuthConfigError("AUTH_REDIRECT_URI must end with /oauth2callback")
    if len(values["AUTH_COOKIE_SECRET"]) < MIN_COOKIE_SECRET:
        raise AuthConfigError(f"AUTH_COOKIE_SECRET must be at least {MIN_COOKIE_SECRET} characters (use a long random value)")
    return (
        "[auth]\n"
        f"redirect_uri = {_toml(redirect)}\n"
        f"cookie_secret = {_toml(values['AUTH_COOKIE_SECRET'])}\n"
        f"client_id = {_toml(values['AUTH_GOOGLE_CLIENT_ID'])}\n"
        f"client_secret = {_toml(values['AUTH_GOOGLE_CLIENT_SECRET'])}\n"
        f"server_metadata_url = {_toml(GOOGLE_METADATA_URL)}\n"
        'client_kwargs = { "prompt" = "select_account" }\n'
    )


def write_secrets(text: str, path: Path, overwrite: bool) -> bool:
    """Write `text` to `path`, readable by its owner only. Returns False if an identical file is already there."""
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return False
        if not overwrite:
            raise AuthConfigError(f"{path} already exists with different contents; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return True


def main(argv: list[str] | None = None, env: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        text = build_secrets_toml(os.environ if env is None else env)
        if text is None:
            print("sign-in is not configured (no Google client settings); nothing written")
            return 0
        changed = write_secrets(text, args.path, args.overwrite)
    except AuthConfigError as error:
        print(f"sign-in settings problem: {error}")  # names the setting, never prints a value
        return 1
    print(f"{'wrote' if changed else 'already up to date:'} {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
