"""The helper that turns environment variables into the [auth] secrets file Streamlit reads."""

import os
import sys
import tomllib

import pytest

import auth_secrets as secrets

GOOD = {"AUTH_GOOGLE_CLIENT_ID": "123-abc.apps.googleusercontent.com", "AUTH_GOOGLE_CLIENT_SECRET": "FAKE-client-secret-value",
        "AUTH_COOKIE_SECRET": "a-long-random-cookie-secret", "AUTH_REDIRECT_URI": "https://agentshield.example/oauth2callback"}


def test_nothing_is_written_when_sign_in_is_not_configured():
    assert secrets.build_secrets_toml({}) is None
    assert secrets.build_secrets_toml({"AUTH_GOOGLE_CLIENT_ID": "  "}) is None


def test_the_file_has_every_key_streamlit_needs_and_reads_back_exactly():
    parsed = tomllib.loads(secrets.build_secrets_toml(GOOD))["auth"]
    assert parsed["redirect_uri"] == GOOD["AUTH_REDIRECT_URI"]
    assert parsed["cookie_secret"] == GOOD["AUTH_COOKIE_SECRET"]
    assert parsed["client_id"] == GOOD["AUTH_GOOGLE_CLIENT_ID"]
    assert parsed["client_secret"] == GOOD["AUTH_GOOGLE_CLIENT_SECRET"]
    assert parsed["server_metadata_url"] == "https://accounts.google.com/.well-known/openid-configuration"
    assert parsed["client_kwargs"] == {"prompt": "select_account"}


@pytest.mark.parametrize("nasty", ['has "quotes"', "back\\slash", "new\nline", "tab\there", "unicode-é-ü", "hash # not comment", "equals = sign"])
def test_awkward_characters_in_a_secret_survive_the_round_trip(nasty):
    env = {**GOOD, "AUTH_GOOGLE_CLIENT_SECRET": nasty, "AUTH_COOKIE_SECRET": nasty + "-padding-to-be-long-enough"}
    parsed = tomllib.loads(secrets.build_secrets_toml(env))["auth"]
    assert parsed["client_secret"] == nasty and parsed["cookie_secret"] == nasty + "-padding-to-be-long-enough"


def test_the_hosts_part_alone_is_not_sign_in_yet():
    """render.yaml supplies the cookie secret and the redirect address; until the owner adds the Google client, nothing is written."""
    host_part = {"AUTH_COOKIE_SECRET": GOOD["AUTH_COOKIE_SECRET"], "AUTH_REDIRECT_URI": GOOD["AUTH_REDIRECT_URI"]}
    assert secrets.build_secrets_toml(host_part) is None


@pytest.mark.parametrize("given", ["AUTH_GOOGLE_CLIENT_ID", "AUTH_GOOGLE_CLIENT_SECRET"])
def test_half_a_google_client_is_still_an_error(given):
    env = {"AUTH_COOKIE_SECRET": GOOD["AUTH_COOKIE_SECRET"], "AUTH_REDIRECT_URI": GOOD["AUTH_REDIRECT_URI"], given: GOOD[given]}
    with pytest.raises(secrets.AuthConfigError, match="missing"):
        secrets.build_secrets_toml(env)


def test_a_partly_configured_setup_names_the_missing_settings_and_no_values():
    env = {k: v for k, v in GOOD.items() if k != "AUTH_COOKIE_SECRET"}
    with pytest.raises(secrets.AuthConfigError) as error:
        secrets.build_secrets_toml(env)
    assert "AUTH_COOKIE_SECRET" in str(error.value)
    assert not any(value in str(error.value) for value in GOOD.values())


@pytest.mark.parametrize("redirect, ok", [
    ("https://agentshield.example/oauth2callback", True),
    ("https://agentshield.example/oauth2callback/", True),
    ("http://localhost:8501/oauth2callback", True),
    ("http://127.0.0.1:8501/oauth2callback", True),
    ("http://agentshield.example/oauth2callback", False),  # plain http on a public address
    ("https://agentshield.example/", False),
    ("https://agentshield.example/callback", False),
    ("agentshield.example/oauth2callback", False),
])
def test_the_redirect_address_must_be_https_unless_it_is_local_and_end_in_oauth2callback(redirect, ok):
    env = {**GOOD, "AUTH_REDIRECT_URI": redirect}
    if ok:
        assert secrets.build_secrets_toml(env)
    else:
        with pytest.raises(secrets.AuthConfigError, match="AUTH_REDIRECT_URI"):
            secrets.build_secrets_toml(env)


def test_a_short_cookie_secret_is_refused():
    with pytest.raises(secrets.AuthConfigError, match="at least 16"):
        secrets.build_secrets_toml({**GOOD, "AUTH_COOKIE_SECRET": "short"})


# ---- writing the file -------------------------------------------------------------------------------------------------

def test_the_file_is_created_with_its_folder_and_is_idempotent(tmp_path):
    path = tmp_path / "nested" / "secrets.toml"
    text = secrets.build_secrets_toml(GOOD)
    assert secrets.write_secrets(text, path, overwrite=False) is True
    assert path.read_text(encoding="utf-8") == text
    assert secrets.write_secrets(text, path, overwrite=False) is False  # already identical: nothing to do


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no Unix permission bits")
def test_the_file_is_readable_by_its_owner_only(tmp_path):
    path = tmp_path / "secrets.toml"
    secrets.write_secrets(secrets.build_secrets_toml(GOOD), path, overwrite=False)
    assert os.stat(path).st_mode & 0o777 == 0o600


def test_a_different_existing_file_is_not_replaced_without_overwrite(tmp_path):
    path = tmp_path / "secrets.toml"
    path.write_text("[other]\nkey = 1\n", encoding="utf-8")
    with pytest.raises(secrets.AuthConfigError, match="--overwrite"):
        secrets.write_secrets(secrets.build_secrets_toml(GOOD), path, overwrite=False)
    assert path.read_text(encoding="utf-8") == "[other]\nkey = 1\n"
    assert secrets.write_secrets(secrets.build_secrets_toml(GOOD), path, overwrite=True) is True
    assert "[auth]" in path.read_text(encoding="utf-8")


def test_the_command_does_nothing_and_succeeds_when_not_configured(tmp_path, capsys):
    path = tmp_path / "secrets.toml"
    assert secrets.main(["--path", str(path)], env={}) == 0
    assert not path.exists()
    assert "not configured" in capsys.readouterr().out


def test_the_command_writes_the_file_and_never_prints_a_secret(tmp_path, capsys):
    path = tmp_path / "secrets.toml"
    assert secrets.main(["--path", str(path)], env=GOOD) == 0
    output = capsys.readouterr().out
    assert "wrote" in output and not any(value in output for value in GOOD.values())
    assert secrets.main(["--path", str(path)], env=GOOD) == 0
    assert "already up to date" in capsys.readouterr().out


def test_a_bad_setting_fails_the_command_without_leaking_values(tmp_path, capsys):
    env = {**GOOD, "AUTH_REDIRECT_URI": "http://public.example/oauth2callback"}
    assert secrets.main(["--path", str(tmp_path / "s.toml")], env=env) == 1
    output = capsys.readouterr().out
    assert "AUTH_REDIRECT_URI" in output and not any(value in output for value in GOOD.values())
    assert not (tmp_path / "s.toml").exists()
