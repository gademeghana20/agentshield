import re
import sys
from pathlib import Path

import pytest

from scripts import update_constraints as uc

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "requirements"


def make_dist(site: Path, name: str, version: str, requires: list[str]) -> None:
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}", *[f"Requires-Dist: {r}" for r in requires]]
    (info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


# ---- reading the lists ---------------------------------------------------------------------------------------------------------

def test_canonical_names():
    assert uc.canonical("Scikit_Learn") == "scikit-learn" and uc.canonical("pydantic.settings") == "pydantic-settings"


def test_read_roots_handles_comments_extras_includes_and_urls(tmp_path):
    (tmp_path / "base.in").write_text("# a comment\nfastapi\nuvicorn[standard]   # inline comment\n\nen_core_web_md @ https://example.invalid/m.whl#sha256=abc\n", encoding="utf-8")
    (tmp_path / "top.in").write_text("-r base.in\npytest\nuvicorn[extra2]\n", encoding="utf-8")
    roots = uc.read_roots(tmp_path / "top.in")
    assert roots == {"fastapi": set(), "uvicorn": {"standard", "extra2"}, "en-core-web-md": set(), "pytest": set()}


def test_the_real_lists_have_the_expected_layers():
    app, dev, experiments = (uc.read_roots(REQUIREMENTS / f"{n}.in") for n in ("app", "dev", "experiments"))
    assert {"fastapi", "streamlit", "scikit-learn", "presidio-analyzer", "spacy", "en-core-web-md"} <= set(app) and app["uvicorn"] == {"standard"}
    assert set(app) < set(dev) and {"pytest", "xgboost", "mlflow", "ruff", "scipy"} <= set(dev) - set(app)
    assert set(dev) < set(experiments) and "sentence-transformers" in set(experiments) - set(dev)


def test_the_running_application_does_not_depend_on_tools_it_never_imports():
    app = set(uc.read_roots(REQUIREMENTS / "app.in"))
    assert not app & {"xgboost", "mlflow", "pytest", "ruff", "sentence-transformers", "torch", "ragas", "langchain", "openai"}


def test_no_list_names_a_package_nothing_uses():
    for name in ("app", "dev", "experiments"):
        roots = set(uc.read_roots(REQUIREMENTS / f"{name}.in"))
        assert not roots & {"ragas", "langchain", "openai", "transformers"}, name
    # psycopg was on that list in task 39 (nothing used PostgreSQL then). It is needed now: the hosted copy stores its data in Neon.
    # SQLAlchemy loads it by name from the database address, so no file imports it directly.
    assert "psycopg" in uc.read_roots(REQUIREMENTS / "app.in")


# ---- following requirements ------------------------------------------------------------------------------------------------------

def test_closure_follows_real_dependencies():
    found = uc.closure({"httpx": set()})
    assert {"httpx", "httpcore", "h11", "certifi", "idna", "anyio"} <= set(found) and "pytest" not in found
    assert all(re.fullmatch(r"\d+(\.\d+)*\S*", v) for v in found.values())


def test_closure_applies_platform_and_extra_markers_and_drops_local_tags(site):
    make_dist(site, "rootpkg", "1.0", ["always", 'only-windows; sys_platform == "win32"', 'only-elsewhere; sys_platform != "win32"', 'gated; extra == "fancy"', "tagged"])
    make_dist(site, "always", "2.1", [])
    make_dist(site, "only-windows", "3.0", [])
    make_dist(site, "only-elsewhere", "4.0", [])
    make_dist(site, "gated", "5.0", [])
    make_dist(site, "tagged", "2.15.0+cpu", [])
    plain = uc.closure({"rootpkg": set()})
    assert set(plain) == {"rootpkg", "always", "tagged"} | ({"only-windows"} if sys.platform == "win32" else {"only-elsewhere"})
    assert plain["tagged"] == "2.15.0"                       # +cpu is dropped
    assert "gated" in uc.closure({"rootpkg": {"fancy"}})    # an extra pulls in what it gates
    assert "gated" not in plain


def test_closure_copes_with_dependency_cycles(site):
    make_dist(site, "ping", "1.0", ["pong"])
    make_dist(site, "pong", "1.0", ["ping"])
    assert set(uc.closure({"ping": set()})) == {"ping", "pong"}


def test_a_package_that_is_not_installed_stops_with_a_clear_message():
    with pytest.raises(SystemExit, match="'definitely-not-installed' is needed but not installed"):
        uc.closure({"definitely-not-installed": set()})


def test_linux_extras_are_read_and_checked(tmp_path):
    path = tmp_path / "extras.txt"
    path.write_text("# comment\nuvloop==0.23.0\nNVIDIA_nccl_cu13==2.32.6\n\n", encoding="utf-8")
    assert uc.read_extras(path) == {"uvloop": "0.23.0", "nvidia-nccl-cu13": "2.32.6"}


def test_the_committed_linux_extras_are_in_the_constraints_and_do_not_clash():
    extras = uc.read_extras(REQUIREMENTS / "linux_extras.txt")
    pins = committed_pins()
    assert extras and all(pins.get(name) == version for name, version in extras.items())


def test_render_is_sorted_and_starts_with_the_header():
    text = uc.render({"zeta": "1.0", "alpha": "2.0"})
    assert text.startswith("# Tested versions of every package") and text.endswith("alpha==2.0\nzeta==1.0\n")


# ---- the committed file ------------------------------------------------------------------------------------------------------------

def committed_pins() -> dict[str, str]:
    pins = {}
    for line in (REQUIREMENTS / "constraints.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            pins[name] = version
    return pins


def test_the_constraints_file_is_well_formed():
    lines = [line for line in (REQUIREMENTS / "constraints.txt").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    assert lines and all(re.fullmatch(r"[a-z0-9][a-z0-9-]*==\d[\w.]*", line) for line in lines)  # no URLs, no markers, no local tags
    names = [line.split("==")[0] for line in lines]
    assert names == sorted(names) and len(set(names)) == len(names)


def test_every_top_level_package_is_pinned():
    pins = committed_pins()
    missing = [name for name in uc.read_roots(REQUIREMENTS / "experiments.in") if name not in pins]
    assert missing == [], f"regenerate requirements/constraints.txt (python scripts/update_constraints.py): {missing}"


def test_nothing_unused_is_pinned():
    assert not set(committed_pins()) & {"ragas", "langchain", "langchain-core", "openai", "langgraph"}
    assert {"psycopg", "psycopg-binary"} <= set(committed_pins())  # the PostgreSQL driver for Neon (see the test above)


def test_the_root_requirements_file_installs_the_application_set_with_the_pins():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "-r requirements/app.in" in text and "-c requirements/constraints.txt" in text
    assert not (ROOT / "requirements.in").exists()


def test_the_spacy_model_is_pinned_by_checksum_where_pip_allows_it():
    app = (REQUIREMENTS / "app.in").read_text(encoding="utf-8")
    assert re.search(r"en_core_web_md @ https://github\.com/explosion/spacy-models/\S+\.whl#sha256=[0-9a-f]{64}", app)
    assert "@" not in (REQUIREMENTS / "constraints.txt").read_text(encoding="utf-8").replace("# ", "")
