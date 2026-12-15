"""Use the published image IDs when collecting tests outside the original host."""

import pytest
from experiments.autosaddler_reproduction import fullsource_host


def pytest_configure(config):
    if not fullsource_host.LOCK.exists():
        fullsource_host.LOCK = fullsource_host.LOCK.with_name("host-lock.example.json")


@pytest.fixture
def candidate_source(tmp_path):
    source = tmp_path / "opencode-src"
    source.mkdir()
    (source / "package.json").write_text("{}")


@pytest.fixture
def smoke_seed(tmp_path, monkeypatch):
    """Exercise the real seed builder in an isolated tree with a tiny OpenCode project."""
    from experiments.autosaddler_reproduction import engine

    root = tmp_path / "swe"
    root.mkdir()
    monkeypatch.setattr(engine, "ROOT", root)
    seed = tmp_path / "tbv7/experiments/autosaddler_reproduction/harness_seed"
    (seed / "opencode-src").mkdir(parents=True)
    (seed / "opencode-src/package.json").write_text("{}")
    for name in ("instructions.md", "opencode.json"):
        (seed / name).write_bytes((engine.PACKAGE / "harness_seed" / name).read_bytes())
