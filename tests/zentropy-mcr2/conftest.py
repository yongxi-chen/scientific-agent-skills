"""Shared fixtures for zentropy-mcr2 tests (offline, CPU)."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import pytest

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "zentropy-mcr2"
SCRIPTS_DIR = SKILL_DIR / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


@pytest.fixture(autouse=True)
def _block_network_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure loaders/tests never make network requests via urllib unless mocked explicitly."""

    def _forbidden(*args, **kwargs):
        raise AssertionError(f"unexpected network access attempted: args={args!r}")

    monkeypatch.setattr(urllib.request, "urlretrieve", _forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", _forbidden)
