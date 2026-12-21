"""Repo contract checks for this skill itself (runs standalone under `pytest tests/zentropy-mcr2`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import skill_contract

SKILL_ROOT = (Path(__file__).resolve().parents[2] / "skills" / "zentropy-mcr2").resolve()

# Shared CLI `--help` contract (runs each argparse script in its own subprocess with PYTHONDONTWRITEBYTECODE=1):
CliHelpContractTests = skill_contract.cli.help_test_case(SKILL_ROOT)


@pytest.mark.parametrize("rule", sorted(skill_contract.structure.CHECKS.keys()))
def test_zentropy_mcr2_satisfies_structure_rule(rule: str):
    check = skill_contract.structure.CHECKS[rule]
    known = set(skill_contract.structure.all_skill_names(SKILL_ROOT.parent))
    problems = check(SKILL_ROOT, known) if rule == "local_links_resolve" else check(SKILL_ROOT)
    assert problems == []
