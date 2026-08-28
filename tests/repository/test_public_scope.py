"""Guard the source-only boundary of the public repository."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_manuscript_and_result_trees_are_absent() -> None:
    forbidden = (
        ROOT / "paper",
        ROOT / "results",
        ROOT / "results_main_text_audit",
        ROOT / "PROVENANCE.md",
    )
    assert not [path for path in forbidden if path.exists()]


def test_cli_has_no_manuscript_build_dependency() -> None:
    path = ROOT / "src" / "fhjm_state_dependence" / "cli.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not {name for name in imported if "paper" in name or "integrity" in name}
