"""Architecture checks for the independent reproduction boundary."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_IMPORTS = {"cc", "ycm", "stochvolmodels"}
FORBIDDEN_PATH_FRAGMENTS = (
    "curve-construction",
    "yield-curve-model",
    "stochvolmodels",
    "upstream/",
    "research/",
    "paper_submission",
    "results_v2",
    "outputs/phase",
    "fhjm_transform",
    "fhjm_experiment",
)


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_source_has_no_reference_repository_imports() -> None:
    violations = {
        str(path.relative_to(ROOT)): sorted(_imports(path) & FORBIDDEN_IMPORTS)
        for path in (ROOT / "src").rglob("*.py")
        if _imports(path) & FORBIDDEN_IMPORTS
    }
    assert not violations


def test_source_configuration_and_dependencies_have_no_legacy_paths() -> None:
    paths = [ROOT / "pyproject.toml", ROOT / "requirements.lock"]
    paths.extend((ROOT / "src").rglob("*.py"))
    paths.extend((ROOT / "config").rglob("*.json"))
    violations = {
        str(path.relative_to(ROOT)): [
            fragment
            for fragment in FORBIDDEN_PATH_FRAGMENTS
            if fragment in path.read_text(encoding="utf-8").lower()
        ]
        for path in paths
        if any(
            fragment in path.read_text(encoding="utf-8").lower()
            for fragment in FORBIDDEN_PATH_FRAGMENTS
        )
    }
    assert not violations
