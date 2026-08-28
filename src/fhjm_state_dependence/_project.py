"""Project-root discovery for checkout-oriented research commands."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Locate the checkout containing ``pyproject.toml`` and tracked configs."""
    configured = os.environ.get("FHJM_PROJECT_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
        if not (root / "pyproject.toml").is_file():
            raise FileNotFoundError(f"FHJM_PROJECT_ROOT is not a checkout: {root}")
        return root

    starts = (Path.cwd().resolve(), Path(__file__).resolve())
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / "pyproject.toml").is_file() and (
                candidate / "config" / "boundary_study.json"
            ).is_file():
                return candidate
    raise FileNotFoundError(
        "Could not locate the FHJM checkout; run from the repository or set "
        "FHJM_PROJECT_ROOT."
    )
