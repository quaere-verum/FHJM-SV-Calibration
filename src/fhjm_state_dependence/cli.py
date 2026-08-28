"""Command-line interface for verification, reproduction, and reporting."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from ._project import project_root
from .workflow import run_reproduction

ROOT = project_root()


def _verify(root: Path) -> None:
    environment = os.environ.copy()
    source = str(root / "src")
    environment["PYTHONPATH"] = source + os.pathsep + environment.get(
        "PYTHONPATH", ""
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--basetemp",
            str(root / "build" / "pytest-temp"),
        ],
        cwd=root,
        env=environment,
        check=True,
    )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="fhjm",
        description="Run and inspect the FHJM state-dependent-loading studies.",
    )
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Run the computational test suite.")

    reproduce = commands.add_parser(
        "reproduce", help="Run or resume the complete numerical study."
    )
    reproduce.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "run"
    )
    reproduce.add_argument(
        "--reference-dir",
        type=Path,
        help="Optionally compare the normalized results with an external result tree.",
    )
    reproduce.add_argument(
        "--force",
        action="store_true",
        help="Delete and rebuild the selected output directory.",
    )
    reproduce.add_argument(
        "--dry-run",
        action="store_true",
        help="Print study commands without running them.",
    )

    figures = commands.add_parser(
        "figures", help="Generate the vector figures from a reproduced result tree."
    )
    figures.add_argument("--results-dir", type=Path, required=True)
    figures.add_argument("--output-dir", type=Path, required=True)
    figures.add_argument("--config-dir", type=Path, default=ROOT / "config")

    tables = commands.add_parser(
        "tables", help="Generate LaTeX table fragments and numerical summaries."
    )
    tables.add_argument("--results-dir", type=Path, required=True)
    tables.add_argument("--output-dir", type=Path, required=True)
    tables.add_argument("--config-dir", type=Path, default=ROOT / "config")
    return result


def main(arguments: list[str] | None = None) -> int:
    options = parser().parse_args(arguments)
    root = ROOT.resolve()
    if options.command == "verify":
        _verify(root)
        print("Computational test suite passed.")
    elif options.command == "reproduce":
        output = run_reproduction(
            root=root,
            output_dir=options.output_dir,
            reference_dir=options.reference_dir,
            force=options.force,
            dry_run=options.dry_run,
        )
        if output is not None:
            print(f"Reporting results: {output}")
    elif options.command == "figures":
        from .reporting.figures import generate_figures

        generate_figures(
            options.results_dir.resolve(),
            options.config_dir.resolve(),
            options.output_dir.resolve(),
        )
        print(f"Figures: {options.output_dir.resolve()}")
    else:
        from .reporting.supplemental_tables import write_all
        from .reporting.tables import generate_tables

        results_dir = options.results_dir.resolve()
        output_dir = options.output_dir.resolve()
        generate_tables(
            results_dir=results_dir,
            output_dir=output_dir,
            audit_dir=output_dir / "audit",
        )
        write_all(
            root=root,
            results_root=results_dir,
            output_root=output_dir,
            audit_root=output_dir / "audit",
            loading_results_root=results_dir / "loading",
            config_root=options.config_dir.resolve(),
        )
        print(f"Tables: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
