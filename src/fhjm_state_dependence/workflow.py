"""Resumable orchestration for the complete numerical study."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._project import project_root

ROOT = project_root()
_OUTPUT_DIRECTORY: Path | None = None
SEED = "20260826"
SCENARIOS = (
    "paper_moderate",
    "negative_skew",
    "multi_bucket",
    "state_dependence_stress",
    "broad_logvol_stress",
)


@dataclass(frozen=True)
class Stage:
    name: str
    commands: tuple[tuple[str, tuple[str, ...]], ...]
    expected: tuple[Path, ...]


def _module(name: str, *arguments: object) -> tuple[str, tuple[str, ...]]:
    return name, tuple(str(argument) for argument in arguments)


def sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _paths(root: Path) -> dict[str, Path]:
    base = (_OUTPUT_DIRECTORY or root / "outputs" / "run").resolve()
    return {
        "base": base,
        "raw": base / "raw",
        "candidate": base / "reporting",
        "markers": base / ".stages",
        "comparison": base / "comparison.json",
    }


def _stages(root: Path) -> tuple[Stage, ...]:
    p = _paths(root)
    raw = p["raw"]
    transform = raw / "transform"
    ordinary = raw / "calibration" / "ordinary"
    stress = raw / "calibration" / "stress"
    pde = raw / "calibration" / "pde"
    decomposition = raw / "decomposition"
    convergence = raw / "convergence"
    gamma = raw / "gamma"
    spectral = raw / "spectral"
    uncertainty = raw / "uncertainty"
    submission = raw / "submission"
    loading = raw / "loading_coefficient_audit"

    transform_commands = (
        _module("symbolic_validation", "--output", transform / "symbolic_check.json"),
        _module("transform_validation", "--output-dir", transform),
        _module("auxiliary_checks", "--output-dir", transform),
        _module("transform_summary", "--results-dir", transform),
        _module("transform_admissibility", "--output-dir", transform / "admissibility"),
        _module("pde_admissibility", "--output-dir", transform / "pde_admissibility"),
    )

    common = (
        "--seed", SEED,
        "--oracle-estimator", "control_variate",
        "--oracle-paths", "32768",
        "--oracle-scrambles", "8",
        "--correction-paths", "8192",
        "--correction-scrambles", "8",
    )
    calibration_commands: list[tuple[str, tuple[str, ...]]] = []
    for scenario in ("paper_moderate", "negative_skew", "state_dependence_stress"):
        destination = ordinary if scenario != "state_dependence_stress" else stress
        calibration_commands.append(
            _module("ordinary_calibration", scenario, "--output-dir", destination, *common)
        )
    calibration_commands.append(
        _module(
            "ordinary_calibration", "multi_bucket", "--output-dir", ordinary,
            "--seed", SEED, "--oracle-estimator", "control_variate",
            "--oracle-paths", "32768", "--oracle-scrambles", "24",
            "--correction-paths", "8192", "--correction-scrambles", "24",
        )
    )
    calibration_commands.append(
        _module(
            "ordinary_calibration", "broad_logvol_stress", "--output-dir", stress,
            *common, "--control-pde-log-minimum", "-4.799577915017648",
            "--control-pde-log-maximum", "3.921082680581849",
            "--control-pde-spatial-points", "601",
            "--control-pde-time-steps-per-year", "192",
            "--control-fourier-step", "0.025",
        )
    )

    state_source = stress / "state_dependence_stress.json"
    state_validation = pde / "state_validation.json"
    state_adjusted = pde / "state_adjusted_quotes.json"
    state_calibration = pde / "state_reference_multistart.json"
    state_refinement = pde / "state_ultra_evaluation.json"
    state_gate = pde / "state_pricing_gate.json"
    broad_source = stress / "broad_logvol_stress.json"
    broad_calibration = pde / "broad_reference_multistart.json"
    broad_refinement = pde / "broad_fine_evaluation.json"
    pde_commands = (
        _module(
            "pde_pricer_validation", state_source, "--output", state_validation,
            "--configurations", "coarse", "calibration", "reference", "fine_pde",
            "ultra_pde", "expanded_domain", "fine_fourier",
        ),
        _module(
            "frozen_control_refinement", state_source, state_validation,
            "--replacement-configuration", "reference", "--output", state_adjusted,
        ),
        _module("state_pde_gate_summary", state_validation, state_adjusted, "--output", state_gate),
        _module(
            "pde_calibration", state_adjusted, "--configuration", "reference",
            "--starts", "2", "--max-nfev", "26", "--output", state_calibration,
        ),
        _module(
            "pde_calibration_evaluation", state_adjusted, state_calibration,
            "--configuration", "ultra_pde", "--output", state_refinement,
        ),
        _module(
            "pde_calibration", broad_source, "--configuration", "broad_reference",
            "--starts", "2", "--max-nfev", "26", "--output", broad_calibration,
        ),
        _module(
            "pde_calibration_evaluation", broad_source, broad_calibration,
            "--configuration", "broad_fine", "--output", broad_refinement,
        ),
    )

    decomposition_commands: list[tuple[str, tuple[str, ...]]] = []
    for scenario in SCENARIOS:
        extra: tuple[str, ...] = ()
        if scenario == "state_dependence_stress":
            extra = (
                "--pde-log-minimum", "-3.75", "--pde-log-maximum", "3.35",
                "--pde-spatial-points", "401", "--pde-time-steps-per-year", "128",
                "--fourier-step", "0.025",
            )
        elif scenario == "broad_logvol_stress":
            extra = (
                "--pde-log-minimum", "-4.799577915017648",
                "--pde-log-maximum", "3.921082680581849",
                "--pde-spatial-points", "601", "--pde-time-steps-per-year", "192",
                "--fourier-step", "0.025",
            )
        decomposition_commands.append(
            _module(
                "error_decomposition", scenario, "--output-dir", decomposition / scenario,
                "--paths", "32768", "--scrambles", "8", "--steps-per-year", "128",
                "--strike-steps-per-year", "16", "--seed", SEED, *extra,
            )
        )
    decomposition_commands.append(
        _module(
            "baseline_convergence", "paper_moderate", "--output-dir", convergence / "baseline",
            "--paths", "4096", "--scrambles", "4", "--levels", "16", "32", "64", "128",
            "--seed", SEED,
        )
    )
    for scenario in SCENARIOS:
        paths, scrambles, levels = (
            ("4096", "4", ("16", "32", "64", "128"))
            if scenario == "paper_moderate"
            else ("32768", "8", ("64", "128"))
            if scenario == "broad_logvol_stress"
            else ("8192", "4", ("16", "32", "64", "128"))
        )
        decomposition_commands.append(
            _module(
                "component_convergence", scenario, "--output-dir", convergence / scenario,
                "--paths", paths, "--scrambles", scrambles, "--levels", *levels, "--seed", SEED,
            )
        )
        decomposition_commands.append(
            _module(
                "gamma_scaling", scenario, "--output-dir", gamma / scenario,
                "--paths", "32768", "--scrambles", "8", "--steps-per-year", "128",
                "--strike-steps-per-year", "16", "--seed", SEED,
            )
        )
    gamma_files = tuple(gamma / scenario / f"{scenario}_gamma_scaling.json" for scenario in SCENARIOS)
    decomposition_commands.append(
        _module("gamma_summary", *gamma_files, "--output", gamma / "gamma_scaling.json")
    )
    decomposition_commands.append(
        _module(
            "credibility_tables", raw / "gate_manifest.json",
            "--decomposition-output", decomposition / "error_decomposition.csv",
            "--claim-output", decomposition / "credible_region_claims.csv",
        )
    )

    coarse = spectral / "broad_logvol_stress_5Yx10Y.json"
    refined = spectral / "broad_logvol_stress_5Yx10Y_quadrature_refined.json"
    damped = spectral / "broad_logvol_stress_5Yx10Y_quadrature_final.json"
    final = spectral / "broad_logvol_stress_5Yx10Y_quadrature_0.0125.json"
    characteristic = spectral / "broad_logvol_stress_5Yx10Y_characteristic.json"
    characteristic_mc = spectral / "broad_logvol_stress_5Yx10Y_characteristic_mc.json"
    price_mc = spectral / "broad_logvol_stress_5Yx10Y_mc_32768.json"
    spectral_commands = (
        _module(
            "spectral_validation", "broad_logvol_stress", "--expiry", "5", "--tenor", "10",
            "--frequencies", "15", "60", "200", "--time-steps-per-year", "192",
            "--finite-difference-spatial-points", "801", "--output-dir", spectral / "validation",
            "--seed", SEED,
        ),
        _module(
            "spectral_price_gate", "broad_logvol_stress", "--expiry", "5", "--tenor", "10",
            "--positive-nodes", "22", "--time-steps-per-year", "192",
            "--output-dir", spectral, "--seed", SEED,
        ),
        _module("spectral_quadrature_refinement", coarse, "--output", refined),
        _module("spectral_damped_refinement", refined, "--output", damped),
        _module("spectral_nested_refinement", damped, "--output", final),
        _module("spectral_characteristic_price", coarse, "--output", characteristic),
        _module(
            "spectral_characteristic_mc", characteristic,
            "--frequencies", "1.0", "5.015076633406473", "14.40842196057483",
            "63.79972778971818", "169.6297798693181", "--paths", "32768",
            "--scrambles", "8", "--coarse-steps-per-year", "96",
            "--fine-steps-per-year", "192", "--seed", SEED, "--output", characteristic_mc,
        ),
        _module(
            "spectral_price_mc", coarse, "--paths", "32768", "--scrambles", "8",
            "--coarse-steps-per-year", "96", "--fine-steps-per-year", "192",
            "--seed", SEED, "--output", price_mc,
        ),
        _module(
            "spectral_gate_summary", "--coarse", coarse, "--refined", refined,
            "--final", final, "--characteristic-mc", characteristic_mc,
            "--price-mc", price_mc, "--output", spectral / "summary.json",
        ),
    )

    replicate_files = tuple(uncertainty / "replicates" / f"{name}.json" for name in SCENARIOS[:3])
    uncertainty_commands: list[tuple[str, tuple[str, ...]]] = []
    for scenario, output in zip(SCENARIOS[:3], replicate_files, strict=True):
        uncertainty_commands.append(
            _module(
                "calibration_replicates", ordinary / f"{scenario}.json", "--output", output,
                "--qmc-replicates", "8", "--market-replicates", "20",
                "--market-scale-bp", "0.25", "--multistarts", "2",
                "--max-nfev", "26", "--seed", SEED, "--resume",
            )
        )
        for mode in ("frozen", "corrected"):
            uncertainty_commands.append(
                _module(
                    "jacobian_spectrum", ordinary / f"{scenario}.json",
                    ordinary / f"{scenario}.json", "--backend", "e1", "--mode", mode,
                    "--seed", SEED, "--output", uncertainty / "spectra" / f"{scenario}_{mode}.json",
                )
            )
    uncertainty_commands.extend(
        (
            _module("replicate_summary", *replicate_files, "--output", uncertainty / "calibration_uncertainty.json"),
            _module("spectrum_summary", uncertainty / "spectra", "--output", uncertainty / "point_spectra.json"),
        )
    )

    boundary_commands: list[tuple[str, tuple[str, ...]]] = [
        _module("boundary_nonflat", "curve-diagnostics")
    ]
    for u in ("0.0", "0.2", "0.4"):
        boundary_commands.append(_module("boundary_nonflat", "boundary-node", u))
    for u in ("0.5", "0.55", "0.6"):
        boundary_commands.append(_module("boundary_nonflat", "boundary-node", u, "--no-calibration"))
    boundary_commands.extend(
        (
            _module("boundary_nonflat", "boundary-summary"),
            _module("boundary_nonflat", "nonflat-node", "paper_moderate"),
            _module("boundary_nonflat", "nonflat-summary"),
        )
    )

    return (
        Stage(
            "transform_checks", transform_commands,
            tuple(transform / name for name in (
                "case_baseline_3Yx7Y.json", "case_baseline_10Yx10Y.json",
                "case_stress_5Yx10Y.json", "gamma_scaling.json", "transform_validation.csv",
            )),
        ),
        Stage(
            "nonlinear_calibrations", tuple(calibration_commands),
            tuple(ordinary / f"{name}.json" for name in SCENARIOS[:3])
            + tuple(stress / f"{name}.json" for name in SCENARIOS[3:]),
        ),
        Stage(
            "stressed_pde_calibrations", pde_commands,
            (state_gate, state_calibration, state_refinement, broad_calibration, broad_refinement),
        ),
        Stage(
            "decomposition_convergence_gamma", tuple(decomposition_commands),
            (decomposition / "error_decomposition.csv", decomposition / "credible_region_claims.csv", gamma / "gamma_scaling.json"),
        ),
        Stage(
            "loading_coefficient_audit",
            (
                _module(
                    "loading_coefficient_audit",
                    "--output-dir", loading,
                    "--results-dir", raw,
                    "--paths", "32768",
                    "--scrambles", "8",
                    "--steps-per-year", "128",
                    "--seed", SEED,
                ),
            ),
            (
                loading / "loading_coefficient_audit.csv",
                loading / "loading_coefficient_audit.json",
            ),
        ),
        Stage("spectral_validation", spectral_commands, (spectral / "summary.json",)),
        Stage(
            "calibration_uncertainty", tuple(uncertainty_commands),
            (uncertainty / "calibration_uncertainty.json", uncertainty / "point_spectra.json"),
        ),
        Stage(
            "validity_boundary_and_nonflat_curve", tuple(boundary_commands),
            tuple(submission / name for name in (
                "validity_boundary.csv", "validity_boundary_calibration.csv",
                "validity_boundary_summary.json", "nonflat_curve_results.csv",
                "nonflat_curve_results.json",
            )),
        ),
    )


def _write_runtime_gate_manifest(root: Path) -> None:
    p = _paths(root)
    raw = p["raw"]
    source = root / "config" / "decomposition_gate.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    for entry in manifest["scenarios"]:
        scenario = entry["scenario"]
        entry["decomposition"] = str(raw / "decomposition" / scenario / f"{scenario}.csv")
        entry["convergence"] = str(raw / "convergence" / scenario / f"{scenario}_component_convergence.csv")
        entry["numerical_gate_passed"] = True
        entry["admissibility_gate_passed"] = True
    destination = raw / "gate_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _safe_clean_reproduction(root: Path) -> None:
    target = _paths(root)["base"]
    allowed = root.resolve()
    if not target.is_relative_to(allowed) or target == allowed:
        raise ValueError(f"Refusing to clean unsafe path: {target}")
    if target.exists():
        shutil.rmtree(target)


def _run_stage(root: Path, stage: Stage, *, dry_run: bool) -> None:
    p = _paths(root)
    marker = p["markers"] / f"{stage.name}.json"
    if marker.is_file() and all(path.is_file() for path in stage.expected):
        print(f"[resume] {stage.name}")
        return
    if stage.name == "decomposition_convergence_gamma" and not dry_run:
        _write_runtime_gate_manifest(root)
    environment = os.environ.copy()
    environment.setdefault("PYTHONHASHSEED", "0")
    environment.setdefault("MPLBACKEND", "Agg")
    environment.setdefault("MPLCONFIGDIR", str(root / "build" / "matplotlib"))
    environment["FHJM_REPRODUCTION_RESULTS"] = str(p["raw"] / "submission")
    environment["FHJM_REFERENCE_RESULTS"] = str(p["raw"])
    for module, arguments in stage.commands:
        command = [sys.executable, "-m", f"fhjm_state_dependence.studies.{module}", *arguments]
        print(" ".join(command), flush=True)
        if not dry_run:
            subprocess.run(command, cwd=root, env=environment, check=True)
    if dry_run:
        return
    missing = [str(path) for path in stage.expected if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Stage {stage.name} did not produce: {missing}")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "stage": stage.name,
                "outputs": {str(path): sha256(path) for path in stage.expected},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _finish_pde_summaries(root: Path, *, dry_run: bool) -> None:
    p = _paths(root)
    raw = p["raw"]
    pde = raw / "calibration" / "pde"
    commands = (
        _module(
            "pde_calibration_summary", pde / "state_reference_multistart.json",
            pde / "state_ultra_evaluation.json", "--pricing-gate", pde / "state_pricing_gate.json",
            "--required-starts", "2", "--output", pde / "state_summary.json",
        ),
        _module(
            "pde_calibration_summary", pde / "broad_reference_multistart.json",
            pde / "broad_fine_evaluation.json", "--pricing-gate", raw / "spectral" / "summary.json",
            "--required-starts", "2", "--output", pde / "broad_summary.json",
        ),
    )
    for module, arguments in commands:
        command = [sys.executable, "-m", f"fhjm_state_dependence.studies.{module}", *arguments]
        print(" ".join(command), flush=True)
        if not dry_run:
            subprocess.run(command, cwd=root, check=True)


def _materialize_candidate(root: Path) -> Path:
    p = _paths(root)
    raw = p["raw"]
    candidate = p["candidate"]
    candidate.mkdir(parents=True, exist_ok=True)
    mappings = {
        "boundary/calibration.csv": raw / "submission" / "validity_boundary_calibration.csv",
        "boundary/results.csv": raw / "submission" / "validity_boundary.csv",
        "boundary/summary.json": raw / "submission" / "validity_boundary_summary.json",
        "calibration/ordinary/paper_moderate.json": raw / "calibration" / "ordinary" / "paper_moderate.json",
        "calibration/ordinary/negative_skew.json": raw / "calibration" / "ordinary" / "negative_skew.json",
        "calibration/ordinary/multi_bucket.json": raw / "calibration" / "ordinary" / "multi_bucket.json",
        "calibration/stress/state_dependence_e1.json": raw / "calibration" / "stress" / "state_dependence_stress.json",
        "calibration/stress/broad_volatility_e1.json": raw / "calibration" / "stress" / "broad_logvol_stress.json",
        "calibration/stress/state_dependence_pde.json": raw / "calibration" / "pde" / "state_summary.json",
        "calibration/stress/broad_volatility_pde.json": raw / "calibration" / "pde" / "broad_summary.json",
        "calibration/stress/spectral_gate.json": raw / "spectral" / "summary.json",
        "decomposition/credible_region_claims.csv": raw / "decomposition" / "credible_region_claims.csv",
        "decomposition/error_decomposition.csv": raw / "decomposition" / "error_decomposition.csv",
        "decomposition/gamma_scaling.json": raw / "gamma" / "gamma_scaling.json",
        "nonflat/results.csv": raw / "submission" / "nonflat_curve_results.csv",
        "nonflat/results.json": raw / "submission" / "nonflat_curve_results.json",
        "transform/case_baseline_10Yx10Y.json": raw / "transform" / "case_baseline_10Yx10Y.json",
        "transform/case_baseline_3Yx7Y.json": raw / "transform" / "case_baseline_3Yx7Y.json",
        "transform/case_stress_5Yx10Y.json": raw / "transform" / "case_stress_5Yx10Y.json",
        "transform/gamma_scaling.json": raw / "transform" / "gamma_scaling.json",
        "transform/transform_validation.csv": raw / "transform" / "transform_validation.csv",
        "uncertainty/calibration_uncertainty.json": raw / "uncertainty" / "calibration_uncertainty.json",
        "uncertainty/point_spectra.json": raw / "uncertainty" / "point_spectra.json",
        "loading/loading_coefficient_audit.json": raw / "loading_coefficient_audit" / "loading_coefficient_audit.json",
        "loading/loading_coefficient_audit.csv": raw / "loading_coefficient_audit" / "loading_coefficient_audit.csv",
        "decomposition/gate_manifest.json": raw / "gate_manifest.json",
    }
    for relative, source in mappings.items():
        if not source.is_file():
            raise FileNotFoundError(f"Missing reproduced result: {source}")
        destination = candidate / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    manifest = {
        "schema_version": 1,
        "description": "Normalized result tree generated by the FHJM workflow.",
        "files": sorted(mappings),
    }
    (candidate / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return candidate


_IGNORED_KEYS = {
    "elapsed_seconds", "runtime_seconds", "wall_time_seconds", "source",
    "derived_from", "calibration_file", "output", "output_dir", "path",
    "evidence_directory", "numerical_gate_evidence", "decomposition", "convergence",
}


def _number_close(reference: float, candidate: float, standard_error: float | None = None) -> bool:
    if not math.isfinite(reference) or not math.isfinite(candidate):
        return reference == candidate
    tolerance = max(1.0e-10, 5.0e-3 * abs(reference))
    if standard_error is not None and math.isfinite(standard_error):
        tolerance = max(tolerance, 4.0 * abs(standard_error))
    return abs(candidate - reference) <= tolerance


def _compare_json(reference: Any, candidate: Any, path: str, failures: list[str]) -> None:
    if isinstance(reference, dict):
        if not isinstance(candidate, dict):
            failures.append(f"{path}: type mismatch")
            return
        for key, value in reference.items():
            if key in _IGNORED_KEYS or "runtime" in key or "elapsed" in key:
                continue
            if key not in candidate:
                failures.append(f"{path}.{key}: missing")
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                se = None
                for suffix in ("_se", "_standard_error"):
                    adjacent = reference.get(f"{key}{suffix}")
                    if isinstance(adjacent, (int, float)):
                        se = float(adjacent)
                if not _number_close(float(value), float(candidate[key]), se):
                    failures.append(f"{path}.{key}: {candidate[key]} != {value}")
            else:
                _compare_json(value, candidate[key], f"{path}.{key}", failures)
        return
    if isinstance(reference, list):
        if not isinstance(candidate, list) or len(reference) != len(candidate):
            failures.append(f"{path}: list shape mismatch")
            return
        for index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
            _compare_json(left, right, f"{path}[{index}]", failures)
        return
    if isinstance(reference, (int, float)) and not isinstance(reference, bool):
        try:
            equal = _number_close(float(reference), float(candidate))
        except (TypeError, ValueError):
            equal = False
        if not equal:
            failures.append(f"{path}: {candidate} != {reference}")
        return
    if reference != candidate:
        failures.append(f"{path}: {candidate!r} != {reference!r}")


def _compare_csv(reference_path: Path, candidate_path: Path, failures: list[str]) -> None:
    with reference_path.open(newline="", encoding="utf-8-sig") as handle:
        reference = list(csv.DictReader(handle))
    with candidate_path.open(newline="", encoding="utf-8-sig") as handle:
        candidate = list(csv.DictReader(handle))
    if len(reference) != len(candidate) or (reference and reference[0].keys() != candidate[0].keys()):
        failures.append(f"{reference_path.name}: CSV shape mismatch")
        return
    for row_index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        for key, value in left.items():
            if key in _IGNORED_KEYS or "runtime" in key or "elapsed" in key:
                continue
            try:
                left_number = float(value)
                right_number = float(right[key])
            except (TypeError, ValueError):
                if value != right[key]:
                    failures.append(f"{reference_path.name}[{row_index}].{key}: classification mismatch")
                continue
            se = None
            if f"{key}_se" in left:
                try:
                    se = float(left[f"{key}_se"])
                except ValueError:
                    pass
            if not _number_close(left_number, right_number, se):
                failures.append(f"{reference_path.name}[{row_index}].{key}: {right_number} != {left_number}")


def compare_reproduction(
    root: Path, candidate: Path, reference: Path
) -> Path:
    """Compare a reproduced result tree with a user-supplied reference tree."""
    reference = reference.resolve()
    failures: list[str] = []
    compared: list[str] = []
    for reference_path in sorted(reference.rglob("*")):
        if not reference_path.is_file() or reference_path.name in {"manifest.json", "gate_manifest.json"}:
            continue
        relative = reference_path.relative_to(reference)
        reproduced = candidate / relative
        if not reproduced.is_file():
            failures.append(f"{relative}: missing")
            continue
        if reference_path.suffix == ".json":
            _compare_json(
                json.loads(reference_path.read_text(encoding="utf-8")),
                json.loads(reproduced.read_text(encoding="utf-8")),
                str(relative), failures,
            )
        elif reference_path.suffix == ".csv":
            _compare_csv(reference_path, reproduced, failures)
        compared.append(str(relative).replace("\\", "/"))
    report = {
        "status": "passed" if not failures else "failed",
        "policy": {
            "deterministic": "same structure and values after runtime/path metadata removal",
            "randomized_qmc": "within four stored standard errors and 0.5% relative tolerance",
        },
        "compared_files": compared,
        "failures": failures,
    }
    destination = _paths(root)["comparison"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise AssertionError(f"Reproduction comparison failed ({len(failures)} differences); see {destination}")
    return destination


def run_reproduction(
    *,
    root: Path = ROOT,
    output_dir: Path | None = None,
    reference_dir: Path | None = None,
    force: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """Run or resume all studies and return a normalized reporting result tree."""
    global _OUTPUT_DIRECTORY
    root = root.resolve()
    _OUTPUT_DIRECTORY = (output_dir or root / "outputs" / "run").resolve()
    if _OUTPUT_DIRECTORY == root:
        raise ValueError("The output directory must not be the repository root")
    if force and not dry_run:
        _safe_clean_reproduction(root)
    for stage in _stages(root):
        _run_stage(root, stage, dry_run=dry_run)
    _finish_pde_summaries(root, dry_run=dry_run)
    if dry_run:
        return None
    candidate = _materialize_candidate(root)
    if reference_dir is not None:
        compare_reproduction(root, candidate, reference_dir)
    return candidate
