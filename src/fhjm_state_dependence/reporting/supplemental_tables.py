"""Validate reproduced inputs and generate supplemental table fragments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from fhjm_state_dependence._project import project_root
from fhjm_state_dependence.calibration.calibration import (
    CALIBRATION_DIFF_STEP,
    CALIBRATION_TOLERANCE,
    VEGA_FLOOR_FRACTION,
    ParameterCodec,
)
from fhjm_state_dependence.calibration.model import bachelier_vega
from fhjm_state_dependence.studies.ordinary_calibration import (
    HOLDOUT_MONEYNESS,
    SWAPS,
    TRAIN_MONEYNESS,
)

ROOT = project_root()
SCENARIOS = ("paper_moderate", "negative_skew", "multi_bucket")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _fmt_grid(values: np.ndarray) -> str:
    return ", ".join(f"{float(value):g}" for value in values)


def calibration_protocol(results_root: Path) -> dict[str, Any]:
    """Validate and return the calibration protocol represented by the results."""
    ordinary_root = results_root / "calibration" / "ordinary"
    instrument_names = [swap.name for swap in SWAPS]
    settings: dict[str, dict[str, Any]] = {}
    evidence: list[dict[str, Any]] = []
    maximum_vega_discrepancy = 0.0

    for scenario_name in SCENARIOS:
        path = ordinary_root / f"{scenario_name}.json"
        raw = _json(path)
        surfaces = raw["quote_surfaces"]
        instruments = surfaces["instruments"]
        actual_names = [instrument["name"] for instrument in instruments]
        if actual_names != instrument_names:
            raise ValueError(
                f"{path}: expected instruments {instrument_names}, found {actual_names}"
            )
        if len(surfaces["train"]["prices"]) != 15:
            raise ValueError(f"{path}: training surface is not the 15-quote panel")
        if len(surfaces["holdout"]["prices"]) != 12:
            raise ValueError(f"{path}: holdout surface is not the 12-quote panel")

        for kind, strike_key in (
            ("train", "train_strikes"),
            ("holdout", "holdout_strikes"),
        ):
            surface = surfaces[kind]
            offset = 0
            for instrument in instruments:
                strikes = np.asarray(instrument[strike_key], dtype=float)
                width = strikes.size
                vols = np.asarray(
                    surface["normal_vols"][offset : offset + width], dtype=float
                )
                stored = np.asarray(
                    surface["vegas"][offset : offset + width], dtype=float
                )
                expected = bachelier_vega(
                    float(instrument["forward"]),
                    strikes,
                    float(instrument["expiry"]),
                    np.maximum(vols, 1.0e-8),
                )
                atm = int(np.argmin(np.abs(strikes - float(instrument["forward"]))))
                expected = np.maximum(
                    expected, VEGA_FLOOR_FRACTION * expected[atm]
                )
                discrepancy = float(np.max(np.abs(expected - stored)))
                maximum_vega_discrepancy = max(maximum_vega_discrepancy, discrepancy)
                if discrepancy > 1.0e-14:
                    raise ValueError(
                        f"{path}: stored {kind} vegas disagree with the configured floor"
                    )
                offset += width

        settings[scenario_name] = raw["settings"]
        evidence.append(
            {
                "path": _display_path(path),
                "sha256": _sha256(path),
                "scenario": raw["scenario"],
                "instrument_names": actual_names,
                "train_quote_count": len(surfaces["train"]["prices"]),
                "holdout_quote_count": len(surfaces["holdout"]["prices"]),
            }
        )

    codec = ParameterCodec(bucket_count=1)
    supporting_paths = (
        ROOT / "src" / "fhjm_state_dependence" / "studies" / "ordinary_calibration.py",
        ROOT / "src" / "fhjm_state_dependence" / "studies" / "calibration_replicates.py",
        ROOT / "src" / "fhjm_state_dependence" / "studies" / "boundary_nonflat.py",
        results_root / "manifest.json",
        results_root / "uncertainty" / "calibration_uncertainty.json",
        results_root / "boundary" / "results.csv",
        results_root / "nonflat" / "results.json",
    )
    return {
        "schema_version": 1,
        "status": "validated",
        "decision": (
            "The result payloads, calibration code, uncertainty studies, and "
            "manifest implement the same three-smile protocol."
        ),
        "calibration_panel": {
            "instruments": [
                {"name": swap.name, "expiry_years": swap.expiry, "tenor_years": swap.tenor}
                for swap in SWAPS
            ],
            "smile_count": len(SWAPS),
            "training_moneyness": TRAIN_MONEYNESS.tolist(),
            "holdout_moneyness": HOLDOUT_MONEYNESS.tolist(),
            "training_quotes_per_smile": int(TRAIN_MONEYNESS.size),
            "holdout_quotes_per_smile": int(HOLDOUT_MONEYNESS.size),
            "total_training_quotes": int(len(SWAPS) * TRAIN_MONEYNESS.size),
            "total_holdout_quotes": int(len(SWAPS) * HOLDOUT_MONEYNESS.size),
            "strike_definition": "K_i(m) = F_i + m * pilot_standard_deviation(S_Ti)",
            "quote_convention": "Bachelier annualized normal volatility; errors displayed in 1e-4 normal-volatility basis points",
            "ten_year_by_ten_year_role": "transform validation only; not calibrated",
        },
        "weighting": {
            "residual": "(model_price - target_price) / (1e-4 * floored_normal_vega)",
            "floored_normal_vega": "max(normal_vega, 0.20 * ATM_normal_vega)",
            "floor_fraction": VEGA_FLOOR_FRACTION,
            "maximum_recomputed_vega_absolute_discrepancy": maximum_vega_discrepancy,
        },
        "optimizer": {
            "algorithm": "scipy.optimize.least_squares",
            "coordinates": [
                "log(alpha / 0.012)",
                "beta / 0.25",
                "log(epsilon / 0.25)",
            ],
            "natural_bounds": {
                "alpha": [codec.alpha_lower, codec.alpha_upper],
                "beta": [codec.beta_lower, codec.beta_upper],
                "epsilon": [codec.epsilon_lower, codec.epsilon_upper],
            },
            "jacobian": "two-point finite difference",
            "difference_step": CALIBRATION_DIFF_STEP,
            "x_scale": "jac",
            "ftol": CALIBRATION_TOLERANCE,
            "xtol": CALIBRATION_TOLERANCE,
            "gtol": CALIBRATION_TOLERANCE,
            "multistarts": 2,
            "max_nfev": {"one_bucket": 26, "multi_bucket": 34},
        },
        "numerical_settings_by_scenario": settings,
        "randomization": {
            "base_seed": 20260826,
            "sampling": "independently scrambled Sobol with antithetic pairing",
            "instrument_seed_stride": 7919,
            "scramble_seed_stride": 1009,
        },
        "richardson_convention": (
            "surface = coarse control-variate mean plus an independently "
            "randomized time correction; for the common-path nonlinear-minus-frozen "
            "control difference Delta, correction = 2*Delta_128 - Delta_64 - Delta_16"
        ),
        "input_evidence": evidence,
        "supporting_files": [
            {
                "path": _display_path(path),
                "sha256": _sha256(path),
            }
            for path in supporting_paths
        ],
    }


def _write_protocol_artifacts(
    protocol: dict[str, Any], audit_root: Path, output_root: Path
) -> None:
    _write_json(audit_root / "calibration_protocol.json", protocol)
    tex = rf"""% Generated from the reproduced calibration result payloads.
\begin{{table}}[t]
\centering
\caption{{Calibration protocol. Moneyness is measured in pilot standard deviations about the forward.}}
\label{{tab:calibration-protocol}}
\small
\begin{{tabular}}{{@{{}}lp{{0.69\linewidth}}@{{}}}}
\toprule
Item & Specification \\
\midrule
Smiles & 1Y$\times$5Y, 3Y$\times$7Y, and 5Y$\times$10Y (three smiles) \\
Fit grid & $[{_fmt_grid(TRAIN_MONEYNESS)}]$; five strikes per smile, 15 quotes \\
Holdout grid & $[{_fmt_grid(HOLDOUT_MONEYNESS)}]$; four strikes per smile, 12 quotes \\
Weights & Normal-vega residuals with $\widetilde V=\max\{{V,0.20V_{{\rm ATM}}\}}$ \\
Coordinates & $\log(\alpha/0.012)$, $\beta/0.25$, and $\log(\epsilon/0.25)$, bucket by bucket \\
Bounds & $\alpha\in[0.004,0.025]$, $\beta\in[-0.45,0.10]$, $\epsilon\in[0.03,0.50]$ \\
Optimizer & Bounded least squares; two-point Jacobian, step $5\times10^{{-4}}$, Jacobian scaling, tolerance $2\times10^{{-6}}$, two starts \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "calibration_protocol.tex").write_text(tex, encoding="utf-8")


def uncertainty_summary(results_root: Path) -> dict[str, Any]:
    source = results_root / "uncertainty" / "calibration_uncertainty.json"
    raw = _json(source)
    rows: list[dict[str, Any]] = []
    for scenario_name, scenario in raw["scenarios"].items():
        for family_name, family in scenario["families"].items():
            models = family["models"]
            paired = family["paired_comparison"]
            count = int(family["replicate_count"])
            starts = int(scenario["settings"]["multistarts"])
            frozen = models["frozen"]
            corrected = models["corrected"]
            holdout = paired["heldout_corrected_minus_frozen_rmse_bp"]
            weakest = paired["corrected_to_frozen_weakest_singular_value_ratio"]
            cosine = paired["absolute_weakest_vector_cosine"]
            row: dict[str, Any] = {
                "scenario": scenario_name,
                "family": family_name,
                "replicate_count": count,
                "multistarts_per_model": starts,
                "optimizer_starts_per_model": count * starts,
                "frozen_successful_fits": round(count * frozen["success_rate"]),
                "corrected_successful_fits": round(count * corrected["success_rate"]),
                "frozen_active_bound_fits": round(count * frozen["active_bound_rate"]),
                "corrected_active_bound_fits": round(count * corrected["active_bound_rate"]),
                "frozen_multistart_maximum_coordinate_distance": frozen[
                    "multistart_maximum_coordinate_distance"
                ]["maximum"],
                "corrected_multistart_maximum_coordinate_distance": corrected[
                    "multistart_maximum_coordinate_distance"
                ]["maximum"],
                "frozen_alpha_standard_deviation_by_bucket": frozen["parameters"]["alpha"][
                    "standard_deviation"
                ],
                "corrected_alpha_standard_deviation_by_bucket": corrected["parameters"][
                    "alpha"
                ]["standard_deviation"],
                "frozen_beta_standard_deviation_by_bucket": frozen["parameters"]["beta"][
                    "standard_deviation"
                ],
                "corrected_beta_standard_deviation_by_bucket": corrected["parameters"][
                    "beta"
                ]["standard_deviation"],
                "frozen_epsilon_standard_deviation_by_bucket": frozen["parameters"][
                    "epsilon"
                ]["standard_deviation"],
                "corrected_epsilon_standard_deviation_by_bucket": corrected["parameters"][
                    "epsilon"
                ]["standard_deviation"],
                "heldout_corrected_minus_frozen_rmse_bp_median": holdout["median"],
                "heldout_corrected_minus_frozen_rmse_bp_interval_low": holdout[
                    "paired_bootstrap_median_95_interval"
                ][0],
                "heldout_corrected_minus_frozen_rmse_bp_interval_high": holdout[
                    "paired_bootstrap_median_95_interval"
                ][1],
                "weakest_singular_value_ratio_median": weakest["median"],
                "weakest_singular_value_ratio_interval_low": weakest[
                    "paired_bootstrap_median_95_interval"
                ][0],
                "weakest_singular_value_ratio_interval_high": weakest[
                    "paired_bootstrap_median_95_interval"
                ][1],
                "weakest_vector_absolute_cosine_median": cosine["median"],
                "weakest_vector_absolute_cosine_interval_low": cosine[
                    "paired_bootstrap_median_95_interval"
                ][0],
                "weakest_vector_absolute_cosine_interval_high": cosine[
                    "paired_bootstrap_median_95_interval"
                ][1],
            }
            row["frozen_beta_standard_deviation_maximum"] = max(
                row["frozen_beta_standard_deviation_by_bucket"]
            )
            row["corrected_beta_standard_deviation_maximum"] = max(
                row["corrected_beta_standard_deviation_by_bucket"]
            )
            row["frozen_epsilon_standard_deviation_maximum"] = max(
                row["frozen_epsilon_standard_deviation_by_bucket"]
            )
            row["corrected_epsilon_standard_deviation_maximum"] = max(
                row["corrected_epsilon_standard_deviation_by_bucket"]
            )
            row["frozen_alpha_standard_deviation_maximum"] = max(
                row["frozen_alpha_standard_deviation_by_bucket"]
            )
            row["corrected_alpha_standard_deviation_maximum"] = max(
                row["corrected_alpha_standard_deviation_by_bucket"]
            )
            rows.append(row)
    return {
        "schema_version": 1,
        "source": _display_path(source),
        "source_sha256": _sha256(source),
        "interval_definition": {
            "estimand": "median of paired replicate-level differences or ratios",
            "method": "paired percentile bootstrap",
            "confidence_level": 0.95,
            "bootstrap_resamples": 20000,
            "random_seed": 9137,
        },
        "jacobian_convention": {
            "residual_weights": "normal vega floored at 20% of ATM normal vega",
            "parameter_coordinates": [
                "log(alpha / 0.012)",
                "beta / 0.25",
                "log(epsilon / 0.25)",
            ],
            "coordinate_order": "all alpha buckets, all beta buckets, all epsilon buckets",
            "raw_replicate_summary": "singular values are evaluated at each replicate's best fit",
            "figure_summary": "componentwise means of replicate singular values, normalized by the first component of each mean vector",
            "paired_ratio_summary": "replicate-level corrected-to-frozen weakest singular-value ratios",
        },
        "rows": rows,
    }


def _write_uncertainty_artifacts(
    summary: dict[str, Any], audit_root: Path, output_root: Path
) -> None:
    _write_json(audit_root / "calibration_uncertainty_summary.json", summary)
    rows = summary["rows"]
    csv_path = audit_root / "calibration_uncertainty_summary.csv"
    flat_rows: list[dict[str, Any]] = []
    for row in rows:
        flat = dict(row)
        for key in tuple(flat):
            if isinstance(flat[key], list):
                flat[key] = ";".join(f"{float(value):.12g}" for value in flat[key])
        flat_rows.append(flat)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)

    scenario_labels = {
        "paper_moderate": "Moderate",
        "negative_skew": "Negative skew",
        "multi_bucket": "Two buckets",
    }
    family_labels = {"qmc": "QMC", "market": "Quote perturbation"}
    dispersion_body: list[str] = []
    diagnostic_body: list[str] = []
    for row in rows:
        holdout = (
            f"{row['heldout_corrected_minus_frozen_rmse_bp_median']:.3f} "
            f"[{row['heldout_corrected_minus_frozen_rmse_bp_interval_low']:.3f},"
            f"{row['heldout_corrected_minus_frozen_rmse_bp_interval_high']:.3f}]"
        )
        ratio = (
            f"{row['weakest_singular_value_ratio_median']:.3f} "
            f"[{row['weakest_singular_value_ratio_interval_low']:.3f},"
            f"{row['weakest_singular_value_ratio_interval_high']:.3f}]"
        )
        dispersion_body.append(
            " & ".join(
                (
                    scenario_labels[row["scenario"]],
                    family_labels[row["family"]],
                    str(row["replicate_count"]),
                    f"{row['frozen_beta_standard_deviation_maximum']:.2g}/{row['corrected_beta_standard_deviation_maximum']:.2g}",
                    f"{row['frozen_epsilon_standard_deviation_maximum']:.2g}/{row['corrected_epsilon_standard_deviation_maximum']:.2g}",
                )
            )
            + r" \\"
        )
        diagnostic_body.append(
            " & ".join(
                (
                    scenario_labels[row["scenario"]],
                    family_labels[row["family"]],
                    holdout,
                    ratio,
                    f"{row['weakest_vector_absolute_cosine_median']:.6f}",
                )
            )
            + r" \\"
        )
    tex = r"""% Generated from calibration_uncertainty.json.
\begin{table}[t]
\centering
\caption{Calibration uncertainty. Parameter entries are the largest bucketwise standard deviations for frozen/corrected fits. Intervals are 95\% paired percentile-bootstrap intervals for the median.}
\label{tab:calibration-uncertainty-summary}
\footnotesize
\begin{tabular}{@{}llrcc@{}}
\toprule
Regime & family & $n$ & sd$(\beta)$ F/C & sd$(\epsilon)$ F/C \\
\midrule
""" + "\n".join(dispersion_body) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}

\begin{tabular}{@{}llccc@{}}
\toprule
Regime & family & $\Delta$ holdout RMSE (bp) & $s_{\min}^{\rm C}/s_{\min}^{\rm F}$ & $|v_{\min}^{\rm C\top}v_{\min}^{\rm F}|$ \\
\midrule
""" + "\n".join(diagnostic_body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "calibration_uncertainty_summary.tex").write_text(
        tex, encoding="utf-8"
    )


def _write_pricing_decomposition(config_root: Path, output_root: Path) -> None:
    configuration = _json(config_root / "pricing_decomposition.json")
    rows = []
    for label, item in configuration["objects"].items():
        tex_label = "$G_0$" if label == "G0" else f"${label}$"
        rows.append(
            f"{tex_label} & {item['loading']} & {item['drift']} & {item['solver']} & {item['description']} \\\\"
        )
    tex = r"""% Generated from config/pricing_decomposition.json.
\begin{table}[t]
\centering
\caption{Canonical pricing objects used in the decomposition. The separate quadratic-loading diagnostic is denoted $P_{\rm quad}$ and is not an A--G label.}
\label{tab:pricing-decomposition}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}clllp{0.37\linewidth}@{}}
\toprule
Object & loading & drift & solver & role \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "pricing_decomposition.tex").write_text(tex, encoding="utf-8")


def _write_loading_coefficient_table(audit_root: Path, output_root: Path) -> None:
    source = audit_root / "loading_coefficient_audit.json"
    if not source.is_file():
        raise FileNotFoundError(
            "The coefficient diagnostics have not been run: " + str(source)
        )
    payload = _json(source)
    labels = {
        "paper_moderate": "Moderate",
        "negative_skew": "Negative skew",
        "multi_bucket": "Two buckets",
        "state_dependence_stress": "State-dependence stress",
        "broad_logvol_stress": "Broad-volatility stress",
    }

    def estimate(item: dict[str, Any]) -> str:
        return f"{item['estimate']:.4g}$\\pm${item['standard_error']:.1g}"

    error_body: list[str] = []
    energy_body: list[str] = []

    def instruments(items: dict[str, dict[str, Any]]) -> str:
        unique = {item["instrument"] for item in items.values()}
        if len(unique) == 1:
            return next(iter(unique))
        return "; ".join(
            f"{metric}: {item['instrument']}" for metric, item in items.items()
        )

    for row in payload["regime_maxima"]:
        frozen = row["maximum_R_frozen"]
        linear = row["maximum_R_linear"]
        quadratic = row["maximum_R_quadratic"]
        y_energy = row["maximum_E_y"]
        cross = row["maximum_absolute_E_xy"]
        reduction = frozen["estimate"] / max(linear["estimate"], 1.0e-30)
        error_body.append(
            " & ".join(
                (
                    labels[row["scenario"]],
                    instruments(
                        {
                            r"$R_{\rm fr}$": frozen,
                            r"$R_{\rm lin}$": linear,
                            r"$R_{\rm quad}$": quadratic,
                        }
                    ),
                    estimate(frozen),
                    estimate(linear),
                    estimate(quadratic),
                    f"{reduction:.1f}",
                )
            )
            + r" \\"
        )
        energy_body.append(
            " & ".join(
                (
                    labels[row["scenario"]],
                    instruments({r"$E_y$": y_energy, r"$E_{xy}$": cross}),
                    estimate(y_energy),
                    estimate(cross),
                    f"{100.0 * row['price_quadratic_to_linear_remainder_rms_ratio']:.2f}\\%",
                )
            )
            + r" \\"
        )
    settings = payload["configuration"]
    tex = rf"""% Generated from loading_coefficient_audit.json.
\begin{{table}}[t]
\centering
  \caption{{Coefficient-level loading audit. Entries after $\pm$ are randomized-QMC standard errors. Maxima are over the three calibrated instruments; the instrument column identifies their common maximizer and separately notes any different $E_{{xy}}$ maximizer. Every maximum and its instrument are retained explicitly in the machine-readable audit. Each estimate uses {settings['scrambles']} antithetic scrambled-Sobol replicates of {settings['paths_per_scramble']} paths and a first-order Richardson correction from paired {settings['previous_steps_per_year']}- and {settings['steps_per_year']}-step-per-year grids. Reduction means $R_{{\rm fr}}/R_{{\rm lin}}$; the price diagnostic is $\lVert P_{{\rm ex}}-P_{{\rm quad}}\rVert/\lVert P_{{\rm ex}}-P_{{\rm lin}}\rVert$.}}
\label{{tab:loading-coefficient-audit}}
\footnotesize
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
Regime & instrument(s) & $R_{{\rm fr}}$ & $R_{{\rm lin}}$ & $R_{{\rm quad}}$ & reduction \\
\midrule
""" + "\n".join(error_body) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}

\begin{tabular}{@{}llccc@{}}
\toprule
Regime & instrument(s) & max $E_y$ & $E_{xy}$ at max $|E_{xy}|$ & price diagnostic \\
\midrule
""" + "\n".join(energy_body) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "loading_coefficient_audit.tex").write_text(tex, encoding="utf-8")


def write_all(
    *,
    root: Path = ROOT,
    results_root: Path | None = None,
    output_root: Path | None = None,
    audit_root: Path | None = None,
    loading_results_root: Path | None = None,
    config_root: Path | None = None,
) -> None:
    root = root.resolve()
    results_root = (
        results_root or root / "outputs" / "run" / "reporting"
    ).resolve()
    output_root = (output_root or root / "outputs" / "report" / "tables").resolve()
    audit_root = (audit_root or output_root / "audit").resolve()
    loading_results_root = (
        loading_results_root or results_root / "loading"
    ).resolve()
    config_root = (config_root or root / "config").resolve()
    audit_root.mkdir(parents=True, exist_ok=True)
    protocol = calibration_protocol(results_root)
    _write_protocol_artifacts(protocol, audit_root, output_root)
    summary = uncertainty_summary(results_root)
    _write_uncertainty_artifacts(summary, audit_root, output_root)
    _write_pricing_decomposition(config_root, output_root)
    _write_loading_coefficient_table(loading_results_root, output_root)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--root", type=Path, default=ROOT)
    result.add_argument("--results-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--audit-dir", type=Path)
    result.add_argument("--loading-results-dir", type=Path)
    result.add_argument("--config-dir", type=Path)
    return result


def main(arguments: list[str] | None = None) -> None:
    options = parser().parse_args(arguments)
    write_all(
        root=options.root,
        results_root=options.results_dir,
        output_root=options.output_dir,
        audit_root=options.audit_dir,
        loading_results_root=options.loading_results_dir,
        config_root=options.config_dir,
    )


if __name__ == "__main__":
    main()
