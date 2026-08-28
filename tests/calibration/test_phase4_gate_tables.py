from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fhjm_state_dependence.studies.credibility_tables import run


def test_gate_table_constructs_absolute_prices_and_classifies_e1(tmp_path: Path):
    decomposition_file = tmp_path / "decomposition.csv"
    convergence_file = tmp_path / "convergence.csv"
    manifest_file = tmp_path / "manifest.json"
    pd.DataFrame(
        [
            {
                "scenario": "ordinary",
                "instrument": "1Yx5Y",
                "expiry": 1.0,
                "tenor": 5.0,
                "strike": 0.02,
                "forward": 0.02,
                "moneyness_sd": 0.0,
                "target_normal_vol": 0.01,
                "E_frozen_E1_price": 0.0100,
                "F_corrected_E1_price": 0.0101,
                "G0_frozen_PDE_price": 0.0100,
                "G_corrected_PDE_price": 0.0101,
                "A_minus_E_price": 0.0010,
                "B_minus_A_price": 0.0001,
                "C_minus_B_price": 0.000002,
                "D_minus_C_price": 0.000001,
                "C_minus_Q_price": 0.0000001,
                "B_minus_A_normal_vol_bp": 1.0,
                "C_minus_B_normal_vol_bp": 0.02,
                "D_minus_C_normal_vol_bp": 0.01,
                "C_minus_Q_normal_vol_bp": 0.001,
                "gamma_one_remainder_normal_vol_bp": 0.01,
                "F_minus_E_normal_vol_bp": 0.99,
                "G_minus_G0_normal_vol_bp": 0.99,
                "B_minus_A_normal_vol_bp_se": 0.01,
                "C_minus_B_normal_vol_bp_se": 0.001,
                "D_minus_C_normal_vol_bp_se": 0.001,
                "gamma_one_remainder_normal_vol_bp_se": 0.001,
            }
        ]
    ).to_csv(decomposition_file, index=False)
    pd.DataFrame(
        [
            {
                "scenario": "ordinary",
                "instrument": "1Yx5Y",
                "moneyness_sd": 0.0,
                "component": "B_minus_A",
                "level_steps_per_year": 64,
                "paired_minus_finest_normal_vol_bp": -0.001,
                "paired_minus_finest_normal_vol_se_bp": 0.002,
            },
            {
                "scenario": "ordinary",
                "instrument": "1Yx5Y",
                "moneyness_sd": 0.0,
                "component": "B_minus_A",
                "level_steps_per_year": 128,
                "paired_minus_finest_normal_vol_bp": 0.0,
                "paired_minus_finest_normal_vol_se_bp": 0.0,
            },
        ]
    ).to_csv(convergence_file, index=False)
    manifest_file.write_text(
        json.dumps(
            {
                "thresholds": {
                    "nonlinear_loading_rms_ratio": 0.10,
                    "annuity_drift_rms_ratio": 0.05,
                    "gamma_one_rms_ratio": 0.10,
                    "active_residual_rms_ratio": 0.05,
                    "active_residual_maximum_bp": 0.05,
                    "quadratic_to_linear_remainder_rms_ratio": 0.10,
                },
                "scenarios": [
                    {
                        "scenario": "ordinary",
                        "active_route": "E1",
                        "decomposition": str(decomposition_file),
                        "convergence": str(convergence_file),
                        "numerical_gate_passed": True,
                        "admissibility_gate_passed": True,
                        "numerical_gate_evidence": "test",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    decomposition, claims = run(manifest_file)
    assert claims.loc[0, "classification"] == "E1 credible"
    assert decomposition.loc[
        0, "A_frozen_loading_frozen_drift_MC_price"
    ] == pytest.approx(0.011)
    assert decomposition.loc[
        0, "B_linear_loading_frozen_drift_MC_price"
    ] == pytest.approx(0.0111)
