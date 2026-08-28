# FHJM-SV-Calibration

Research code for first-order state dependence of swap-rate loadings in
factor HJM models with lognormal stochastic volatility. The repository contains
the model implementation, transform and calibration studies, numerical inputs,
tests, and the Python generators for the paper's tables and figures.

The manuscript, bibliography, compiled PDF, and generated numerical or visual
outputs are intentionally excluded. Every run writes to `outputs/`, which is
ignored by Git.

## Repository layout

```text
config/                              Numerical study definitions and thresholds
src/fhjm_state_dependence/
  calibration/                      Curves, scenarios, pricing, and calibration
  transform/                        Transform, PDE, spectral, and MC methods
  studies/                          Executable numerical studies
  reporting/                        Table and figure generators
  workflow.py                       Resumable full-study orchestration
  cli.py                            `fhjm` command-line interface
tests/
  calibration/                      Calibration and curve tests
  transform/                        Transform, PDE, and spectral tests
  repository/                       Dependency-boundary test
```

## Installation

Python 3.12 is required. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
```

For an editable development install without the lock file:

```powershell
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

## Verification

```powershell
.\.venv\Scripts\fhjm.exe verify
```

This runs the computational test suite only. It does not inspect or compile a
manuscript.

## Numerical reproduction

The complete study is computationally expensive and resumable:

```powershell
.\.venv\Scripts\fhjm.exe reproduce --output-dir outputs\run
```

Use `--dry-run` to print the study commands, or `--force` to discard and rebuild
the selected output directory. The normalized result tree used by the reporting
commands is written to `outputs\run\reporting`.

Generate the visual and tabular artifacts after reproduction:

```powershell
.\.venv\Scripts\fhjm.exe figures `
  --results-dir outputs\run\reporting `
  --output-dir outputs\report\figures

.\.venv\Scripts\fhjm.exe tables `
  --results-dir outputs\run\reporting `
  --output-dir outputs\report\tables
```

The table command emits LaTeX fragments and a machine-readable numerical
summary; it does not require or build a TeX document.

## Scope

All experiments are synthetic and controlled by tracked configurations and
random seeds. The implementation has no runtime dependency on the separate
Curve Construction, Yield Curve Model, or StochVolModels repositories.
