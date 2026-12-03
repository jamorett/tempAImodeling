# tempAImodeling

**Physics-informed digital twin + Conformer-DANN transfer learning for Remaining Useful Life (RUL) prediction of an industrial extruder drive train.**

> [!WARNING]
> **Disclaimer: first-approach prototype, proprietary data omitted**
>
> - **No real company data is included in this repository.** All real operating data, sensor exports, FFT captures, asset metadata, API credentials and trained model weights from the company have been deliberately **left out**. Scripts that depend on them (live API calibration, real-domain adaptation, some plots) will not run end-to-end as published.
> - The only dataset shipped here (`Synthetic_RunToFailure_Dataset.csv`) is **fully synthetic**, produced by the digital twin in this repo.
> - This is a **first-approach / exploratory attempt**. It is not a validated, production-ready prognostics system. Model choices, physical parameters, damage laws and reference values are still being explored and **must not be used for real maintenance or safety decisions**.

---

## Table of contents

- [Overview](#overview)
- [How the pipeline works](#how-the-pipeline-works)
- [Repository layout](#repository-layout)
- [What has been omitted](#what-has-been-omitted)
- [Getting started](#getting-started)
- [Running the pipeline](#running-the-pipeline)
- [Included synthetic dataset](#included-synthetic-dataset)
- [Modeling details](#modeling-details)
- [Known limitations and open work](#known-limitations-and-open-work)

---

## Overview

Real industrial machines rarely run all the way to failure, so labeled run-to-failure data is scarce. This project explores a common workaround:

1. **Build a physics-based digital twin** of the drive train (motor → 5.33:1 helical gearbox → rolling-element bearings) and simulate its vibration response.
2. **Calibrate** the twin's physical parameters so its simulated vibration spectrum matches a spectrum measured on the real machine.
3. **Generate synthetic run-to-failure histories** by letting bearing damage accumulate stochastically, with RUL labels assigned only after each simulated failure.
4. **Train a Conformer RUL regressor on the synthetic data**, then **adapt it to unlabeled real sensor data** with adversarial domain adaptation (DANN, gradient reversal).

## How the pipeline works

```mermaid
flowchart LR
    A[Condition-monitoring API<br/>real FFT spectrum<br/><i>omitted</i>] --> B[Calibration<br/>differential evolution]
    T[Digital twin<br/>rotor-bearing ODE model] --> B
    B --> C[digital_twin_calibration.json]
    C --> D[Synthetic run-to-failure generator<br/>stochastic damage accumulation]
    D --> E[Synthetic_RunToFailure_Dataset.csv]
    E --> F[Conformer pre-training<br/>source domain]
    R[Real unlabeled sensor history<br/><i>omitted</i>] --> G[Adversarial fine-tuning<br/>DANN / GRL]
    F --> G
    G --> H[RUL model weights]
    H --> P[Result plots]
```

## Repository layout

The repo contains **two generations** of the pipeline. v1 is the original approach; v2 is a more physically detailed rework.

| Stage | v1 (original) | v2 (rework) |
|---|---|---|
| Digital twin core | `digital_twin_core.py` — 2-DOF rotor with Hertzian rolling-element contact, gear-mesh loads, motor + gearbox unbalance | `twin_core_v2.py` — 4-DOF rigid rotor on two bearings (DE/NDE), gyroscopic coupling, nonlinear radial or rolling-element support, static-equilibrium solver |
| Spectral calibration | `twin_calibration.py` — fits mass, shaft stiffness, damping, spectral gain | `twin_calibration_v2.py` — fits mass, inertia, bearing stiffness/damping scales, eccentricity, gain, with engineering-prior regularization |
| Synthetic data | `twin_synthetic_generator.py` | `twin_data_generator.py` — operating-point variation (RPM, power) and DE-local radial features |
| RUL model | `conformer_transfer_learning.py` — single feature (normalized RMS) | `conformerv2.py` — 5 shared normalized features, positional encoding, saved config |
| Plots | `generate_final_plots.py` (v1 only) | — |

Shared / supporting files:

| File | Purpose |
|---|---|
| `api_service.py` | REST client for the vendor condition-monitoring cloud (OIDC token exchange, FFT, condition history, timeseries, events). Requires credentials that are **not** included. |
| `digital_twin_calibration.json` | Example calibration output (v1 schema: `m_rotor`, `k_shaft`, `c_sys`, `spectral_gain`, `rpm`, `power_kw`). |
| `Synthetic_RunToFailure_Dataset.csv` | Synthetic run-to-failure dataset (v1 schema). See [below](#included-synthetic-dataset). |

> **Note:** the committed JSON and CSV follow the **v1 schema**. The v2 scripts expect different columns/keys, so you need to rerun v2 calibration and generation to use the v2 path.

## What has been omitted

These files or resources are referenced by the code but **intentionally not published**:

| Missing item | Used by | Effect if absent |
|---|---|---|
| `.env` with `ABB_API_KEY`, `API_TOKEN`, `ORGANIZATION_ID` | `api_service.py`, both calibration scripts | Calibration cannot fetch the real target spectrum and exits. |
| `powerbi_data/ML_Master_Dataset.csv` (real sensor history) | `conformer_transfer_learning.py`, `conformerv2.py`, `generate_final_plots.py` | Domain-adaptation phase is skipped; the model is trained on synthetic data only. Feature-space plot fails. |
| `fft_sample.json` (real FFT capture) | `generate_final_plots.py` | Calibration-spectrum plot fails. |
| `digital_twin_conformer.weights.h5` (trained weights) | `generate_final_plots.py` | Produced locally by running a training script. |

To use the pipeline with your own data, provide equivalents in the same formats (column aliases accepted by the real-data loader are listed in `prepare_real_dataframe()` in `conformerv2.py`).

## Getting started

### Requirements

Python 3.9+ is recommended. There is no `requirements.txt` yet. Install the libraries the scripts import:

```bash
pip install numpy pandas scipy scikit-learn tensorflow matplotlib requests python-dotenv
```

### Optional: credentials for live calibration

Only needed if you have access to a compatible condition-monitoring API. Create a `.env` file (never commit it):

```dotenv
ABB_API_KEY=your-api-key
ORGANIZATION_ID=your-organization-id
# or, instead of an API key:
# API_TOKEN=your-bearer-token
```

## Running the pipeline

### Synthetic-only (works with what is in this repo)

```bash
# Quick stability check of the v1 twin
python digital_twin_core.py

# Regenerate the v1 synthetic dataset from the included calibration file
python twin_synthetic_generator.py

# Pre-train the v1 Conformer on synthetic data
# (adaptation phase is skipped automatically without real data)
python conformer_transfer_learning.py
```

### Full v2 path (needs omitted resources)

```bash
python twin_calibration_v2.py   # needs API credentials; writes digital_twin_calibration.json (v2 schema)
python twin_data_generator.py   # 40 cycles, writes Synthetic_RunToFailure_Dataset.csv (v2 schema)
python conformerv2.py           # pre-train + adapt; needs powerbi_data/ML_Master_Dataset.csv for phase 2
```

Outputs: `digital_twin_conformer.weights.h5` and (v2) `digital_twin_conformer_config.json` with feature list, sequence length and reference values.

> ⚠️ `twin_calibration.py` and `twin_calibration_v2.py` call the API **at import time** and overwrite `digital_twin_calibration.json` when they finish.

## Included synthetic dataset

`Synthetic_RunToFailure_Dataset.csv`, generated by the v1 twin:

- **50** simulated lifecycles, **9,141** rows, one sample every **6 operating hours**
- Simulated failure (damage ≥ 0.8) between roughly **756 and 1,428 hours**

| Column | Description |
|---|---|
| `cycle_id` | Simulated lifecycle index |
| `hours_elapsed` | Operating time in the cycle [h] |
| `RUL` | Remaining useful life [h], assigned retrospectively after failure |
| `sim_rms_y` | Simulated vibration velocity RMS [mm/s] |
| `sim_rms_norm` | RMS / healthy baseline (1.5 mm/s) |
| `sim_crest_factor` | Synthetic crest factor indicator |
| `sim_kurtosis` | Synthetic kurtosis indicator |
| `damage_fraction` | Accumulated damage D ∈ [0, 0.95] |

## Modeling details

**Digital twin.** Equations of motion are integrated with SciPy's stiff `BDF` solver. Bearing contact follows Hertzian `K·δ^1.5` with radial clearance; localized defects reduce contact stiffness over an angular window. Gear-mesh tangential, radial and axial loads come from motor power, 20° pressure angle and 15° helix angle. A settling period is discarded before features are extracted.

**Calibration.** `scipy.optimize.differential_evolution` minimizes a weighted spectral error between the simulated velocity spectrum (mm/s) and the measured radial spectrum. The motor 1X peak is located in the 1450–1650 RPM band, and the loss puts extra weight on the 1X and gearbox (or 2X/3X harmonic) bands.

**Damage accumulation.** A stochastic Paris-Erdogan-style law, roughly `ΔD = λ · noise · (RMS / RMS_ref)^m · Δt`. λ varies per cycle and v2 adds operating-severity factors for power and RPM. Lifetime is an emergent result of the simulation, not an input, and RUL labels are created only after failure to avoid target leakage.

**RUL model.**
- Conformer block (half-step feed-forward → multi-head self-attention → GLU + depthwise convolution → feed-forward) over 24-step sequences
- Piecewise-linear RUL target (constant early-life plateau)
- Asymmetric MSE that penalizes over-predicting RUL 5× more than under-predicting it, for safety
- Domain classifier behind a Gradient Reversal Layer with annealed α; real-domain samples carry zero RUL weight because they are unlabeled
- Real data: idle periods are masked, and features are normalized to healthy references so both domains share a scale

## Known limitations and open work

As a first approach, this project has clear gaps:

- **No validation on real failures.** Without labeled real run-to-failure data, RUL accuracy on the actual machine is unknown. The synthetic hold-out score does not measure real-world performance.
- **The damage law is phenomenological.** Its constants are hand-tuned to give plausible lifetimes, not fitted to failure records.
- **v1 kurtosis and crest factor are not extracted from the simulated signal.** They are analytic functions of damage plus noise.
- **Reference and baseline values** (healthy RMS, power, RPM, ISO thresholds) are initial placeholders and should come from a larger healthy-baseline dataset.
- **Two pipeline versions live side by side** with incompatible artifact schemas. Consolidating on v2 is the intended direction.
- **Engineering housekeeping:** no `requirements.txt`, tests, CLI arguments or fixed seeds in the generators. Code comments mix Spanish and English. Calibration scripts run network calls at import.

Contributions, critiques and suggestions are welcome.
