# HydroPINN

[![C++](https://img.shields.io/badge/C%2B%2B-17-blue)](#requirements)
[![Qt](https://img.shields.io/badge/Qt-5-green)](#requirements)
[![LibTorch](https://img.shields.io/badge/ML-LibTorch-orange)](#about)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE.md)
[![Status](https://img.shields.io/badge/Status-research%20software-orange)](#scientific-review-boundaries)

Compare feedforward and LSTM networks, a conceptual physical baseline, and
physics-informed residual models for rainfall–runoff prediction, one-hour-ahead
forecasting and daily simulation.

[Build and run](#build-and-run) · [Model semantics](HydroPINN/APPROACHES.md) · [Data contract](HydroPINN/DATASET_CONTRACT.md) · [Application guide](HydroPINN/README.md)

## About

HydroPINN brings neural networks, conceptual hydrologic baselines and
physics-informed methods into one desktop and batch workflow. It supports
chronological experiments, saved-model inference and model comparisons with
explicit data support, scaling and provenance.

[GIStoOHQ](https://github.com/behzadshakouri/GIStoOHQ) is the separate companion
pipeline for acquiring, harmonizing and packaging watershed observations and
meteorology. HydroPINN consumes those packages; it does not replace GIS-based
watershed preparation.

The application was extracted from
[PyTorchCPP](https://github.com/ArashMassoudieh/PyTorchCPP), preserving relevant
history and attribution. This repository is the home for future HydroPINN work.

## Current capability

- Configure feed-forward and recurrent neural models alongside physical and
  physics-informed alternatives.
- Work with synthetic hydrologic profiles, tabular data and versioned
  GIStoOHQ packages.
- Prepare lagged inputs, contiguous sequences and training-fitted scalers.
- Run GUI experiments or use the headless `HydroBatch` runner.
- Export experiment artifacts and use supported saved checkpoints for inference.
- Inspect predictions, NSE, squared Pearson correlation, volume bias and
  residual diagnostics.
- Use separate hourly forecasting and daily simulation workflows with their
  own input, reference and checkpoint contracts.

### Methods and paper terminology

The paper, *Residual Correction of Conceptual Baselines with Feedforward and
Long Short-Term Memory Neural Networks for Rainfall–Runoff Prediction: A
Comparative Study*, uses these five method names:

| Method | Role |
|---|---|
| FFN | Plain feedforward neural network |
| LSTM | Plain long short-term memory neural network |
| Physical baseline | Study-specific conceptual rainfall–runoff model (daily: nine-parameter water balance; hourly: fixed two-reservoir simulation) |
| FFN-ResCorr | Residual-correction network using a feedforward network |
| LSTM-ResCorr | Residual-correction network using an LSTM network |

Here **residual-correction networks** use physical knowledge through a fixed
conceptual baseline and a learned correction (daily), or through physical-context
inputs and recipe-specific prediction references (hourly). They are trained on
data-fit losses only: they do not impose differential-equation or water-balance
residual penalties during training and do not guarantee water-budget closure. They
are not PINNs. The conceptual baselines are study-specific constructions, not
published models, so the results concern these recipes and not physics-informed
machine learning in general.

The software also contains modes that train with an explicit physics residual in
the loss, labelled `FFN+PINN` and `LSTM+PINN` in the GUI and sweep tools (reduced
reservoir profile; see [Model semantics](HydroPINN/APPROACHES.md) and the
[method audit](HydroPINN/METHOD_AUDIT.md)). Those are genuine PINN modes. They
were not evaluated in the paper, and their loss equations must not be used to
explain its results.

Label caution: saved *study* artifacts of the paper use `FFN+PINN` and `LSTM+PINN`
for FFN-ResCorr and LSTM-ResCorr, and the standalone `PINN` label in those study
artifacts denotes the physical baseline. These artifact labels are historical and
are kept so existing artifacts and loaders keep working; they do not mean the
physics-penalty modes above. Forecast references and physical-context inputs differ
between the FFN-ResCorr and LSTM-ResCorr workflows, so the label alone is not a
complete recipe. See [Model semantics](HydroPINN/APPROACHES.md) and the
[application guide](HydroPINN/README.md) for implementation details. Neither
hourly forecasting nor daily simulation scores should be transferred to another
task without its exact data and evaluation contract.

## Requirements

The standalone GUI build has been checked on Linux with:

- a C++17 compiler and Python3;
- Qt5 Core, Gui, Widgets and Charts, including qmake;
- LibTorch with a compiler-compatible C++ ABI;
- Armadillo, OpenMP and OpenSSL development libraries.

Keep LibTorch outside the source repository. The
[Utilities](https://github.com/ArashMassoudieh/Utilities) dependency is a pinned
Git submodule with its own Apache2.0 license. Other platforms require separate
build verification.

## Build and run

```sh
git clone --recurse-submodules https://github.com/behzadshakouri/HydroPINN.git
cd HydroPINN
mkdir build
cd build
qmake ../HydroPINN.pro LIBTORCH_PATH=/path/to/libtorch TORCH_CXX11_ABI=1
make -j2
./HydroPINN
```

For an existing checkout, initialize dependencies with
`git submodule update --init --recursive`. Set `TORCH_CXX11_ABI` to match your
LibTorch distribution. The two source generators run automatically during qmake.
A sibling PyTorchCPP checkout is not required.

For the headless runner, use a separate build directory:

```sh
mkdir build-batch
cd build-batch
qmake ../HydroBatch.pro LIBTORCH_PATH=/path/to/libtorch TORCH_CXX11_ABI=1
make -j2
./HydroBatch --help
```

## Data and workflow

Use **Data → Get watershed data…** to call GIStoOHQ’s downloader, review QC and
load a validated export. GIStoOHQ can also open its export in HydroPINN. See
[the two-way data handoff](docs/GISTOOHQ_INTEGRATION.md) for installation,
provider scope, cancellation and validation rules.

Start with the application's synthetic data to check the workflow before using
observed data. For watershed packages, follow the documented variable, unit,
validity-mask and time-coordinate contract. Training, evaluation and inference
must use compatible input support and saved preprocessing.

Review outputs by task and split, including bias and high-flow errors alongside
aggregate scores. The daily simulation workflow uses observed rainfall and must
not be described as an issue-time forecast.

Raw study observations, trained models and external research outputs are not
bundled as a complete reproducibility archive. Historical experiment scripts
remain for provenance; local paths in those scripts are not portable datasets
or instructions to repeat closed studies.

## Documentation

| Topic | Guide |
|---|---|
| Desktop workflow and supported modes | [Application guide](HydroPINN/README.md) |
| Equations, losses and method distinctions | [Model semantics](HydroPINN/APPROACHES.md) |
| Input package schema and units | [Dataset contract](HydroPINN/DATASET_CONTRACT.md) |
| GIStoOHQ data pipeline | [Pipeline](HydroPINN/GISTOOHQ_PIPELINE.md) |
| Hourly harmonization and handoff | [Hourly handoff](HydroPINN/GISTOOHQ_HOURLY_HANDOFF.md) |
| Extraction history and source revision map | [Repository split](docs/REPOSITORY_SPLIT.md) |
| Standalone build and clone checks | [Verification record](docs/SPLIT_VERIFICATION.json) |
| Related reservoir-network model | [HERON](https://github.com/ArashMassoudieh/HERON) (separate repository); an earlier version is in [`proposals/reservoir-net-pinn/`](proposals/reservoir-net-pinn/) |

## Testing

Run the lightweight scientific core check without Qt or LibTorch:

```sh
bash HydroPINN/tests/run_scientific_core_test.sh
```

Further synthetic and integration tests, with their build scripts, are in
`HydroPINN/tests/`. Some require Qt or LibTorch. Select tests relevant to the
changed component; software checks and fresh checkpoint reloads are distinct
from predictive validation on independent data.

## Scientific review boundaries

- Scores depend on the catchment, task, forcing, split, support and seed.
- Physical context or a residual correction alone does not establish
  conservation, differential-equation constraints or improved predictive skill.
- Reused development evaluations are not blind tests or operational validation.
- Missing inputs must retain their documented missingness and availability rules.
- Earlier daily research runs did not archive neural weights and scalers; later
  checkpoint support does not repair those historical artifacts.

No universal hybrid advantage or target score is promised. Review the exact
method and experiment contract before applying a result elsewhere.

## License and attribution

HydroPINN retains the upstream [GNU AGPL version3 license](LICENSE.md).
Existing source notices and author attribution are preserved in the code and
Git history. Utilities remains separately licensed under Apache2.0.
When citing a software result, identify the repository revision and the exact
experiment artifacts rather than treating the current source as a frozen study release.
