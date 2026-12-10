# HydroPINN

[![C++](https://img.shields.io/badge/C%2B%2B-17-blue)](#requirements)
[![Qt](https://img.shields.io/badge/Qt-5-green)](#requirements)
[![LibTorch](https://img.shields.io/badge/ML-LibTorch-orange)](#about)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE.md)
[![Status](https://img.shields.io/badge/Status-research%20software-orange)](#scientific-review-boundaries)

Compare data-driven and physics-guided rainfall–runoff models with a C++/Qt
application, LibTorch training, and traceable experiment outputs.

[Build and run](#build-and-run) · [Model semantics](HydroPINN/APPROACHES.md) · [Data contract](HydroPINN/DATASET_CONTRACT.md) · [Application guide](HydroPINN/README.md)

## About

HydroPINN brings neural networks, conceptual hydrologic baselines and
physics-guided methods into one desktop and batch workflow. It supports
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
  physics-guided alternatives.
- Work with synthetic hydrologic profiles, tabular data and versioned
  GIStoOHQ packages.
- Prepare lagged inputs, contiguous sequences and training-fitted scalers.
- Run GUI experiments or use the headless `HydroBatch` runner.
- Export experiment artifacts and use supported saved checkpoints for inference.
- Inspect predictions, NSE, squared Pearson correlation, volume bias and
  residual diagnostics.
- Use separate hourly forecasting and daily simulation workflows with their
  own input, reference and checkpoint contracts.

The model definitions differ between workflows. See
[Model semantics](HydroPINN/APPROACHES.md) and the
[application guide](HydroPINN/README.md) before interpreting a method label.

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
