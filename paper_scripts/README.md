Scripts behind the misspecification / PINN paper (analysis, run drivers, freeze hash files, figure and build scripts). Data, run outputs, figures and PDFs are not included. Paths inside the scripts point to the authors' Dropbox workspace layout (analysis_20261224_misspec, analysis_20261223_pinn_loss, paper/figs).


## Publication figure revisions (26 December 2026)

The original figure generators and frozen analysis drivers are retained. The
`paper/figs/publication_*.py` scripts produce the revised layouts without fitting,
calibration, downloading data, or changing saved predictions. Generated PDF,
SVG, PNG and evidence JSON files belong in an external output directory.

Requirements: Python 3, NumPy, Matplotlib >=3.7, and Times New Roman installed
(the existing `v1style.py` contains font discovery and the method palette).
Set `HYDROPINN_PAPER_WORKSPACE` or pass `--workspace` to locate the existing
`analysis_20261223_pinn_loss` and `analysis_20261224_misspec` directories.
These inputs are not distributed in this repository; missing inputs fail rather
than trigger acquisition or training.

```bash
python3 paper_scripts/paper/figs/publication_results.py \
  --workspace '/path/to/HydroPINN paper' --output-dir /tmp/hydropinn-figures
python3 paper_scripts/paper/figs/publication_architecture.py \
  --output-dir /tmp/hydropinn-figures
python3 paper_scripts/paper/figs/publication_followup.py \
  --output-dir /tmp/hydropinn-figures
```

The results generator checks identical seed dates/indices/observations and
finite predictions. It preserves the original event centres, uses actual calendar
dates with gaps, shows zero flows and all extremes, and removes horizontal jitter
from the dose-response graphic. Its evidence JSON records the plotted metrics,
peak dates, error shares and reported dose-response coordinates. The follow-up
generator reads only the original figure's saved constants, not a training script.
The architecture schematic separates the process calibration from the discharge
statistics used to normalise the training loss.

The manuscript components, finished figures and PDFs remain in the authors'
Dropbox workspace. This repository is a script archive, not a self-contained
paper/data release; its older `build.py` also needs those manuscript components
and the archived manuscript referenced in that script.

## Diagnosing weak NSE values from existing outputs

```bash
python3 paper_scripts/analysis_20261224_misspec/diagnose_weak_nse.py \
  --workspace '/path/to/HydroPINN paper' --output-dir /tmp/hydropinn-nse-audit
```

This reads the already-completed calibrated-ET runs for the four catchments and
writes fold/pooled/seed metrics, top-error dates and input SHA-256 hashes. It
checks the exact identity `SSE = mean-bias term + spread-mismatch term +
imperfect-correlation term`. The correlation term is not a diagnosis of timing
error or causation. No observations are fetched and no model is fitted or run.
The frozen original scores remain the primary study outcomes; this audit does
not authorize retraining or replacement of weak results.


## Separate post hoc Neversink feature-response test

`posthoc_neversink_features/` contains the source, fabricated preflight,
one-shot runner, checkpoint/reload support, independent verifier and diagnostic
plots for the declared follow-up to the weak plain FFN. It replaces only the
four squared short-memory rainfall filters with log1p versions. See that
folder's README for the finite protocol and limits. The original primary
experiment and its FFN controls remain frozen; this is not a silent repair of
the paper's score table or an independent confirmation. New weights/scalers
are saved externally; historical missing checkpoints are not reconstructed.


Figure display names now distinguish `FFN-original` from the separately tested
`FFN-log1p`. This changes presentation, not the saved scientific arrays or the
original metric evidence. The main table's original and revised panels must
remain separate when regenerating the external manuscript.
