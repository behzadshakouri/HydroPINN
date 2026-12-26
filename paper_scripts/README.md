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
