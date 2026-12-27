# Post hoc Neversink FFN feature-response test

This is a separate development intervention motivated by the original plain
FFN's pooled NSE 0.0289 and large wet-spell overprediction. It is **not** a new
water-balance penalty, replacement of the primary misspecification study, or
blind confirmation. The original experiment sources and outputs stay frozen.

## One declared change

The original 15 inputs contain nine exponentially smoothed rainfall filters,
the squares of the four shortest-memory filters, and seasonal sine/cosine.
`log1p_short_memory_v1` replaces only those four squares with `log1p(filter)` (the filter expressed numerically in mm/day, equivalently a 1 mm/day reference scale).
The nine filters and seasonal channels remain numerically identical. There is
no observed-discharge input, feature clipping, post hoc output rescaling or
additional temperature/snow data.

The architecture remains 15–32–32–4 with SiLU hidden activations and discharge
in head zero. Training remains Adam (learning rate .002, weight decay .0001),
batch128, 600 fixed epochs, and final checkpoint; scalers use valid TRAIN rows
only after 128 spin-up days. The remaining three head outputs are unused in
this penalty-free experiment.

The prospective protocol is archived in the authors' Dropbox workspace under
`results/neversink_ffn_log_features_20261226/protocol.json`: exactly 15 new
candidate fits, folds2016/17/18 × seeds42–46. The corresponding original control
predictions are reused without refitting. The protocol limits elapsed time,
process-group resident memory, address space, CPU affinity and stage artifact
size; every job has a permanent exclusive claim, no retries, and a shared
training-plus-fresh-reload deadline. A terminal claim must not be reused.

Historical runtime versions were not recorded with the original controls. The
new stage records its environment. Thus its comparison with archived controls
is not a perfectly runtime-controlled feature ablation. A gain does not by
itself prove that squared features caused all of the original failure.

## Files

- `diagnose_features.py`: read-only reconstruction of the original failure,
  feature-range exposure, seasonal errors and saved learning logs.
- `model.py`: strict historical daily reader, versioned features, trainer,
  checked inference and hash-bound weights/scalers/config bundles (NPZ/JSON).
- `preflight.py`: small fabricated two-epoch learning check, legacy network
  initialization/forward/gradient agreement, scalar feature checks, future-rain
  causality, reload equality, corruption and finite-before-clip checks.
- `run.py`: one-shot pinned protocol runner; fresh-process target-free reload
  checks every scored prediction and saved TRAIN prediction.
- `plot.py`: diagnostics from verified saved predictions, no model execution.
- `paper_note.py`: supplementary LaTeX from the independent result record.
- `verify.py`: independent raw metrics, observation/support identity, receipt
  chain, pin and limit checks; it imports neither trainer nor neural model.

Dependencies: Python3, NumPy and CPU PyTorch. No network access is used. The
real input and archived predictions are external to this repository.

```bash
# Fabricated plumbing only: does not run a research fit.
python3 paper_scripts/posthoc_neversink_features/preflight.py \
  --legacy-trainer '/path/to/analysis_20261224_misspec/train_misspec.py' \
  --output /tmp/neversink-preflight.json

# Read-only verification of the completed stage; never relaunch its run.py.
python3 paper_scripts/posthoc_neversink_features/verify.py \
  --plan '/path/to/results/neversink_ffn_log_features_20261226/protocol.json' \
  --root '/path/to/results/neversink_ffn_log_features_20261226'
```

The unchanged primary paper table describes the original recipe. Any new
result belongs to an explicitly post hoc supplement, with the retained
failures, all seeds/folds and prospective acceptance gates reported.


## Completed outcome

The 15-fit stage is CLOSED; all claims are consumed and no retry or expansion
is authorized by its protocol. The independent raw-output check gives pooled
NSE **0.028917 → 0.301862**, squared Pearson R² **0.415184 → 0.454427**,
and PBIAS **−0.46% → +2.57%**, on the same 1,020 scored days. Every fold's NSE
improves. Squared error on the two previously diagnosed July2018 days falls
78.0%. All four declared development gates pass, but this is a **partial
repair**: candidate TRAIN ensemble NSE is .881/.912/.920 against scored-year
.183/.243/.170. The candidate remains a weak model, not a replacement for the
primary controls or evidence of adequate independent skill.

The corresponding protocol, receipts, weights/scalers and full numerical
review remain in the external results folder. The paper adds a clearly labelled
post hoc supplement and preserves its original primary tables and penalty
comparisons. No default C++ feature recipe is changed by this research script.


## Paper recipe keys

The main score table now has two explicit panels: A retains the original
matched penalty experiment (`FFN-original`, squared rain features); B reports
`FFN-log1p` at Neversink (NSE0.302, PBIAS+2.6%). Other catchments are marked
not tested for the revised recipe. The abstract, methods, discussion,
conclusions, captions and supplementary note distinguish these keys. Original
plots use the `FFN-original` display label; no new penalty-minus-control effect
is computed by substituting log1p predictions into an original comparison.
