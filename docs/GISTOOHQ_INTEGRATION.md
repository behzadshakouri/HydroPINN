# GIStoOHQ and HydroPINN desktop handoff

The tools remain separate: GIStoOHQ acquires and packages data; HydroPINN
validates model inputs, configures experiments and runs models. Neither tool
embeds a second copy of the other or automatically starts training.

## Download from HydroPINN

Install GIStoOHQ in a Python environment:

```sh
python3 -m pip install -e /path/to/GIStoOHQ
```

Open **Data → Get watershed data…** in HydroPINN. Select the installed `ohqbuild`
executable, a downloads folder, site ID, outlet coordinates, explicit USGS gauge,
UTC study dates, and reviewed catchment area/source. Gauge drainage area is not
silently substituted for catchment area. Disable observed discharge for a
weather-only package.

**Check installation** runs only `ohqbuild data run --help`. **Download and
prepare** calls the existing GIStoOHQ data pipeline for USGS discharge, NASA POWER
point weather and PET, native harmonization/QC and HydroPINN export. This data
path does not require QGIS; watershed delineation and full GIS workflows still do.
It does not download basin radar/AORC products or manufacture issue-time forcing.
Historical POWER data is not an operational forecast.

Each new request gets its own workspace. Progress/output appears in the dialog.
Cancellation and the one-hour wall limit stop the backend; partial cache remains.
**Resume last request** reuses the last request's frozen arguments and workspace,
not subsequently edited form fields. There are no automatic retries. Known
project-reserved Sligo discharge dates are refused before launch.

QC must pass by default. Warning-level QC needs explicit review; failed, missing
or unrun QC is refused. Temporal asset paths, exact file membership and checksums
are checked. **Validate and use package** then runs HydroPINN's native input
validation for units, time support, catchment area and compatible rows before
selecting the Data-tab package. No training starts. Weather-only packages cannot
train supervised models; the model's existing input requirements still apply.
These are gates on the new handoff, not a retroactive change to every legacy
manual package-loading path.

## Open a GIStoOHQ export in HydroPINN

The GIStoOHQ desktop Watershed Data dialog and QGIS Data dialog provide **Open in
HydroPINN**. Choose the installed application executable in **HydroPINN executable**,
put it on PATH, or set `HYDROPINN_EXECUTABLE`.

The launcher checks schema/QC and temporal checksums, probes the application bridge
capability, and asks the native consumer to validate the package before starting
its GUI. Warnings require explicit review. Failed checks do not launch training
or silently relax the package contract.

The same native interface is available without downloading anything:

```sh
HydroPINN --capabilities
HydroPINN --validate-package /path/to/export
HydroPINN --open-package /path/to/export
```

Use `--allow-package-warnings` only after reviewing the QC report. It never permits
failed or unrun QC. The bridge's inputs are GIStoOHQ `HydroPINNExport` schema1.2.

## Verification scope

The implementation is checked using fabricated request/package fixtures,
negative QC/hash/path cases, actual native package validation and offscreen Qt
controls. Stand-in backend processes exercise success, failure, cancellation and
cache-resume behavior without network acquisition. Python launcher and existing
UI/QGIS command tests run without a live QGIS session. Real provider availability,
credentials/rate limits, live QGIS clicks and a production download are separate
checks; no real data was downloaded for implementation verification.
