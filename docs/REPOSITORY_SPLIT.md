# Repository split — 10 December 2026

Source: https://github.com/ArashMassoudieh/PyTorchCPP
Source HEAD: `3418e56b5228fd4f3d92cf78af1edfb38ab9d625`.

This repository was created in a separate local clone using git-filter-repo with an explicit tracked-path allowlist. Hydro/, Utilities/, the HydroPINN and HydroBatch project files, license and required root shared headers/sources retain their relevant history and author attribution. Commit identifiers change because unrelated paths were removed; `upstream-commit-map.txt` maps the original revisions to the extracted revisions (all-zero destinations mean a commit was omitted); the source repository and its working tree are untouched. See `split-paths.txt` for the exact allowlist and `source-files.json` for extraction-time file hashes.

Raw CSV data, external research results/checkpoints, build outputs, Qt user settings and LibTorch are not part of the extraction. No research fits or calibrations were run. Historical experiment scripts/configuration remain available; author-specific paths in those scripts are historical provenance, not standalone data dependencies of the application.

The split is initially additive: PyTorchCPP retains its copy until a separately coordinated retirement. GIStoOHQ remains separate and exchanges versioned data packages. Do not continue editing both application copies independently; future HydroPINN development should use this repository once the remote handoff is complete.

Destination approved by the user: public `behzadshakouri/HydroPINN`. The Utilities gitlink is restored at upstream commit `a1cd112419f7da5ea28401d6bfc113488f463a27` with its original remote and license. No new license or scientific-result claim is introduced by extraction.

## Standalone naming

After extraction, the application source directory was renamed from `Hydro/` to `HydroPINN/` at the user’s request. Active project, source and test references use the new name. The extraction allowlist, file-hash snapshot and upstream revision map intentionally retain the original paths/revisions as historical evidence.

## Source checkout retirement

The HydroPINN application/build targets were retired from the local PyTorchCPP checkout after migration. Shared generic wrappers and Utilities remain there; the physics-batch boundary helper remains there as a root shared header. Historical research CSVs and ignored local artifacts were preserved. Two hydrology verification qmake projects were also transferred here with updated source paths. The large upstream cleanup is a separate local commit, not a direct push to the shared PyTorchCPP mainline.
