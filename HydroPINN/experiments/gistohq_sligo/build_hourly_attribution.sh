#!/usr/bin/env bash
# Forward-only experimental tools; no fitting. See the saved attribution protocol.
set -euo pipefail
mode="${1:?Pass preflight or coalitions}"
output="${2:?Pass a NEW binary path}"
[[ ! -e "$output" ]] || { echo 'Refusing existing binary' >&2; exit 2; }
case "$mode" in
 preflight) source_name=hydrofusion_attribution_preflight.cpp ;;
 coalitions) source_name=hydrofusion_attribution_run.cpp ;;
 *) echo 'Expected preflight or coalitions' >&2; exit 2 ;;
esac
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
libtorch="${LIBTORCH_PATH:-/mnt/3rd900/Projects/libtorch}"
"${CXX:-g++}" -O1 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
 -I"$repo" -I"$libtorch/include" -I"$libtorch/include/torch/csrc/api/include" \
 -I/usr/include/x86_64-linux-gnu/qt5 -I/usr/include/x86_64-linux-gnu/qt5/QtCore \
 "$repo/HydroPINN/experiments/gistohq_sligo/$source_name" \
 "$repo/HydroPINN/evaluation/artifact_loader.cpp" "$repo/HydroPINN/evaluation/experiment_loader.cpp" \
 "$repo/HydroPINN/dataset/hydro_checksum.cpp" \
 -L"$libtorch/lib" -Wl,-rpath,"$libtorch/lib" -ltorch -ltorch_cpu -lc10 -lcrypto -lpthread -lQt5Core -o "$output"
