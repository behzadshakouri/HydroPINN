#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${TMPDIR:-/tmp}/hydro_experiment_exporter_test"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -I"$repo_root/HydroPINN" \
  "$repo_root/HydroPINN/tests/experiment_exporter_test.cpp" \
  "$repo_root/HydroPINN/evaluation/experiment_exporter.cpp" \
  "$repo_root/HydroPINN/evaluation/experiment_loader.cpp" \
  "$repo_root/HydroPINN/evaluation/artifact_loader.cpp" \
  "$repo_root/HydroPINN/dataset/hydro_checksum.cpp" -lcrypto -o "$binary"
"$binary"
