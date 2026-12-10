#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
binary="${TMPDIR:-/tmp}/hydro_forecast_alignment_test"
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -I"$repo_root/HydroPINN" \
  "$repo_root/HydroPINN/tests/forecast_alignment_test.cpp" -o "$binary"
"$binary"
