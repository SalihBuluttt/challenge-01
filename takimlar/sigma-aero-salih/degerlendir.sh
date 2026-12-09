#!/usr/bin/env bash
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-/tmp/sigma_aero_salih_cikti}"

mkdir -p "$CIKTI_DIZINI"

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --model "$TAKIM_DIZINI/model/zero_dce_pp_240x320.onnx" \
  --test-seti "$TEST_SETI" \
  --artifacts "$TAKIM_DIZINI/model/artifacts" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
