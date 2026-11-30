#!/bin/bash
# Build the one-card FXB for Qwen3.8-27B FP8. Usage: ./build_fxb.sh [out.fxb] [compile_cache_dir] [--force]
# The build reads only config.json: fxb_config/config.json is a copy of the FP8 model dir's config.json
# (prep_fp8.py output). fxb_single_card.py overlays it on the baked Qwen3.6-27B kernel config (MODEL_CONFIG).
# GDN_SNAP_F32 (default 1: f32 in-loop SSM snapshots like qwen36_fp8), GDN_CONV_FIX (default 1) pass through.
# Prefill runs in GDN_MAX_SEQ-token chunks: 256 by default, 128 also works.
# Defaults to ../_fxb & compile/qwen38-27b-1card-sdk5-p256.fxb and ../_fxb & compile/compile-cache-sdk5 when that folder exists,
# like qwen36_fp8. Without it: /root/.cache/qwen38_work.
# Skips building when <out.fxb> already exists and is non-empty unless --force or FORCE_COMPILE=1 is set.
set -euo pipefail
HERE=$(cd "$(dirname "$0")"; pwd)
BUNDLE="$HERE/../_fxb & compile"
force=${FORCE_COMPILE:-0}
pos=()
for arg in "$@"; do
  if [ "$arg" = "--force" ]; then force=1; else pos+=("$arg"); fi
done
if [ -d "$BUNDLE" ]; then DEF_DIR=$BUNDLE; else DEF_DIR=/root/.cache/qwen38_work; fi
OUT=${pos[0]:-$DEF_DIR/qwen38-27b-1card-sdk5-p256.fxb}
if [ -n "${pos[1]:-}" ]; then
  CACHE=${pos[1]}
elif [ -d "$BUNDLE/compile-cache-sdk5" ]; then
  CACHE="$BUNDLE/compile-cache-sdk5"
else
  CACHE="$(dirname "$OUT")/compile-cache-sdk5"
fi
if [ "$force" != "1" ] && [ -s "$OUT" ]; then
  size=$(wc -c < "$OUT" | tr -d ' ')
  echo "skip $OUT (already exists, ${size} bytes; pass --force or set FORCE_COMPILE=1 to rebuild)"
  exit 0
fi
mkdir -p "$(dirname "$OUT")" "$CACHE"
ENV=${FURIOSA_ENV:-/root/miniconda3/envs/porting}
export MODEL_CONFIG=$HERE/fxb_config/config.json
export GDN_MAX_SEQ=${GDN_MAX_SEQ:-256}
export GDN_SNAP_F32=${GDN_SNAP_F32:-1}
export GDN_CONV_FIX=${GDN_CONV_FIX:-1}
echo "GDN_SNAP_F32=$GDN_SNAP_F32 GDN_CONV_FIX=$GDN_CONV_FIX GDN_MAX_SEQ=$GDN_MAX_SEQ out=$OUT cache=$CACHE"
export VIS_MAX=${VIS_MAX:-256}
ML=${MAX_LEN:-2048}
DEC_BATCHES=${DEC_BATCHES:-1}
export DEC_MAX=$(echo "$DEC_BATCHES" | tr , '\n' | sort -n | tail -1)
case $GDN_MAX_SEQ in
  128) TW=1,128;     ATT="(1,128,128),(1,$ML,1),(1,$ML,128)" ;;
  256) TW=1,128,256; ATT="(1,128,128),(1,256,256),(1,$ML,1),(1,$ML,128),(1,$ML,256)" ;;
  *) echo "GDN_MAX_SEQ must be 128 or 256" >&2; exit 1 ;;
esac
for b in $(echo "$DEC_BATCHES" | tr , ' '); do
  [ "$b" = 1 ] && continue
  TW=$(echo "$TW,$b" | tr , "\n" | sort -nu | paste -sd,); ATT="$ATT,($b,$ML,1)"
done
export PATH=$ENV/bin:$PATH   # the 2026.5 furiosa-tcc must come first; /usr/local/bin has 2026.4
cd "$HERE"
TP=8; [ "${DUAL:-0}" = 1 ] && TP=16
echo "DUAL=${DUAL:-0} tp=$TP"
exec "$ENV/bin/python" fxb_single_card.py build -tp $TP -O O3 --max-model-len "$ML" \
  --tokenwise-buckets "$TW" --attention-buckets "$ATT" \
  --concurrency ${CONCURRENCY:-3} --no-fast-fail --compiler-cache-dir "$CACHE" --build-report ${DRY_RUN:+--dry-run} fxb_config "$OUT"
