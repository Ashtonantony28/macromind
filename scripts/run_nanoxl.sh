#!/usr/bin/env bash
# NanoXL accelerator macro variant through ORFS (sky130hd + OpenRAM sky130_sram_1rw1r_128x256_8).
#
# Usage: scripts/run_nanoxl.sh [config] [make target] [VAR=val ...]
#   scripts/run_nanoxl.sh fetch               # clone the pinned upstream NanoXL repo only
#   scripts/run_nanoxl.sh sim [cfg ...]       # upstream end-to-end decode bench on the variant, Verilator (asic40 rb2 asic40_w64; --mutants)
#   scripts/run_nanoxl.sh asic40 synth        # Yosys (yosys-slang front end) only
#   scripts/run_nanoxl.sh asic40 grt          # floorplan + RTLMP macro placement + global route
# Configs: asic40 (40 macros) - see designs/nanoxl/configs.mk.
# Env: WORK_HOME (default runs/orfs/nanoxl), NUM_CORES (default 2), CLEAN=0 to resume.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NUM_CORES="${NUM_CORES:-2}"
# shellcheck source=env.sh
source "$here/env.sh"
nx="$MACROMIND_ROOT/designs/nanoxl"
upstream_url="https://github.com/Ashtonantony28/nanoxl-accelerator"

fetch() {
  local pin; pin="$(cat "$nx/UPSTREAM_PIN")"
  if [ ! -d "$nx/upstream/.git" ]; then
    git clone -q "$upstream_url" "$nx/upstream"
  fi
  if [ "$(git -C "$nx/upstream" rev-parse HEAD)" != "$pin" ]; then
    git -C "$nx/upstream" fetch -q origin "$pin" 2>/dev/null || git -C "$nx/upstream" fetch -q origin
    git -C "$nx/upstream" -c advice.detachedHead=false checkout -q "$pin"
  fi
}

cfg="${1:-asic40}"; [ $# -ge 1 ] && shift
fetch
case "$cfg" in
  fetch) echo "upstream at $(git -C "$nx/upstream" rev-parse --short HEAD)"; exit 0 ;;
  sim)   py="$MACROMIND_ROOT/.venv/bin/python"; [ -x "$py" ] || py=python3
         exec "$py" "$nx/sim/run_sim.py" "$@" ;;
esac
target="${1:-globalroute}"; [ $# -ge 1 ] && shift
case "$target" in grt) target=globalroute ;; esac

export WORK_HOME="${WORK_HOME:-$MACROMIND_ROOT/runs/orfs/nanoxl}"
mkdir -p "$WORK_HOME"
log="$WORK_HOME/nanoxl_${cfg}_${target}.make.log"
mk=(make -C "$FLOW_HOME" DESIGN_CONFIG="$nx/config.mk" NX_CONFIG="$cfg" WORK_HOME="$WORK_HOME" NUM_CORES="$NUM_CORES" "$@")
if [ "${CLEAN:-1}" = 1 ]; then "${mk[@]}" clean_all >/dev/null 2>&1 || true; fi
echo "== ORFS nanoxl config=$cfg target=$target cores=$NUM_CORES log=$log"
t0=$(date +%s)
set +e
"${mk[@]}" "$target" >"$log" 2>&1
rc=$?
set -e
echo "== make exit code: $rc, wall time: $(( $(date +%s) - t0 )) s"
[ $rc -eq 0 ] || tail -25 "$log"
exit $rc
