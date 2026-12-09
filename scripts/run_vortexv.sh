#!/usr/bin/env bash
# Vortex-V SoC macro variant through ORFS (sky130hd + 16 OpenRAM sky130_sram_1rw1r_64x256_8).
#
# Usage: scripts/run_vortexv.sh [config] [make target] [VAR=val ...]
#   scripts/run_vortexv.sh fetch               # clone the pinned upstream Vortex-V RTL only
#   scripts/run_vortexv.sh sim [cfg ...] [--jobs hello capcmp cosim] [--mutant M]
#                                              # Vortex-V SoC tests + whole-SoC ISS co-sim on the macro variant
#   scripts/run_vortexv.sh w1 synth            # Yosys (yosys-slang front end) only
#   scripts/run_vortexv.sh w1 grt              # floorplan + RTLMP macro placement + global route
# Configs: w1 (hardened), w1_min - see designs/vortexv/configs.mk.
# Env: WORK_HOME (default runs/orfs/vortexv), NUM_CORES (default 2), CLEAN=0 to resume.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NUM_CORES="${NUM_CORES:-2}"
# shellcheck source=env.sh
source "$here/env.sh"
vv="$MACROMIND_ROOT/designs/vortexv"
upstream_url="https://github.com/Ashtonantony28/vortex-v"

fetch() {
  local pin; pin="$(cat "$vv/UPSTREAM_PIN")"
  if [ ! -d "$vv/upstream/.git" ]; then
    git clone -q "$upstream_url" "$vv/upstream"
  fi
  if [ "$(git -C "$vv/upstream" rev-parse HEAD)" != "$pin" ]; then
    git -C "$vv/upstream" fetch -q origin "$pin" 2>/dev/null || git -C "$vv/upstream" fetch -q origin
    git -C "$vv/upstream" -c advice.detachedHead=false checkout -q "$pin"
  fi
}

cfg="${1:-w1}"; [ $# -ge 1 ] && shift
fetch
case "$cfg" in
  fetch) echo "upstream at $(git -C "$vv/upstream" rev-parse --short HEAD)"; exit 0 ;;
  sim)   exec "$MACROMIND_ROOT/.venv/bin/python" "$vv/sim/run_sim.py" "$@" ;;
esac
target="${1:-globalroute}"; [ $# -ge 1 ] && shift
case "$target" in grt) target=globalroute ;; esac

export WORK_HOME="${WORK_HOME:-$MACROMIND_ROOT/runs/orfs/vortexv}"
mkdir -p "$WORK_HOME"
log="$WORK_HOME/vortexv_${cfg}_${target}.make.log"
mk=(make -C "$FLOW_HOME" DESIGN_CONFIG="$vv/config.mk" VV_CONFIG="$cfg" WORK_HOME="$WORK_HOME" NUM_CORES="$NUM_CORES" "$@")
if [ "${CLEAN:-1}" = 1 ]; then "${mk[@]}" clean_all >/dev/null 2>&1 || true; fi
echo "== ORFS vortexv config=$cfg target=$target cores=$NUM_CORES log=$log"
t0=$(date +%s)
set +e
"${mk[@]}" "$target" >"$log" 2>&1
rc=$?
set -e
echo "== make exit code: $rc, wall time: $(( $(date +%s) - t0 )) s"
[ $rc -eq 0 ] || tail -25 "$log"
exit $rc
