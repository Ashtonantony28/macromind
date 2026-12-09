# Vortex-V SoC macro variant (sky130hd)

A third real-RTL macro-placement benchmark for MacroMind, after tiny-gpu
([tinygpu-macro-variant.md](tinygpu-macro-variant.md)) and SpikeMesh
([spikemesh-macro-variant.md](spikemesh-macro-variant.md)), and the first CPU. It
hardens the user's out-of-order RV64 core with its int8 ML extension
([Ashtonantony28/vortex-v](https://github.com/Ashtonantony28/vortex-v)) inside its
SoC, with OpenROAD-flow-scripts on **sky130hd** and the SoC RAM in **16 OpenRAM SRAM
macros**. It is also the first time Vortex-V has synthesis, area, timing and power
numbers: its own flow uses yosys 0.33, which cannot parse its packages; MacroMind's
yosys-slang front end can.

The Vortex-V repo is not modified: upstream is cloned (gitignored) into
`designs/vortexv/upstream/` at the commit in `designs/vortexv/UPSTREAM_PIN`
(`f4c6c4b`), and everything else lives here.

```bash
scripts/run_vortexv.sh fetch                # clone upstream at the pin
scripts/run_vortexv.sh sim                  # SoC tests + whole-SoC ISS co-sim on the macro RAM (w1, w1_min)
scripts/run_vortexv.sh sim w1 --jobs cosim --mutant byte_mask    # a wrapper mutant: must FAIL
scripts/run_vortexv.sh w1 synth             # Yosys only (yosys-slang front end), ~30 min
scripts/run_vortexv.sh w1 grt               # + floorplan, RTLMP macro placement, place, CTS, global route
pytest tests/test_vortexv.py                # fast checks;  pytest -m eda tests/test_vortexv.py  for sims + mutants
python -m macromind.harness sweep --design sky130hd/vortexv_w1 --placer rtlmp macromind-grid --seeds 0 --stop-after grt
```

## 1. The variant

Vortex-V's SoC (`rtl/soc/vortex_soc.sv`) has one unified 16 KiB RAM with **three read
ports** (two instruction words, one data word) and one byte-masked write port. With
`SYNC_MEM=1` (Vortex-V ADR 0012) every read port is registered, which is how an SRAM
macro behaves. The sky130 OpenRAM macro in the ORFS image,
`sky130_sram_1rw1r_64x256_8` (64-bit word, 256 deep, byte write mask, 1040.76 x
403.035 um), has one read/write port and one read port. So the RAM is kept twice:

| Mirror | Port 0 (RW) | Port 1 (R) | Macros |
|---|---|---|---|
| fetch bank | every store | the 64-bit word holding the fetch pc, every cycle | 8 |
| data bank | every store | the load address, in every cycle without a store | 8 |

16 KiB / (256 x 8 bytes) = 8 macros per mirror, **16 macros**. A store writes the same
bytes into both mirrors, so they never differ (the co-sim checks this word for word).

| File | What it is |
|---|---|
| `rtl/vortex_ram.sv` | Drop-in replacement for upstream `rtl/fpga/vortex_ram.sv` (same module name, parameters, ports). Maps the RAM onto the two mirrors when `SYNC=1` and the size is a multiple of 2 KiB; otherwise it is upstream's model unchanged (`FORCE_FLOPS=1` forces that). |
| `rtl/vortexv_soc_top.sv` | Wraps upstream `vortex_soc` with the core configuration from defines (`configs.mk`). |
| `rtl/vortex_ooo_core.sv` | Derived from upstream by `derive_rtl.py` (`--check` in the tests): its simulation-only RAT check (`always` block with `$fatal`) is wrapped in `` `ifndef SYNTHESIS ``, because yosys-slang cannot elaborate `$fatal` in procedural code. Nothing else changes. |
| `sim/run_sim.py`, `sim/soc_cosim.py` | Simulation on the macro RAM (below). The macro model is SpikeMesh's (`designs/spikemesh/sim/`), which drives X on any cycle without a read. |
| `config.mk`, `configs.mk`, `constraint.sdc`, `files.f` | ORFS design (sky130hd, slang front end, 50 ns clock, 4.5 x 4.5 mm die, placement density 0.22). |
| `macromind/harness/designs/sky130hd/vortexv_w1/config.mk` | Harness adapter (`--design sky130hd/vortexv_w1`). |

Hardened configuration `w1`: out-of-order core at `WIDTH=1`, branch speculation,
load/store queue with store-to-load forwarding, 3-stage pipelined Xmlacc unit,
`SYNC_MEM=1`, no capture/compare timer.

### Behaviour against upstream's RAM, and caveats

* **`WIDTH=1` only.** A macro port returns one 64-bit word per cycle, so the second
  instruction port (`idata1`, pc + 4) is only right when pc + 4 is in the same word.
  The core at `WIDTH=1` never uses it (its second decoder's outputs are dead). A
  two-wide core would need a third mirror (24 macros).
* **Self-modifying code in the same cycle.** Upstream's model returns the *old* word
  when a fetch and a store hit the same word in one cycle; the macro's read during a
  write on its other port is undefined. RISC-V requires a `FENCE.I` before executing
  stored code anyway. The simulation model counts such collisions and the co-sim
  asserts there are none (0 over every program below).
* **Load data in the cycle after a store** holds the previous read instead of the old
  word at that address. The core never consumes it: it has one data port, so a store
  cycle carries no load.

### Simulation (upstream tests on the macro RAM)

`run_sim.py` builds upstream's core and SoC RTL with `vortex_ram.sv` swapped for the
wrapper and the macro model, and runs:

| Job | What | `w1` | `w1_min` |
|---|---|---|---|
| `hello` | upstream `verif/soc/test_soc.py::soc_hello`: `sw/hello` in C (UART, MMIO ordering, an int8 dot product on Xmlacc checked against C, CSRs, timer interrupt) | pass | pass |
| `capcmp` | upstream `soc_capcmp` (`CAPCMP=1`): firmware captures crank/cam edges under the external interrupt and schedules outputs to the exact tick | pass | pass |
| `cosim` | whole-SoC lockstep against upstream's ISS: 25 random RV64IM + Xmlacc programs (default mix, 7,595 retires) + 25 Xmlacc-heavy (8,220 retires) + 16 directed bank-hopping programs (6,660 retires); every retire compared with the ISS on pc / rd / value, the data region byte for byte, and the two mirrors word for word | pass | pass |

`soc_cosim.py` reuses upstream's `cosim_lockstep` unchanged and swaps only the program
runner: the program is written into both mirrors' macro models over VPI, the SoC is
reset, and the core's debug retire ports (left open by the SoC) are sampled. The
directed **bank sweep** exists because the random programs keep their data in one
4 KiB region (two macros): it hops loads and stores of every size and offset across
all seven macro banks above the code, so a wrong bank select shows up in a register.

**Mutants** (`run_sim.py --mutant`, `pytest -m eda tests/test_vortexv.py`). Each one
must make the co-sim fail, and each does:

| Mutant | Caught by |
|---|---|
| `no_fetch_mirror`: stores never reach the fetch bank | mirror check (the programs never execute what they store) |
| `byte_mask`: every store writes the whole word | ISS lockstep (wrong register values), mirror check, `capcmp` firmware |
| `dbank_unregistered`: data macro picked with this cycle's bank instead of the load's | bank sweep only |
| `dofs_unregistered`: load data shifted by this cycle's byte offset | ISS lockstep |
| `fhalf_unregistered`: instruction half picked with this cycle's pc bit | everything (the core runs garbage) |

## 2. Synthesis and floorplan

Yosys (slang front end, abc) on `w1` takes about 30 minutes and gives **186,393 cells
and 8.33 mm² including the 16 macros** (the macros are 16 x 0.42 mm² = 6.71 mm², so the
standard cells are about 1.6 mm²). The die is 4.5 x 4.5 mm (20.25 mm²) with a 0.22
global-placement density; after placement and resizing there are about 386k standard
cells and utilisation is 0.46.

Two smaller dies did not route. At 3.6 x 3.6 mm and density 0.45, and at 4.5 x 4.5 mm and
density 0.35, global route was still above 17,000 overflowing gcells after 20 iterations.
The OoO core's wiring (rename tables, a physical register file of about 4,000 flip-flops, wakeup
buses) is what congests, not the macros.

**The clock is 50 ns.** At 25 ns the floorplan WNS was -27.6 ns. After CTS the worst
path runs from the ROB head pointer to a physical-register-file write, about 230 logic
stages deep, mostly AND-OR carry-chain cells (`a21o`, `a21oi`, `o21ai`), arriving at
59 ns. In `vortex_ooo_core` the ROB head feeds the oldest-first issue select
(`age = iq_rob[i] - rob_head` for every issue-queue entry), the winner's operands are
read from the PRF, and a one-cycle op executes and writes the PRF in the same cycle. So
the long path is select, operand read, execute and writeback chained in one cycle. It
is not the multiplier: `vortex_muldiv` latches its product. Splitting select from
execute (one extra pipeline stage) is the first change for frequency, and it belongs
upstream in Vortex-V.

The OpenRAM LEF has about 0.9 M obstruction rectangles per macro, and with it PDN peaked
near 11 GB. `scripts/make_abstract_lef.py` merges them into about 0.13 M rectangles
(`designs/vortexv/lef/`, generated, not committed), which brings PDN to 2.3 GB.

## 3. ORFS results, `w1`

Seed 0 for every placer except SA (seed 1, see below). Same synthesis, die (4.5 x 4.5
mm), density (0.22) and 50 ns clock. "GRT overflow" is the router's final overflow
count, or the overflowing-gcell count in its last congestion report when the run was
stopped. WNS and power come from the post-CTS report, so all five rows are compared at
the same stage; fmax is 1 / (50 ns - WNS).

| Placer | GRT overflow | GRT wirelength | WNS (post-CTS) | fmax | Power | Std-cell util |
|---|---|---|---|---|---|---|
| RTLMP (ORFS default) | did not converge: 6,444 at iteration 15, 6,753 at 20 (stopped) | n/a | -6.66 ns | 17.7 MHz | 0.167 W | 0.459 |
| MacroMind grid | 373 (failed) | 37.03 m | -5.66 ns | 18.0 MHz | 0.179 W | 0.461 |
| MacroMind SA, seed 0 | n/a: detailed placement failed (DPL-0036, 275 cells) | n/a | n/a | n/a | n/a | n/a |
| MacroMind SA, seed 1 | did not converge: 12,437 at iteration 10, 13,326 at 15 (stopped) | n/a | -16.28 ns | 15.1 MHz | 0.174 W | 0.475 |
| **MacroMind RL (rl-v2-proxy)** | **0** | **32.73 m** | **-4.78 ns** | **18.3 MHz** | 0.176 W | 0.470 |

Area is the same for every row (20.25 mm² die, 16 macros). After global route and
repair the RL run reports WNS -7.16 ns with parasitics from the routed wires, 3,503
setup-violating endpoints, 26 antenna pin violations (repaired in detailed route, which
was not run) and 0.176 W.

**What this shows.** On this design only the RL placement routes. The grid placement
comes close (373 overflow) with 13% more wire, RTLMP's macro placement leaves a
congestion hot spot the router cannot clear, and SA either leaves cells that cannot be
legalised (seed 0) or packs the macros so that the core is badly congested (seed 1).
SA is the method that matched RL on the small benchmarks in report v1, so the gap here
comes from scale: 16 large macros around a 386k-cell core. The RL policy was fine-tuned
on this floorplan's proxy (`runs/rl-v2/vortexv45/proxy`, 15 minutes on 4 CPU cores),
so it saw this design before placing it; grid, SA and RTLMP did not need training.

SA seed 1 used `GPL_TIMING_DRIVEN=0`: with timing-driven global placement, OpenROAD
segfaulted in `3_3_place_gp` (the same crash the SpikeMesh design hit).

### 3.1 Does the RL result hold up?

Two extra RL runs check that the result is not one lucky placement. One uses a second
seed, which gives a different macro placement. The other packs the standard cells tighter
(global-placement density 0.30 instead of 0.22) around the same seed-0 macros.

| RL run | GRT overflow | GRT wirelength | WNS post-CTS | fmax (post-CTS) | WNS after GRT + repair | Power |
|---|---|---|---|---|---|---|
| seed 0, density 0.22 (table above) | 0 | 32.73 m | -4.78 ns | 18.3 MHz | -7.16 ns | 0.176 W |
| seed 1, density 0.22 | 0 | 32.53 m | -5.89 ns | 17.9 MHz | -7.73 ns | 0.180 W |
| seed 0, density 0.30 | 0 | 33.17 m | -4.68 ns | 18.3 MHz | -10.08 ns | 0.178 W |

* **Both seeds route with 0 overflow**, at 32.5-32.7 m of wire, 12% less than grid's
  37.0 m. Across two seeds RL beats every baseline on routability. Post-CTS slack differs
  by about 1 ns between the seeds, which is about the size of RL's lead over grid
  (0.9 ns), so the timing lead is within seed noise. The routability lead is not.
* **Density 0.30 still routes**, but it does not pay. The placer's own wirelength
  estimate drops 4% (23.0 m vs 24.0 m), yet the routed wire is 1.3% longer, because the
  router detours around the denser regions. Post-route slack is also 2.9 ns worse. The
  die is fixed at 4.5 x 4.5 mm, so a higher density does not shrink the chip. A smaller
  die would need a new floorplan and an RL fine-tune on it.

## 4. Caveats

* Global route only: detailed route, DRC and signoff timing have not been run.
* One seed per placer, so the comparison has no error bars.
* The 50 ns clock is set by the core, not the macros: oldest-first select, operand
  read, execute and PRF write share one cycle (section 2).
* `w1_min` has an ORFS config but has not been run through the flow.
