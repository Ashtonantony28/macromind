# NanoXL accelerator macro variant (sky130hd)

The third real-RTL macro-placement benchmark for MacroMind, after tiny-gpu
([tinygpu-macro-variant.md](tinygpu-macro-variant.md)) and the SpikeMesh neurocore
([spikemesh-macro-variant.md](spikemesh-macro-variant.md)), and the most macro-dense one.
It hardens the user's transformer accelerator
([Ashtonantony28/nanoxl-accelerator](https://github.com/Ashtonantony28/nanoxl-accelerator),
`nanoxl_top`: systolic array, vector/SFU engine, two DMA engines, command processor) with
OpenROAD-flow-scripts on **sky130hd**, with all five on-chip buffers in **OpenRAM SRAM macros**.
NanoXL itself is not modified: upstream is cloned (gitignored) into `designs/nanoxl/upstream/` at the
commit in `designs/nanoxl/UPSTREAM_PIN` (`5daa52763be57af22f8bd42657a24e22487c095f`).

```bash
scripts/run_nanoxl.sh fetch                 # clone upstream at the pin
scripts/run_nanoxl.sh sim asic40 rb2        # upstream end-to-end bench on the variant (Verilator >= 5.036)
scripts/run_nanoxl.sh sim --full            # whole 4-layer model: 16-token prompt + 8 decode steps
scripts/run_nanoxl.sh sim --mutants         # each wrapper mutant must fail the bench
scripts/run_nanoxl.sh asic40 synth          # Yosys only (yosys-slang front end), ~36 min
pytest tests/test_nanoxl.py                 # fast checks;  pytest -m eda tests/test_nanoxl.py  for sim + netlist
python -m macromind.harness sweep --design sky130hd/nanoxl_asic40 --placer rtlmp --seeds 0 --stop-after grt --num-cores 4
```

## 1. The variant

Every NanoXL buffer (ABUF activations, WBUF weights, ACC accumulators, PBUF parameters, KVBUF KV
cache) is a `buf_spad` of `NB` line-interleaved `spad_bank`s, each a simple-dual-port memory of
16-byte lines with byte enables and a registered read. `sky130_sram_1rw1r_128x256_8` (128-bit word =
one NanoXL line, 256 words, byte write mask, 1141.72 x 632.475 um, 4 KiB) fits a bank exactly:
port 0 (RW) writes, port 1 (R) reads.

| File | What it is |
|---|---|
| `rtl/spad_bank.sv` | Drop-in replacement for upstream `rtl/spad_bank.sv` (same name, parameters, ports, behaviour). A bank of `DEPTH` lines becomes `DEPTH/256` row banks of the macro (the read row bank is registered to pick `dout` a cycle later); `MACRO_W = 64` uses two 64x256 macros per row bank instead; anything that does not divide falls back to upstream's flop array. |
| `sim/sky130_sram_1rw1r_models.v` | Quiet behavioural models of the macros. Like the OpenRAM model, `dout` goes X after the clock edge and the data arrives after the falling edge, so a design that sampled it in the wrong cycle would fail. A same-address write and read in one cycle (undefined in the real macro) is a `$fatal`. |
| `sim/asic_top_cocotb.py`, `sim/run_sim.py` | Run **upstream's own** `tests/rtl/top_cocotb.py` on upstream RTL with the replacement bank. The only change is that the compiler's `HwConfig` gets the ASIC buffer sizes instead of the hard-coded KV260 ones. |
| `config.mk`, `configs.mk`, `constraint.sdc`, `files.f` | ORFS design (sky130hd, slang front end, 20 ns clock). `nanoxl_top` parameters go in as slang `-G` overrides (ORFS's `VERILOG_TOP_PARAMS` runs `chparam` after slang has elaborated, so it would not reach the buffers). |
| `pdn.tcl`, `post_pdn.tcl` | Platform PDN plus the macros' `vdd`/`gnd` pins on VDD/VSS; the post-PDN check fails the run if a li1-met3 power shape lands on a macro. |
| `make_abstract_lef.py` | Re-fractured macro LEF (section 3). |
| `macromind/harness/designs/sky130hd/nanoxl_asic40/config.mk` | Harness adapter (`--design sky130hd/nanoxl_asic40`). |

### Configuration `asic40`

ADR-006's KV260 build is N = 8, L = 4, VP = 4 with 1.47 MiB of URAM buffers. That much SRAM would be
~260 sky130 macros, so the ASIC keeps the datapath and shrinks the buffers to the smallest size the
compiler accepts for the tiny model: **5 buffers x 2048 lines (32 KiB) x 8 banks = 40 macros, 160 KiB**.
Smaller does not work: the on-chip KV cache of the tiny model needs 32 KiB of KVBUF even for one
layer. Four more knobs trim memories that would otherwise be flops: DMA bursts of 64 beats with a
two-burst load FIFO (`MAXB`/`LDF` 256/512 -> 64/128), and 2 LayerNorm and 2 GELU table slots (residency
caches; 16 and 4 upstream). Each of these is re-verified bit-exact below.

### Simulation (upstream bench, macro variant, Verilator 5.040)

| Run | Macros | Result |
|---|---|---|
| `asic40` smoke: 1-layer tiny W8A8, 2-token prefill + 1 decode step, on-chip KV (upstream `test_top_smoke`) | 40 | pass |
| `asic40 --full`: all 4 layers, the 16-token reference prompt + 8 greedy decode steps, KV in DDR (the 4-layer KV needs 128 KiB) | 40 | pass, tokens == `golden_ref.json` |
| `rb2`: 4096-line buffers, two macro row banks per bank | 80 | pass |
| `asic40_w64`: 64-bit macro columns | 80 | pass |

Pass means logits of every step, the final KV cache and the per-op saturation counters equal
`nanoxl.golden` bit for bit, and no macro ever saw a same-address read and write.
The full run takes 113.0k cycles per decoded token (4 layers, ctx 16-24), 0.98x upstream's cycle model.

Three mutants of the wrapper each fail the bench (`--mutants`): reading the row bank of the *current*
read address instead of the registered one (`rb2`), ignoring the byte write mask (`asic40`), and
writing every row bank regardless of the address (`rb2`).

## 2. Synthesis

Yosys 0.55 (yosys-slang), `asic40`, 20 ns clock: **616,232 cells, 39.34 mm2**, of which the 40 macros
are 28.88 mm2 and standard cells 10.46 mm2. About half of the standard cells are memories that stay in
flops (252 Kbit in 130 small arrays: the array accumulator 64 x 256 b, the DMA load FIFOs, LN parameter
banks, SFU lookup tables, ...; 199k `edfxtp` + 88k `mux4`). On the FPGA those are LUTRAM. Mapping the
largest of them onto macros too would be the next area step. Synthesis takes 36 min (ABC alone 20 min,
single-threaded).

Floorplan: die 9200 x 9200 um (core 9160 x 9160), 40 macros with a 40 um halo, place density 0.45.
A 7.8 mm die placed but global placement's RUDY congestion stayed above 1.6, so the die grew to
9.2 mm. Routability-driven global placement is off (each of its inflation rounds cost more than an
hour on 616k cells and did not converge); timing-driven stays on, because turning it off left 317
fanout buffers stacked in one spot that detailed placement could not legalise (DPL-0036). Global
route runs with `-allow_congestion` so that every placer reaches a comparable GRT result, and the
overflow is reported instead of failing the run.

## 3. Making the flow fit in 15 GB

The first floorplans were OOM-killed in `2_4_floorplan_pdn` (> 14 GB; the container has a 15 GB
memory cap that swap does not lift). The cause is the macro LEF, not the design size: the same
floorplan without the macros needs 2.9 GB, and pdngen with only one strap layer still blew up.
`sky130_sram_1rw1r_128x256_8.lef` lists 1.78 M OBS rectangles (GDS polygons fractured into tiny
pieces), and pdngen expands them per instance. `make_abstract_lef.py` keeps the header and pins byte
for byte and the exact union of the OBS on each layer (painted on the grid of the rectangles' own edge
coordinates, no snapping or gap closing, re-cut into maximal runs, and checked cell by cell with
`--check`): met1 981,942 -> 150,368, met2 777,892 -> 100,600, met3 23,406 -> 4,976 rectangles. PDN
then takes 2 min and 7.3 GB. `config.mk` generates the file on first use (gitignored). The same
file also makes every later stage lighter.

Flow jobs still have to run one at a time on this container (two in parallel were OOM-killed).

## 4. Placer comparison (global route)

RESULTS_PENDING

## 5. FPGA vs ASIC

FPGA_ASIC_PENDING

## 6. Caveats

* Global route only: no detailed route, DRC or signoff timing; WNS is the GRT-stage estimate.
* The ASIC has 160 KiB of on-chip buffers against the KV260 build's 1.47 MiB, so it runs the tiny
  model (and anything else that fits 32 KiB buffers); bigger models need the DDR KV mode and smaller
  tiles. Cycle counts per token are the same RTL as the FPGA build, so throughput scales with the clock.
* OpenRAM sky130 macro timing models are optimistic (0.4 ns clock-to-out) and the macros are not
  silicon-proven at this size; the macro power pins are connected only by abutment to the core grid's
  met4/met5 macro grids.
* sim-only configurations (`rb2`, `asic40_w64`) have not been through the flow.
