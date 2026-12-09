"""Lockstep ISS co-simulation of the whole Vortex-V SoC on the MacroMind macro variant.

Upstream's co-sim (verif/core/harness.py: cosim_lockstep) drives a bare core with a
Python memory. Here the core runs inside vortex_soc and fetches, loads and stores
through designs/vortexv/rtl/vortex_ram.sv and the 16 OpenRAM macro models, so the
macro path is what is under test. Only the program runner is swapped: each program
is written into both macro mirrors over VPI, the SoC is reset, the core's debug
retire ports (left open by the SoC) are sampled, and upstream's cosim_lockstep
compares every retire with upstream's ISS. At the end the data region is compared
with the ISS byte for byte, and the fetch and data mirrors must hold identical words.

Env: VV_SEEDS (e.g. 0-24), VV_MIX (default | xm), VV_ITEMS (default 180).
"""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer, FallingEdge

import harness
from rvasm import DATA_BASE, DATA_SIZE, MASK64, RESET_PC, TOHOST_ADDR, Asm
from rvgen import MIXES, RandomProgram, parse_seeds

M_DEPTH = 256


def _banks(dut):
    ram = dut.u_ram.g_macro
    n = 0
    while True:
        try:
            ram.g_bank[n]
        except (IndexError, AttributeError, KeyError):
            break
        n += 1
    return [ram.g_bank[b] for b in range(n)]


def _image(words, data):
    """64-bit word image of the RAM (the same bytes upstream's harness serves)."""
    mem = harness._load_program(words, data=data)
    img = {}
    for a, v in mem.items():
        w = (a - RESET_PC) >> 3
        img[w] = img.get(w, 0) | (v << (8 * (a & 7)))
    return img


def _write_image(banks, img):
    for b, bank in enumerate(banks):
        for i in range(M_DEPTH):
            v = img.get(b * M_DEPTH + i, 0)
            bank.u_fetch.mem[i].value = v
            bank.u_data.mem[i].value = v


def _read_back(dut, banks):
    """RAM bytes from the data mirror; asserts the fetch mirror holds the same words."""
    mem = {}
    for b, bank in enumerate(banks):
        for i in range(M_DEPTH):
            d = int(bank.u_data.mem[i].value)
            f = int(bank.u_fetch.mem[i].value)
            addr = RESET_PC + 8 * (b * M_DEPTH + i)
            assert d == f, f"mirrors differ at {addr:#x}: data={d:#018x} fetch={f:#018x}"
            for k in range(8):
                mem[addr + k] = (d >> (8 * k)) & 0xFF
    return mem


def make_runner(dut):
    banks = _banks(dut)
    core = dut.g_ooo.u_core
    assert banks, "no macro banks: is this the macro variant?"

    async def run_program_soc(dut_, words, max_cycles=2000, debug=False, data=None):
        clk = cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        dut.rst_n.value = 0
        dut.cap_in.value = 0
        await RisingEdge(dut.clk)
        _write_image(banks, _image(words, data))
        for _ in range(3):
            await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.rst_n.value = 1
        state = {"tohost": None, "irqs": [], "mlstat_sat": 0, "cycles": 0}
        retires = []
        done_seen = False
        for cyc in range(max_cycles):
            await RisingEdge(dut.clk)
            await Timer(1, unit="ns")
            state["cycles"] = cyc + 1
            assert int(core.dbg_irq.value) == 0, "unexpected interrupt"
            rv = int(core.dbg_retire_valid.value)
            if rv:
                retires.append({"pc": int(core.dbg_retire_pc.value) & MASK64,
                                "wbv": int(core.dbg_wb_valid.value),
                                "rd": int(core.dbg_wb_rd.value),
                                "data": int(core.dbg_wb_data.value) & MASK64})
            state["mlstat_sat"] = int(core.dbg_mlstat_sat.value)
            if int(dut.done.value) and not done_seen:
                done_seen = True
                state["tohost"] = 1 if int(getattr(dut, "pass").value) else 0
            if done_seen and not rv and retires:
                break
        clk.kill()
        assert done_seen, f"no tohost store in {max_cycles} cycles"
        return retires, _read_back(dut, banks), state

    return run_program_soc


@cocotb.test()
async def soc_random_cosim(dut):
    """Random RV64IM + Xmlacc programs on the SoC (macro RAM), lockstep against the ISS."""
    harness.run_program = make_runner(dut)
    seeds = parse_seeds(os.environ.get("VV_SEEDS", "0-24"))
    mixname = os.environ.get("VV_MIX", "default")
    items = int(os.environ.get("VV_ITEMS", "180"))
    total = 0
    for seed in seeds:
        asm, data, _ = RandomProgram(seed, n_items=items, mix=MIXES[mixname]).build()
        retires, state, _ = await harness.cosim_lockstep(
            dut, f"{mixname}-seed{seed}", asm.assemble(), data=data, max_cycles=40_000,
            mem_check=(DATA_BASE, DATA_SIZE))
        total += len(retires)
    dut._log.info("SoC co-sim (%s): %d seeds, %d retired instructions matched the ISS; "
                  "data region and mirrors matched", mixname, len(seeds), total)


def bank_sweep_program(seed, n_bank, n_ops=100):
    """Directed program for the macro bank logic: back-to-back loads and stores of every
    size and offset that hop between all macro banks above the code (bank 0), so a
    wrong bank select, byte mask or offset shows up as a wrong register value.
    Returns (words, data, (check_base, check_bytes))."""
    rng = random.Random(seed)
    lo = RESET_PC + 8 * M_DEPTH                     # bank 1 .. n_bank-1
    span = 8 * M_DEPTH
    # one base register per bank, pointing 0x100 into it (clear of tohost at 0x8000_1000)
    regs = list(range(5, 5 + n_bank - 1))           # x5.. (bank b -> x(4+b))
    a = Asm()
    data = []
    for b in range(1, n_bank):
        base = RESET_PC + b * span + 0x100
        a.la(regs[b - 1], base)
        for i in range(32):
            data.append((base + 8 * i, 8, rng.getrandbits(64)))
    acc, t1, t2 = 28, 29, 30
    a.addi(acc, 0, 0)
    loads = [("ld", 8), ("lw", 4), ("lwu", 4), ("lh", 2), ("lhu", 2), ("lb", 1), ("lbu", 1)]
    stores = [("sd", 8), ("sw", 4), ("sh", 2), ("sb", 1)]
    for _ in range(n_ops):
        r = rng.choice(regs)
        if rng.random() < 0.35:
            op, n = rng.choice(stores)
            off = rng.randrange(0, 256 // n) * n
            a.addi(t2, acc, rng.randrange(-2048, 2048))
            getattr(a, op)(t2, r, off)
        else:
            op, n = rng.choice(loads)
            off = rng.randrange(0, 256 // n) * n
            getattr(a, op)(t1, r, off)
            a.xor_(acc, acc, t1)
            a.slli(t2, acc, 1)
            a.srli(acc, acc, 63)
            a.or_(acc, acc, t2)                     # rotate so order matters
    a.la(t1, TOHOST_ADDR)
    a.addi(t2, 0, 1)
    a.sw(t2, t1, 0)
    words = a.assemble()
    assert len(words) * 4 <= span, "bank sweep program overflows bank 0"
    return words, data, (lo, (n_bank - 1) * span)


@cocotb.test()
async def soc_bank_sweep(dut):
    """Directed bank-hopping loads/stores of every size, lockstep against the ISS."""
    harness.run_program = make_runner(dut)
    n_bank = len(_banks(dut))
    seeds = parse_seeds(os.environ.get("VV_SWEEP_SEEDS", "0-15"))
    total = 0
    for seed in seeds:
        words, data, check = bank_sweep_program(seed, n_bank)
        retires, _, _ = await harness.cosim_lockstep(dut, f"sweep{seed}", words, data=data,
                                                     max_cycles=40_000, mem_check=check)
        total += len(retires)
    dut._log.info("bank sweep: %d programs over %d banks, %d retires matched the ISS",
                  len(seeds), n_bank, total)


@cocotb.test()
async def soc_fetch_collisions_zero(dut):
    """No program above stores to a word in the same cycle it is fetched (see vortex_ram.sv)."""
    c = int(dut.u_ram.g_macro.sim_fetch_collisions.value)
    dut._log.info("same-cycle fetch/store collisions over the run: %d", c)
    assert c == 0
