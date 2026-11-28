#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Self-contained unit tests for BBE32EP + BBX VM, native `libbbe32_disasm`, `bbe32dis`, and `bbe32_ir.py`.

Runs completely without NXP RSDK files.
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from s32r import Bbe32Vm, Program, UnimplementedOpcodeError, f32_to_u32, u32_to_f32  # noqa: E402
from s32r.bbe32.disasm import disasm_buffer, disasm_one  # noqa: E402
from s32r.bbe32.ir import parse_instruction_line  # noqa: E402


def make_prog(lines: list[tuple[int, int, str]]) -> Program:
    p = Program()
    for pc, sz, text in lines:
        p.add_insn(parse_instruction_line(pc, sz, text))
    return p


def build_minimal_xtensa_elf32(text_va: int, text_bytes: bytes) -> bytes:
    """Build a valid minimal ELF32-LE Xtensa binary with one SHF_EXECINSTR .text section."""
    shstrtab = b"\x00.shstrtab\x00.text\x00"
    ehdr_sz = 52
    text_off = 64
    shstr_off = text_off + len(text_bytes)
    shoff = (shstr_off + len(shstrtab) + 3) & ~3

    # ELF32 header: e_type=ET_EXEC(2), e_machine=EM_XTENSA(94)
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01" + b"\x00" * 9,
        2, 94, 1, text_va, 0, shoff, 0, ehdr_sz, 0, 0, 40, 3, 1,
    )
    sh_null = struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    sh_shstr = struct.pack("<IIIIIIIIII", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sh_text = struct.pack("<IIIIIIIIII", 11, 1, 6, text_va, text_off, len(text_bytes), 0, 0, 4, 0)

    out = bytearray(shoff + 3 * 40)
    out[0:ehdr_sz] = ehdr
    out[text_off : text_off + len(text_bytes)] = text_bytes
    out[shstr_off : shstr_off + len(shstrtab)] = shstrtab
    out[shoff : shoff + 40] = sh_null
    out[shoff + 40 : shoff + 80] = sh_shstr
    out[shoff + 80 : shoff + 120] = sh_text
    return bytes(out)


class TestBbe32CoreIsa(unittest.TestCase):
    def test_flix_parallel_swap_hazard(self):
        """FLIX bundle `{ mov.n a2, a3; mov.n a3, a2 }` must swap atomically using pre-bundle state."""
        vm = Bbe32Vm()
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 6, "{ mov.n a2, a3; mov.n a3, a2 }"),
            (0x24140009, 3, "add a2, a2, a2"),
            (0x2414000C, 3, "add a2, a2, a3"),
            (0x2414000F, 2, "retw.n"),
        ]))
        res = vm.call(0x24140000, [10, 7])
        self.assertEqual(res.ret_a2, 24)

    def test_flix_branch_with_sibling_commit(self):
        """In `{ beqz.w15 a2, target; bbe_movvint16 v1, 7 }`, sibling v1 write MUST still commit."""
        vm = Bbe32Vm()
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 12, "{ beqz.w15 a2, 0x24140012; nop; nop; bbe_movvint16 v1, 7 }"),
            (0x2414000F, 3, "bbe_movvint16 v1, 99"),
            (0x24140012, 3, "bbe_movav16 a2, v1"),
            (0x24140015, 2, "retw.n"),
        ]))
        self.assertEqual(vm.call(0x24140000, [0]).ret_a2, 7)
        self.assertEqual(vm.call(0x24140000, [1]).ret_a2, 99)

    def test_windowed_nested_call8_and_stack_args(self):
        """Deep call8 nesting (>4 windows = >32 physical regs) + 8-arg stack passing."""
        vm = Bbe32Vm()
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 3, "bnez a2, 0x2414000B"),
            (0x24140006, 3, "movi a2, 1"),
            (0x24140009, 2, "retw.n"),
            (0x2414000B, 3, "addi a10, a2, -1"),
            (0x2414000E, 3, "call8 0x24140000"),
            (0x24140011, 3, "mull a2, a2, a10"),
            (0x24140014, 2, "retw.n"),
        ]))
        self.assertEqual(vm.call(0x24140000, [10]).ret_a2, math.factorial(10))

        vm.load_program(make_prog([
            (0x24140100, 3, "entry a1, 32"),
            (0x24140103, 3, "add a2, a2, a3"),
            (0x24140106, 3, "add a2, a2, a4"),
            (0x24140109, 3, "add a2, a2, a5"),
            (0x2414010C, 3, "add a2, a2, a6"),
            (0x2414010F, 3, "add a2, a2, a7"),
            (0x24140112, 3, "l32i a8, a1, 32"),
            (0x24140115, 3, "l32i a9, a1, 36"),
            (0x24140118, 3, "add a2, a2, a8"),
            (0x2414011B, 3, "add a2, a2, a9"),
            (0x2414011E, 2, "retw.n"),
        ]))
        self.assertEqual(vm.call(0x24140100, [1, 2, 3, 4, 5, 6, 7, 8]).ret_a2, 36)

    def test_zero_overhead_loop(self):
        """Zero-overhead loop sums 1..N and handles loopnez N=0 skip."""
        vm = Bbe32Vm()
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 3, "movi a3, 0"),
            (0x24140006, 3, "movi a4, 1"),
            (0x24140009, 3, "loopnez a2, 0x24140012"),
            (0x2414000C, 3, "add a3, a3, a4"),
            (0x2414000F, 3, "addi a4, a4, 1"),
            (0x24140012, 2, "mov.n a2, a3"),
            (0x24140014, 2, "retw.n"),
        ]))
        self.assertEqual(vm.call(0x24140000, [0]).ret_a2, 0)
        self.assertEqual(vm.call(0x24140000, [1]).ret_a2, 1)
        self.assertEqual(vm.call(0x24140000, [100]).ret_a2, 5050)

    def test_unimplemented_opcode_traps_strictly(self):
        vm = Bbe32Vm()
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 3, "bogus_fake_op a2, a3"),
        ]))
        with self.assertRaises(UnimplementedOpcodeError):
            vm.call(0x24140000, [1, 2])


class TestBbe32VfpuAndBbx(unittest.TestCase):
    def test_vfpu_vector_add_and_snapshot_restore(self):
        vm = Bbe32Vm()
        vm.mem.map_ram(0x24100000, 0x1000)
        a_vals = [float(i + 1) * 1.5 for i in range(8)]
        b_vals = [float(i) * -0.5 + 2.0 for i in range(8)]
        vm.mem.write_bytes(0x24100000, struct.pack("<8f", *a_vals))
        vm.mem.write_bytes(0x24100040, struct.pack("<8f", *b_vals))
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 3, "bbe_lvnx16_i v0, a3, 0"),
            (0x24140006, 3, "bbe_lvnx16_i v1, a4, 0"),
            (0x24140009, 3, "bbe_addn_2xf32 v2, v0, v1"),
            (0x2414000C, 3, "bbe_svnx16_i v2, a2, 0"),
            (0x2414000F, 2, "retw.n"),
        ]))
        snap = vm.snapshot()
        vm.call(0x24140000, [0x24100080, 0x24100000, 0x24100040])
        got = list(struct.unpack("<8f", vm.mem.read_bytes(0x24100080, 32)))
        for g, x, y in zip(got, a_vals, b_vals):
            self.assertAlmostEqual(g, x + y, places=5)
        self.assertEqual(u32_to_f32(f32_to_u32(3.25)), 3.25)

        vm.restore(snap)
        self.assertEqual(vm.mem.read_bytes(0x24100080, 32), b"\x00" * 32)

    def test_bbx_oram_load_min_store(self):
        vm = Bbe32Vm()
        vm.state.oram[(0, 0)] = bytearray(struct.pack("<16H", *range(100, 116)))
        vm.state.oram[(1, 0)] = bytearray(struct.pack("<16H", *[108] * 16))
        vm.state.vb[0] = 0xFFFF
        vm.load_program(make_prog([
            (0x24140000, 3, "entry a1, 32"),
            (0x24140003, 3, "bbx_initopbr a4, a2"),
            (0x24140006, 3, "movi a3, 0"),
            (0x24140009, 3, "bbx_lob0nx16_i v0, a3, 0"),
            (0x2414000C, 3, "bbx_lob1nx16_i v1, a3, 0"),
            (0x2414000F, 3, "bbe_minunx16 v2, v0, v1"),
            (0x24140012, 3, "bbx_sob0nx16_i v2, a3, vb0, 0"),
            (0x24140015, 2, "retw.n"),
        ]))
        vm.call(0x24140000, [0x00020100])
        got = list(struct.unpack("<16H", vm.state.oram[(2, 0)]))
        self.assertEqual(got, [min(100 + i, 108) for i in range(16)])


class TestBbe32NativeDisasmAndTools(unittest.TestCase):
    # Real Xtensa machine code:
    #   entry a1, 32       -> 36 41 00
    #   add.n a2, a2, a3   -> 3a 22
    #   add.n a2, a2, a4   -> 4a 22
    #   retw.n             -> 1d f0
    CODE_VA = 0x24140000
    CODE_BYTES = bytes.fromhex("36 41 00 3a 22 4a 22 1d f0")

    def test_native_libbbe32_disasm_and_live_vm_exec(self):
        rows = disasm_buffer(self.CODE_BYTES, self.CODE_VA)
        self.assertEqual([r[2] for r in rows], ["entry\ta1, 32", "add.n\ta2, a2, a3", "add.n\ta2, a2, a4", "retw.n"])
        self.assertTrue(all(r[3] for r in rows))

        # Execute directly from raw binary bytes on native C11 libbbe32.so and diff vs Python backend
        vm_c = Bbe32Vm(backend="c")
        self.assertEqual(vm_c.backend, "c")
        vm_c.load_binary(self.CODE_VA, self.CODE_BYTES)
        snap = vm_c.snapshot()
        res_c = vm_c.call(self.CODE_VA, [10, 20, 12])
        self.assertEqual(res_c.ret_a2, 42)
        self.assertGreaterEqual(vm_c.stats()["steps"], 4)
        vm_c.restore(snap)
        self.assertEqual(vm_c.state.steps, 0)
        vm_c.close()

        vm_py = Bbe32Vm(backend="py")
        self.assertEqual(vm_py.backend, "py")
        vm_py.load_binary(self.CODE_VA, self.CODE_BYTES)
        res_py = vm_py.call(self.CODE_VA, [10, 20, 12])
        self.assertEqual((res_c.ret_a2, res_c.steps), (res_py.ret_a2, res_py.steps))

        # Single-instruction decode sanity
        sz, text, valid, nslots = disasm_one(self.CODE_VA, self.CODE_BYTES, 0)
        self.assertEqual((sz, valid, nslots), (3, True, 1))
        self.assertIn("entry", text)

    def test_debug_apis_watch_writes_set_trace_and_disasm_at(self):
        """Parity with C6xVm/Spt35Vm: watch_writes, set_trace, disasm_at."""
        vm = Bbe32Vm()
        vm.mem.map_ram(0x24100000, 0x1000)
        vm.load_binary(self.CODE_VA, self.CODE_BYTES)
        # disasm_at works before execution (from raw bytes) and on pre-loaded IR
        self.assertIn("entry", vm.disasm_at(self.CODE_VA))
        self.assertIn("add.n", vm.disasm_at(self.CODE_VA + 3))

        traced: list[int] = []
        vm.set_trace(lambda _v, pc: traced.append(pc))
        res = vm.call(self.CODE_VA, [10, 20, 12])
        self.assertEqual(res.ret_a2, 42)
        self.assertEqual(traced, [self.CODE_VA, self.CODE_VA + 3, self.CODE_VA + 5, self.CODE_VA + 7])
        vm.set_trace(None)

        watched: list[tuple[int, int]] = []
        vm.watch_writes(0x24100100, 0x24100107, lambda addr, sz: watched.append((addr, sz)))
        vm.load_program(make_prog([
            (0x24141000, 3, "entry a1, 32"),
            (0x24141003, 3, "s32i a3, a2, 0"),
            (0x24141006, 3, "s32i a3, a2, 16"),
            (0x24141009, 2, "retw.n"),
        ]))
        vm.call(0x24141000, [0x24100100, 0x12345678])
        self.assertEqual(watched, [(0x24100100, 4)])
        self.assertEqual(vm.disasm_at(0x24141003), "s32i a3, a2, 0")

    def test_elf_loader_bbe32dis_cli_and_bbe32_ir(self):
        elf_bytes = build_minimal_xtensa_elf32(self.CODE_VA, self.CODE_BYTES)
        build_dir = Path(os.environ.get("S32R_BUILD", REPO_ROOT / "build"))
        dis_bin = build_dir / "bbe32dis"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            elf_path = td_path / "mini.elf"
            elf_path.write_bytes(elf_bytes)

            # 1) Bbe32Vm.load_elf() executes in-process
            vm = Bbe32Vm()
            vm.load_elf(elf_path)
            self.assertEqual(vm.call(self.CODE_VA, [5, 7, 30]).ret_a2, 42)

            # 2) Native C11 CLI `bbe32dis --stats`
            res = subprocess.run([str(dis_bin), "--stats", str(elf_path)], capture_output=True, text=True, check=True)
            self.assertIn("total=4 valid=4 invalid=0", res.stdout)

            # 3) `tools/bbe32_ir.py` TSV generator -> reload via `Bbe32Vm.load_tsv()`
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "bbe32_ir.py"), str(elf_path), "-o", str(td_path)],
                capture_output=True, text=True, check=True,
            )
            tsv_path = td_path / "bbe32_ir.tsv"
            self.assertTrue(tsv_path.exists())
            vm2 = Bbe32Vm()
            vm2.load_tsv(tsv_path, elf_path=elf_path)
            self.assertEqual(vm2.call(self.CODE_VA, [1, 2, 3]).ret_a2, 6)

    def test_ccount_setter_and_hook_pc_injection_c_vs_py(self):
        """Verify ccount setter (32-bit wraparound) and hook_pc dynamic injection match across C and Py."""
        # entry a1, 32 (3B) ; rsr.ccount a2 (3B) ; retw.n (2B)
        code = bytes.fromhex("36 41 00 20 ea 03 1d f0")
        va = 0x24140000
        results = {}
        for backend in ("c", "py"):
            vm = Bbe32Vm(backend=backend)
            vm.load_binary(va, code)
            vm.state.ccount = 0xFFFFFFFF
            self.assertEqual(vm.state.ccount, 0xFFFFFFFF)
            res_wrap = vm.call(va, [])
            end_cc_wrap = vm.state.ccount

            # Hook rsr.ccount at va+3, inject simulated tick and return False to execute rsr.ccount
            sim_ticks = iter([0xCAFE0001, 0x00000042])
            vm.hook_pc(va + 3, lambda v: (setattr(v.state, "ccount", next(sim_ticks)), False)[1])
            res_inj1 = vm.call(va, [])
            res_inj2 = vm.call(va, [])
            vm.close()
            results[backend] = (res_wrap.ret_a2, end_cc_wrap, res_inj1.ret_a2, res_inj2.ret_a2)

        self.assertEqual(results["c"], (0, 2, 0xCAFE0001, 0x00000042))
        self.assertEqual(results["c"], results["py"])

    def test_crlu_wreg_proxies_and_watch_crlu_c_vs_py(self):
        """Verify state.crlu, state.spt_wregs, and vm.watch_crlu behave identically across C and Py."""
        # +0x00: entry a1, 32
        # +0x03: { bbx_scrlu a2, a3; nop }
        # +0x09: { bbx_lcrlu a4, a3; nop }
        # +0x0F: { bbx_llu0nx24_i lvec0, a2, 0; nop }
        # +0x15: { bbx_slu0nx24_i lvec0, a3, vb0, 0; nop }
        # +0x1B: mov.n a2, a4
        # +0x1D: retw.n
        code = bytes.fromhex(
            "36 41 00 "
            "2f 33 24 e0 61 7c "
            "2f 34 05 e0 61 7c "
            "2f 00 24 e0 51 fc "
            "2f 00 05 80 31 fc "
            "2d 04 "
            "1d f0"
        )
        va = 0x24140200
        outcomes = {}
        for backend in ("c", "py"):
            vm = Bbe32Vm(backend=backend)
            vm.load_binary(va, code)

            events: list[tuple[int, int, int, int]] = []

            def _on_crlu(reg_id: int, val: int, _vm=vm) -> None:
                events.append((reg_id, val, _vm.state.pc, _vm.state.crlu[reg_id]))
                # Host write inside callback must NOT re-trigger watch_crlu
                _vm.state.crlu[0x80] = (val + 1) & 0xFFFFFFFF

            vm.watch_crlu(_on_crlu)

            # Host writes must NOT fire watch_crlu
            vm.state.crlu[0x10] = 0x12345678
            self.assertEqual(events, [])
            self.assertIn(0x10, vm.state.crlu)
            self.assertNotIn(0x11, vm.state.crlu)
            with self.assertRaises(KeyError):
                _ = vm.state.crlu[0x11]
            self.assertEqual(vm.state.crlu.get(0x11, 99), 99)

            w7 = [7] + [-i for i in range(1, 16)]
            vm.state.spt_wregs[7] = w7
            self.assertIn(7, vm.state.spt_wregs)
            self.assertNotIn(8, vm.state.spt_wregs)
            with self.assertRaises(KeyError):
                _ = vm.state.spt_wregs[8]
            vm.state.vb[0] = 0xFFFF

            snap = vm.snapshot()
            res = vm.call(va, [7, 9])
            self.assertEqual(res.ret_a2, 7)
            self.assertEqual(events, [(9, 7, va + 3, 7)])
            self.assertEqual(dict(vm.state.crlu), {0x10: 0x12345678, 9: 7, 0x80: 8})
            self.assertEqual(dict(vm.state.spt_wregs), {7: w7, 9: w7})

            # Clearing callback stops further events
            vm.watch_crlu(None)
            vm.call(va, [7, 11])
            self.assertEqual(len(events), 1)
            self.assertEqual(vm.state.crlu[11], 7)
            self.assertIn(11, vm.state.spt_wregs)

            # Snapshot restore rolls back C/Py crlu & spt_wregs cleanly
            vm.restore(snap)
            self.assertEqual(dict(vm.state.crlu), {0x10: 0x12345678})
            self.assertEqual(dict(vm.state.spt_wregs), {7: w7})

            # Deletion & clear parity
            del vm.state.crlu[0x10]
            self.assertEqual(len(vm.state.crlu), 0)
            vm.state.spt_wregs.clear()
            self.assertEqual(len(vm.state.spt_wregs), 0)

            outcomes[backend] = (res.ret_a2, events)
            vm.close()

        self.assertEqual(outcomes["c"], outcomes["py"])

        # Auto-backend switch from C -> Py preserves crlu, spt_wregs, and watch_crlu
        vm_auto = Bbe32Vm(backend="auto")
        self.assertEqual(vm_auto.backend, "c")
        vm_auto.state.crlu[0x20] = 0xABCD
        vm_auto.state.spt_wregs[3] = [3] + [0] * 15
        seen: list[tuple[int, int]] = []
        vm_auto.watch_crlu(lambda r, v: seen.append((r, v)))
        vm_auto.load_program(make_prog([
            (0x24140300, 3, "entry a1, 32"),
            (0x24140303, 6, "{ bbx_scrlu a2, a3; nop }"),
            (0x24140309, 2, "retw.n"),
        ]))
        self.assertEqual(vm_auto.backend, "py")
        self.assertEqual(vm_auto.state.crlu[0x20], 0xABCD)
        self.assertEqual(vm_auto.state.spt_wregs[3], [3] + [0] * 15)
        vm_auto.call(0x24140300, [0x55, 0x21])
        self.assertEqual(seen, [(0x21, 0x55)])
        self.assertEqual(vm_auto.state.crlu[0x21], 0x55)


if __name__ == "__main__":
    unittest.main(verbosity=2)
