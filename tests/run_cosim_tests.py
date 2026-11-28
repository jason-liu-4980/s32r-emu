#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Self-contained dual-core Co-Simulation tests (`S32rSystem`: SPT 3.5 + BBE32EP on shared `S32rBus`).

Runs completely without NXP RSDK files.
"""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from s32r import Program, S32rSystem, Spt35Stop  # noqa: E402
from s32r.bbe32.ir import parse_instruction_line  # noqa: E402


def make_bbe_prog(lines: list[tuple[int, int, str]]) -> Program:
    p = Program()
    for pc, sz, text in lines:
        p.add_insn(parse_instruction_line(pc, sz, text))
    return p


class TestS32rCosim(unittest.TestCase):
    def test_live_oram_mmio_window_and_shared_sysram(self):
        """SPT ORAM and SysRAM are immediately coherent with BBE32 via `S32rBus`."""
        with S32rSystem(profile="s32r41") as sys_emu:
            oram_win = sys_emu.mem_map["oram_window"]
            sysram = sys_emu.mem_map["sysram_base"]

            # SPT writes ORAM cell 17 -> BBE32 reads (re, im) live from ORAM MMIO window
            sys_emu.spt.oram_re[17] = 123456
            sys_emu.spt.oram_im[17] = -65432
            re, im = struct.unpack("<ii", sys_emu.bbe.mem.read_bytes(oram_win + 17 * 8, 8))
            self.assertEqual((re, im), (123456, -65432))

            # BBE32 writes ORAM cell 25 via MMIO -> SPT sees exact 24-bit clamped value
            sys_emu.bbe.mem.write_bytes(oram_win + 25 * 8, struct.pack("<ii", -98765, 54321))
            self.assertEqual((int(sys_emu.spt.oram_re[25]), int(sys_emu.spt.oram_im[25])), (-98765, 54321))

            # Shared SysRAM coherence
            sys_emu.bus.write(sysram + 0x200, struct.pack("<I", 0xCAFEBABE))
            self.assertEqual(sys_emu.bbe.mem.read_u32(sysram + 0x200), 0xCAFEBABE)

    def test_spt_dsp_opcode_invokes_bbe32_roundtrip(self):
        """End-to-end round-trip: SPT PDMA -> `dsp #0x42` -> BBE32 reads SysRAM+ORAM & writes back -> SPT resumes."""
        with S32rSystem(profile="s32r41", sysram_be=False) as sys_emu:
            sysram = sys_emu.mem_map["sysram_base"]
            oram_win = sys_emu.mem_map["oram_window"]

            # Preload 4 complex int16 [im, re] samples in SysRAM at sysram+0x000
            # cell0=(re=100,im=10), cell1=(re=200,im=20), cell2=(re=300,im=30), cell3=(re=400,im=40)
            src_samples = np.array([10, 100, 20, 200, 30, 300, 40, 400], dtype=np.int16)
            sys_emu.bus.write(sysram, src_samples.tobytes())

            # BBE32 worker:
            #   a2 = ptr to SPT ORAM cell 0 (MMIO window)
            #   a3 = ptr to SysRAM output word (sysram + 0x100)
            #   a4 = ptr to SPT ORAM cell 0x1000 (OR_1_0_0)
            # Sums re of cells 0..3 from live SPT ORAM, writes sum to *a3 and *a4 (re), returns sum.
            bbe_entry = sys_emu.mem_map["bbe_iram"]
            sys_emu.bbe.load_program(make_bbe_prog([
                (bbe_entry + 0x00, 3, "entry a1, 32"),
                (bbe_entry + 0x03, 3, "l32i a5, a2, 0"),
                (bbe_entry + 0x06, 3, "l32i a6, a2, 8"),
                (bbe_entry + 0x09, 3, "l32i a7, a2, 16"),
                (bbe_entry + 0x0C, 3, "l32i a8, a2, 24"),
                (bbe_entry + 0x0F, 3, "add a5, a5, a6"),
                (bbe_entry + 0x12, 3, "add a7, a7, a8"),
                (bbe_entry + 0x15, 3, "add a2, a5, a7"),
                (bbe_entry + 0x18, 3, "s32i a2, a3, 0"),
                (bbe_entry + 0x1B, 3, "s32i a2, a4, 0"),
                (bbe_entry + 0x1E, 2, "retw.n"),
            ]))

            dsp_returns: list[tuple[int, int]] = []

            def on_dsp_cmd(emu: S32rSystem, cmd: int) -> None:
                res = emu.bbe.call(bbe_entry, [oram_win, sysram + 0x100, oram_win + 0x1000 * 8])
                dsp_returns.append((cmd, res.ret_a2))

            sys_emu.register_dsp_handler(0x42, on_dsp_cmd)

            # SPT microcode:
            # 1) PDMA 4 complex samples SysRAM -> OR_0_0_0 (2 beats of 64-bit)
            # 2) Trigger BBE32 via `dsp #0x42`
            # 3) After BBE32 returns, copy OR_1_0_0 -> OR_2_0_0 and transfer to SysRAM+0x200
            spt_src = f"""
                .set SYS_IN,  0x{sysram:08x}
                .set SYS_OUT, 0x{sysram + 0x200:08x}
                pdma .signext .16cmplx .sysram2opram .sync, 2, SYS_IN, OR_0_0_0, 0, 1, 0, 1
                dsp #0x42
                copy.simple 1, OR_1_0_0, OR_2_0_0, 1, 1
                pdma .signext .16cmplx .opram2sysram .sync, 1, SYS_OUT, OR_2_0_0, 0, 1, 0, 1
                set #0x777, WR_7
                stop
            """
            sys_emu.spt.load_pspt(spt_src, base_va=0x0)
            stop, _ = sys_emu.spt.run(0x0)

            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(dsp_returns, [(0x42, 1000)])
            self.assertEqual(sys_emu.spt.get_wr(7), 0x777)
            self.assertEqual(sys_emu.bus.read_u32(sysram + 0x100), 1000)
            self.assertEqual(int(sys_emu.spt.oram_re[0x2000]), 1000)
            # SPT wrote OR_2_0_0 back to SysRAM+0x200 as [im16, re16] LE
            out_im, out_re = struct.unpack("<hh", sys_emu.bus.read(sysram + 0x200, 4))
            self.assertEqual((out_im, out_re), (0, 1000))

    def test_native_c11_bbe32_binary_cosim_on_shared_bus(self):
        """Dual-core C11 co-sim: C11 libspt35 `dsp` triggers C11 libbbe32 raw binary on shared S32rBus."""
        # Real Xtensa machine code: entry a1,32; add.n a2,a2,a3; s32i.n a2,a4,0; retw.n
        #   36 41 00 | 3a 22 | 29 04 | 1d f0
        bbe_code = bytes([0x36, 0x41, 0x00, 0x3a, 0x22, 0x29, 0x04, 0x1d, 0xf0])
        with S32rSystem(profile="s32r41", sysram_be=False) as sys_emu:
            self.assertEqual(sys_emu.bbe.backend, "c")
            sysram = sys_emu.mem_map["sysram_base"]
            bbe_entry = sys_emu.mem_map["bbe_iram"]
            sys_emu.bbe.load_binary(bbe_entry, bbe_code)

            def on_dsp_cmd(emu: S32rSystem, _cmd: int) -> None:
                res = emu.bbe.call(bbe_entry, [123, 456, sysram + 0x300])
                self.assertEqual(res.ret_a2, 579)

            sys_emu.register_dsp_handler(0x7, on_dsp_cmd)
            sys_emu.spt.load_pspt("dsp #0x7\nstop\n", base_va=0x0)
            stop, _ = sys_emu.spt.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(sys_emu.bus.read_u32(sysram + 0x300), 579)


if __name__ == "__main__":
    unittest.main(verbosity=2)
