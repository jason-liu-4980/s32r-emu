#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Self-contained Python unit & VM tests for SPT 3.5 (assembler, C11 VM, spt35dis).

Runs completely without NXP RSDK files.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from s32r import Spt35Stop, Spt35Vm, assemble_pspt  # noqa: E402


class TestSpt35Vm(unittest.TestCase):
    def test_scalar_loop_branch_and_cmp(self):
        src = """
            .set COUNT, 10
            set #0, WR_1
            set #1, WR_2
            loop #(COUNT)
                add .noshift .mod24 WR_1, WR_2, WR_1
            next
            cmp WR_1, #10, WR_3
            jump .bit0, WR_3, ok_lbl
            set #0xDEAD, WR_4
            stop
        ok_lbl:
            set #0xCAFE, WR_4
            stop
        """
        with Spt35Vm() as vm:
            vm.load_pspt(src, base_va=0x2000)
            stop, steps = vm.run(0x2000)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(vm.get_wr(1), 10)
            self.assertEqual(vm.get_wr(4), 0xCAFE)
            self.assertGreater(steps, 10)

    def test_synthetic_64pt_dual_real_rfft_and_vmt_ncc_hist_maxs(self):
        """End-to-end synthetic radar micro-pipeline assembled from .pspt text."""
        src = """
            .set N, 64
            .set HALF, 32
            /* Pack real ch0 (OR_0_0_0) + ch1 (OR_0_8_0) into complex OR_1_0_0 */
            copy.simple N, OR_0_0_0, OR_1_0_0, 1, 1
            copy.partial_r2i .keep_orig, N, OR_0_8_0, OR_1_0_0, 1, 1
            /* 64-pt DIT FFT: 3x rdx4 + opsplit */
            rdx4 .cmplx .no_win .qext .noovs .round0 .shift8, N, OR_1_0_0, OR_2_0_0, 1, 1, TR_0_0_0, .mod0, 1
            rdx4 .cmplx .no_win .qext .noovs .round1 .nosft,  N, OR_2_0_0, OR_1_0_0, 1, 1, TR_0_0_0, .mod0, 1
            rdx4 .cmplx .no_win .qext .noovs .round2 .nosft,  N, OR_1_0_0, OR_2_0_0, 1, 1, TR_0_0_0, .mod0, 1
            rdx2 .cmplx .opsplit .noqext .noovs .round3 .nosft, N, OR_2_0_0, OR_1_0_0, 1, 1, TR_0_0_0
            /* Magnitude + Log2 (u6.8) + 64-bin hist + Global Max on ch0 (32 bins) */
            vmt.no_sq2s2 .cmplx .rst_sum .in_48 .op_off .mag_sq2s1 .no_sq2s3, HALF, OR_1_0_0, OR_2_0_0, 1, 1
            vmt.sq1 .real .in_24real .op_off, HALF, OR_2_0_0, OR_3_0_0, 1, 1
            hist .log2 .no_preproc .read_store .64bins .no_pack_real .24bits, HALF, OR_3_0_0, OR_4_0_0, 1, 1, 0
            maxs.gm .log2 .no_preproc .in_24real, HALF, OR_3_0_0, WR_10, 1, 1
            stop
        """
        with Spt35Vm() as vm:
            # Load 64-pt octant twiddles (k=1..8 repeated 8x) into TR_0_0_0
            for k in range(1, 9):
                ang = -2.0 * np.pi * k / 64.0
                wr = int(round(32768.0 * np.cos(ang)))
                wi = int(round(32768.0 * np.sin(ang)))
                vm.tram_re[(k - 1) * 8 : k * 8] = wr
                vm.tram_im[(k - 1) * 8 : k * 8] = wi

            # Inject pure cosine at bin 5 into ch0 (OR_0_0_0) and bin 11 into ch1 (OR_0_8_0)
            n = np.arange(64, dtype=np.float64)
            vm.oram_re[0:64] = np.round(12000.0 * np.cos(2.0 * np.pi * 5.0 * n / 64.0)).astype(np.int32)
            vm.oram_re[64:128] = np.round(10000.0 * np.cos(2.0 * np.pi * 11.0 * n / 64.0)).astype(np.int32)

            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)

            # Verify ch0 peak at bin 5 via maxs.gm in WR_10 (im24=idx, re24=val)
            w10 = vm.get_wr(10)
            max_idx = (w10 >> 24) & 0xFFFFFF
            max_val = w10 & 0xFFFFFF
            self.assertEqual(max_idx, 5)
            self.assertGreater(max_val, 20 << 8)

            # Verify ch1 peak at bin 11 (OR_1_0_0 + 32..63 -> indices 0x1000 + 32..63)
            ch1_re = vm.oram_re[0x1000 + 32 : 0x1000 + 64].astype(np.float64)
            ch1_im = vm.oram_im[0x1000 + 32 : 0x1000 + 64].astype(np.float64)
            self.assertEqual(int(np.argmax(ch1_re**2 + ch1_im**2)), 11)

            # Verify histogram total count == 32
            hist_cells = vm.oram_re[0x4000 : 0x4000 + 32] + vm.oram_im[0x4000 : 0x4000 + 32]
            self.assertEqual(int(np.sum(hist_cells)), 32)

    def test_repeat_pdma_watchpoint_events_and_cp4q_fmtb(self):
        src = """
            .set SYS, 0x33C00000
            /* Transfer 16 complex samples SysRAM -> OR_0_0_0 via 2x repeat of 4 beats */
            repeat 2, 8, 32, 0, 0
            pdma .signext .16cmplx .sysram2opram .sync, 4, SYS, OR_0_0_0, 0, 1, 0, 1
            /* Compress 16 complex cells via CP4Q_FMTB to SYS+0x100, then decompress to OR_1_0_0 */
            pdma .signext .cp4q_fmtb .opram2sysram .sync, 16, SYS + 0x100, OR_0_0_0, 0, 1, 0, 1
            pdma .signext .cp4q_fmtb .sysram2opram .sync, 2,  SYS + 0x100, OR_1_0_0, 0, 1, 0, 1
            evt.cpu .high 3
            dsp #0x123456
            stop
        """
        watched: list[tuple[int, int]] = []
        with Spt35Vm(sysram_be=False) as vm:
            # Write 16 complex int16 (im, re) pairs in LE
            vals = np.arange(1, 33, dtype=np.int16) * 100
            vm.bus.write(0x33C00000, vals.tobytes())
            vm.watch_writes(0x33C00100, 0x33C0010F, lambda a, sz: watched.append((a, sz)))

            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(len(watched), 2)
            self.assertEqual(vm.events, [(1, 1, 3)])
            self.assertEqual(vm.dsp_calls, [0x123456])

            # Check uncompressed load into OR_0_0_0 (cell k has im=vals[2k], re=vals[2k+1])
            for k in range(16):
                self.assertEqual(int(vm.oram_im[k]), int(vals[2 * k]))
                self.assertEqual(int(vm.oram_re[k]), int(vals[2 * k + 1]))
            # Check CP4Q_FMTB round-trip accuracy in OR_1_0_0
            err_re = np.max(np.abs(vm.oram_re[0x1000 : 0x1010] - vm.oram_re[0:16]))
            self.assertLessEqual(int(err_re), 512)

            # Verify sideband CP4Q_FMTB block exponents exported via single and batch APIs
            e0 = vm.get_fmtb_exp(0x33C00100)
            e1 = vm.get_fmtb_exp(0x33C00108)
            self.assertGreater(e0, 0)
            self.assertGreaterEqual(e1, e0)
            self.assertEqual(vm.get_fmtb_exps(0x33C00100, 2, stride=8), bytes([e0, e1]))
            self.assertEqual(vm.get_fmtb_exp(0x33C00110), 0)

    def test_fmtb_exp_batch_rehash_and_snapshot(self):
        n_beats = 6000
        base = 0x33C20000
        expected = bytes(((i * 5 + 1) % 21) for i in range(n_beats))
        with Spt35Vm() as vm:
            vm.set_fmtb_exps(base, expected, stride=8)
            self.assertEqual(vm.get_fmtb_exps(base, n_beats, stride=8), expected)
            self.assertEqual(vm.get_fmtb_exp(base + 123 * 8), expected[123])

            snap = vm.save()
            vm.clear_fmtb_exp()
            self.assertEqual(vm.get_fmtb_exps(base, 16, stride=8), b"\x00" * 16)

            # Seed one beat manually and run PDMA decompress to confirm set_fmtb_exp feeds PDMA
            vm.bus.write(base, bytes([0x12] * 8))  # lo=+2, hi=+1 for all 8 cells
            vm.set_fmtb_exp(base, 5)
            vm.load_pspt(
                f"pdma .signext .cp4q_fmtb .sysram2opram .sync, 1, 0x{base:X}, OR_0_0_0, 0, 1, 0, 1\nstop\n",
                base_va=0x0,
            )
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertTrue(np.all(vm.oram_re[0:8] == (2 << 5)))
            self.assertTrue(np.all(vm.oram_im[0:8] == (1 << 5)))

            # Restore snapshot and confirm all 6000 exponents come back identically
            vm.load(snap)
            self.assertEqual(vm.get_fmtb_exps(base, n_beats, stride=8), expected)

    def test_spt35dis_cli_stats(self):
        code, _ = assemble_pspt("set #42, WR_1\nadd .noshift .mod24 WR_1, #1, WR_2\nstop\n")
        build_dir = Path(os.environ.get("S32R_BUILD", REPO_ROOT / "build"))
        dis_bin = build_dir / "spt35dis"
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(code)
            tmp = Path(tf.name)
        try:
            res = subprocess.run([str(dis_bin), "--stats", str(tmp)], capture_output=True, text=True, check=True)
            self.assertIn("total=3 valid=3 invalid=0", res.stdout)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
