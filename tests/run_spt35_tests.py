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

    def test_cmp_10bit_flags_and_sel_3way(self):
        """Verify NXP silicon 10-bit CMP layout {EQ,LE,LT,GE,GT}x2 and 3-way SEL."""
        src = """
            /* Real: 5 vs 10 -> LT(bit2), LE(bit1); Imag: 20 vs 10 -> GT(bit9), GE(bit8) */
            set #0x000014000005, WR_1
            set #0x00000A00000A, WR_2
            cmp WR_1, WR_2, WR_3

            /* Equal both lanes: 7 vs 7 -> EQ(0,5), LE(1,6), GE(3,8) */
            set #0x000007000007, WR_4
            cmp WR_4, WR_4, WR_5

            /* 3-way SEL .re: s1=WR_10 (LT), s2=WR_11 (EQ), s3=WR_12 (GT) */
            set #0x111, WR_10
            set #0x222, WR_11
            set #0x333, WR_12
            sel .re WR_3, WR_10, WR_11, WR_12, WR_13
            sel .im WR_3, WR_10, WR_11, WR_12, WR_14
            sel .re WR_5, WR_10, WR_11, WR_12, WR_15

            /* Conditional jumps on bit2 (LT), bit4 (GT), bit9 (GT_im) */
            set #0, WR_20
            jump .bit2, WR_3, hit_lt
            stop
        hit_lt:
            add .noshift .mod24 WR_20, #1, WR_20
            jump .bit4, WR_3, bad_gt
            jump .bit9, WR_3, hit_im_gt
        bad_gt:
            set #0xDEAD, WR_20
            stop
        hit_im_gt:
            add .noshift .mod24 WR_20, #2, WR_20
            stop
        """
        with Spt35Vm() as vm:
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # bit1(LE)=2, bit2(LT)=4, bit8(GE_im)=256, bit9(GT_im)=512
            self.assertEqual(vm.get_wr(3), (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9))
            # EQ(0,5) | LE(1,6) | GE(3,8)
            self.assertEqual(vm.get_wr(5), (1 << 0) | (1 << 1) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 8))
            self.assertEqual(vm.get_wr(13), 0x111)  # re LT -> s1
            self.assertEqual(vm.get_wr(14), 0x333)  # im GT -> s3
            self.assertEqual(vm.get_wr(15), 0x222)  # re EQ -> s2
            self.assertEqual(vm.get_wr(20), 3)

    def test_copy_partial_keep_orig_vs_reset_values(self):
        """Verify NXP spt3.0-GM.adl bit111 polarity: 0=.keep_orig, 1=.reset_values."""
        src = """
            copy.partial_r2i .keep_orig,    4, OR_0_0_0, OR_1_0_0, 1, 1
            copy.partial_r2i .reset_values, 4, OR_0_0_0, OR_2_0_0, 1, 1
            stop
        """
        with Spt35Vm() as vm:
            vm.oram_re[0:4] = [10, 20, 30, 40]
            vm.oram_re[0x1000 : 0x1004] = [100, 200, 300, 400]
            vm.oram_re[0x2000 : 0x2004] = [100, 200, 300, 400]
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # .keep_orig preserves dst.re
            self.assertEqual(vm.oram_re[0x1000 : 0x1004].tolist(), [100, 200, 300, 400])
            self.assertEqual(vm.oram_im[0x1000 : 0x1004].tolist(), [10, 20, 30, 40])
            # .reset_values clears dst.re to 0
            self.assertEqual(vm.oram_re[0x2000 : 0x2004].tolist(), [0, 0, 0, 0])
            self.assertEqual(vm.oram_im[0x2000 : 0x2004].tolist(), [10, 20, 30, 40])

    def test_scp_direct_taps_and_n0_8192(self):
        """Verify direct 4-bit taps encoding (8 taps -> 8, not 9) and n==0 -> 8192."""
        src = """
            scp .real .coef_re .nosft 8, 16, OR_0_0_0, OR_1_0_0, 1, 1, TR_0_0_0
            scp .real .coef_re .nosft 8, 0,  OR_2_0_0, OR_4_0_0, 1, 1, TR_0_0_0
            stop
        """
        with Spt35Vm() as vm:
            vm.tram_re[0:8] = 0x4000  # 0.5 in Q15 -> sum(8 taps) * 0.5 / 8 = sum / 16
            vm.oram_re[0:8] = 160
            vm.oram_re[8:16] = 320
            vm.oram_re[0x2000 : 0x4000] = 32  # 8192 cells -> 1024 outputs
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(int(vm.oram_re[0x1000]), 80)
            self.assertEqual(int(vm.oram_re[0x1001]), 160)
            self.assertTrue(np.all(vm.oram_re[0x4000 : 0x4400] == 16))
            self.assertEqual(int(vm.oram_re[0x4400]), 0)

    def test_vmt_vec_shift_and_atan2(self):
        """Verify VMT s2=5 (per-element vector shift) and s2=6 (CORDIC atan2 Q20)."""
        src = """
            vmt.vec_shift_sq2s2 .cmplx .no_rst .in_48 .op_off .no_sq2s1 TR_0_0_0 .no_sq2s3, 4, OR_0_0_0, OR_1_0_0, 1, 1
            vmt.atan2_sq2s2     .cmplx .no_rst .in_48 .op_off .no_sq2s1 20       .no_sq2s3, 4, OR_2_0_0, OR_3_0_0, 1, 1
            stop
        """
        with Spt35Vm() as vm:
            vm.oram_re[0:4] = [100, 100, -100, 100]
            vm.oram_im[0:4] = [40, -40, 40, 0]
            vm.tram_re[0:4] = [2, -2, -1, 0]  # <<2, >>2, >>1, <<0
            vm.oram_re[0x2000 : 0x2004] = [1000, 0, -1000, 1000]
            vm.oram_im[0x2000 : 0x2004] = [1000, 1000, 0, -1000]
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(vm.oram_re[0x1000 : 0x1004].tolist(), [400, 25, -50, 100])
            self.assertEqual(vm.oram_im[0x1000 : 0x1004].tolist(), [160, -10, 20, 0])
            # atan2 Q20: +pi/4, +pi/2, +pi, -pi/4
            expected_rad = [np.pi / 4, np.pi / 2, np.pi, -np.pi / 4]
            for k, rad in enumerate(expected_rad):
                got = int(vm.oram_re[0x3000 + k])
                ref = int(round(rad * (1 << 20)))
                self.assertLessEqual(abs(got - ref), 2)
                self.assertEqual(int(vm.oram_im[0x3000 + k]), 0)

    def test_copy_n0_scat_gath_repeat_unsigned16_and_pdma_or_col_skip(self):
        """Verify COPY n==0->8192, 8-cell column scat_gath, unsigned 16-bit REPEAT, and PDMA OPRAM column skip."""
        src = """
            .set SYS, 0x33C50000
            /* COPY n==0 encodes 8192 cells (2 full banks: OR_0..OR_1 -> OR_2..OR_3) */
            copy.simple 0, OR_0_0_0, OR_2_0_0, 1, 1
            /* Unsigned 16-bit REPEAT (+0x800 = +2048 cells/iter, 2 iters: OR_0 -> OR_6) */
            repeat 2, 0x800, 0x800, 0, 0
            copy.simple 2048, OR_0_0_0, OR_6_0_0, 1, 1
            /* scat_gath: 3 columns (n=24) using delta table at TR_0_0_0 */
            copy.scat_gath 24, OR_0_0_0, OR_4_0_0, 0, 0, TR_0_0_0
            /* PDMA sys2or .16cmplx with o_cont=1 col, o_skip=1 col (writes cols 0 and 2 of OR_5) */
            pdma .signext .16cmplx .sysram2opram .sync, 8, SYS, OR_5_0_0, 1, 1, 0, 1
            stop
        """
        with Spt35Vm(sysram_be=False) as vm:
            vm.oram_re[0:8192] = np.arange(8192, dtype=np.int32)
            # Gather src cols [5, 2, 7] -> dst cols [0, 1, 3] via deltas im=[+5,-3,+5], re=[0,+1,+2]
            vm.tram_im[0:3] = [5, -3, 5]
            vm.tram_re[0:3] = [0, 1, 2]
            # 8 beats of .16cmplx = 16 complex samples = 2 columns of 8 cells
            raw = np.zeros(32, dtype=np.int16)
            for k in range(16):
                raw[2 * k] = -(k + 1)      # im
                raw[2 * k + 1] = 100 + k   # re
            vm.bus.write(0x33C50000, raw.tobytes())

            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # Unsigned 0x800 repeat copied 4096 cells to OR_6
            self.assertTrue(np.array_equal(vm.oram_re[0x6000 : 0x7000], np.arange(4096, dtype=np.int32)))
            # n==0 copied 8192 cells to OR_2..OR_3
            self.assertTrue(np.array_equal(vm.oram_re[0x2000 : 0x4000], np.arange(8192, dtype=np.int32)))
            # scat_gath moved 8-cell cols 5->0, 2->1, 7->3 of OR_4
            self.assertEqual(vm.oram_re[0x4000 : 0x4008].tolist(), list(range(40, 48)))
            self.assertEqual(vm.oram_re[0x4008 : 0x4010].tolist(), list(range(16, 24)))
            self.assertEqual(vm.oram_re[0x4010 : 0x4018].tolist(), [0] * 8)
            self.assertEqual(vm.oram_re[0x4018 : 0x4020].tolist(), list(range(56, 64)))
            # PDMA o_cont=1, o_skip=1 wrote col 0 (0x5000..0x5007) and col 2 (0x5010..0x5017), skipping col 1
            self.assertEqual(vm.oram_re[0x5000 : 0x5008].tolist(), list(range(100, 108)))
            self.assertEqual(vm.oram_re[0x5008 : 0x5010].tolist(), [0] * 8)
            self.assertEqual(vm.oram_re[0x5010 : 0x5018].tolist(), list(range(108, 116)))

    def test_thread_fork_join_inside_loop(self):
        """Verify sub-thread `thread N ... stop` rejoins main sequencer while main `stop` halts."""
        src = """
            set #0, WR_1
            set #0, WR_2
            loop #3
                thread 1
                    add .noshift .mod24 WR_1, #10, WR_1
                    stop
                thread 2
                    add .noshift .mod24 WR_2, #1, WR_2
                    cmp WR_2, #2, WR_3
                    jump .bit0, WR_3, t2_done
                    add .noshift .mod24 WR_2, #100, WR_2
                t2_done:
                    stop
                add .noshift .mod24 WR_1, #1, WR_1
            next
            stop
        """
        with Spt35Vm() as vm:
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # 3 iterations: WR_1 += (10+1)*3 = 33; WR_2: iter1 -> 1+100=101, iter2 -> 102+100=202, iter3 -> 203+100=303
            self.assertEqual(vm.get_wr(1), 33)
            self.assertEqual(vm.get_wr(2), 303)

    def test_repeat_maxs_gm_packs_consecutive_cells(self):
        """Verify REPEAT + MAXS.GM packs consecutive scalar outputs across slices
        for both a1=1 (RSDK) and a1=8 (MEM_SLICES, column-stride style)."""
        src = """
            repeat 10, 8, 8, 0, 0
            maxs.gm .real .no_preproc .in_24real, 8, OR_0_0_0, OR_1_0_0, 1, 1
            repeat 10, 8, 1, 0, 0
            maxs.gm .real .no_preproc .in_24real, 8, OR_0_0_0, OR_2_0_0, 1, 1
            stop
        """
        with Spt35Vm() as vm:
            for g in range(10):
                for s in range(8):
                    vm.oram_re[g * 8 + s] = g * 100 + ((s + g) % 8)
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            exp = [g * 100 + 7 for g in range(10)]
            self.assertEqual(vm.oram_re[0x1000 : 0x100A].tolist(), exp)
            self.assertEqual(vm.oram_re[0x2000 : 0x200A].tolist(), exp)
            # Ensure cells beyond the 10 packed outputs were not overwritten
            self.assertEqual(vm.oram_re[0x100A : 0x1020].tolist(), [0] * 22)


if __name__ == "__main__":
    unittest.main(verbosity=2)
