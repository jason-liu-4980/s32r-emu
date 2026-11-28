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

from s32r import (  # noqa: E402
    Spt35Stop,
    Spt35Vm,
    assemble_pspt,
    disasm_pspt,
    disasm_pspt_insn,
    format_spt_addr,
)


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

    def test_pspt_disasm_all_opcodes_c_and_python_roundtrip(self):
        """Verify 0-bit lossless round-trip and C11-vs-Python identity across all SPT 3.5 opcodes."""
        src = """
            /* Control & scalar ALU */
            set #0x123456789ABC, WR_1
            set WR_1, OR_2_3_4
            set.ind WR_10
            get OR_2_3_4, WR_5
            get.ind WR_11
            add .noshift .mod24 WR_1, #0x55, WR_2
            add .shift .mod16 WR_1, WR_2, WR_3
            sub .noshift .mod24 WR_3, #1, WR_4
            sub .shift .mod8 WR_3, WR_4, WR_5
            cmp WR_1, #0x100, WR_6
            cmp WR_1, WR_2, WR_7
            sel .re WR_6, WR_1, WR_2, WR_3, WR_8
            sel .im WR_6, WR_1, WR_2, WR_3, WR_9
            sel .bit2 WR_6, WR_1, WR_3, WR_10
            sel .bit0 WR_6, WR_1, WR_2, WR_3, WR_11
            loop #8
            loop.reg WR_12
            next
            repeat 4, 8, 16, 32, 64
            evt.cpu .low 2
            evt.int .high 5
            wait.cpu 3
            wait.ext 8
            sync
            sync.pdma 1
            sync.thread 2
            sync.dsp
            watchdog .l0 .start .ev0 0xb71b00
            watchdog .pos .stop .rcs 0x1234
            thread 2
            dsp #0x123456789A
            dsp .block, 0x3, 0x11223344, 0x55667788, 0x99aabbcc
            jump .bit2, WR_6, target_a
            jump target_b
        target_a:
            /* FFT & windowing */
            rdx4 .cmplx .no_win .caddr .qext .noovs .round0 .shift8, 512, OR_0_0_0, OR_1_0_0, 1, 1, TR_0_0_0, .mod0, 1
            rdx4 .cmplx .real_win_real_tram .const .fft16 .noqext .ovs4 .round2 .nosft .adptv .23down .bits_24_29, 256, OR_1_0_0, OR_2_0_0, 2, 1, TR_1_8_0, .mod16, 4, WR_45
            rdx4.ind .real .cmplx_win .immed .qext .noovs .round1 .shift2, 64, WR_15, 1, 1, 0x1234, 0x5678
            irdx4 .cmplx .no_win .caddr .qext .noovs .round3 .nosft, 128, OR_2_0_0, OR_3_0_0, 1, 1, TR_0_16_0, .mod0, 1
            rdx2 .cmplx .opsplit .qext .noovs .round4 .nosft .adptv .23down .bits_6_11, 512, OR_1_0_0, OR_0_0_0, 1, 1, TR_0_0_0, WR_44
            irdx2.ind .cmplx .noqext .ovs2 .round1 .shift1, 64, WR_16, 1, 1, TR_0_0_0
            win .cmplx .real_win_real_tram .caddr .nosft, 512, OR_0_0_0, OR_1_0_0, 8, 1, TR_0_0_0, .mod0, 1
            win .cmplx .cmplx_win .immed .shift4, 64, OR_0_0_0, OR_1_0_0, 1, 1, 0x2000, 0x4000
            win.ind .real .real_win_im_tram .const .shift_wr .nosft .bits_12_17, 32, WR_17, 1, 1, WR_2, .mod8, 2, WR_18
            /* COPY variants */
            copy.simple 64, OR_0_0_0, OR_1_0_0, 1, 1
            copy.partial_r2i .keep_orig, 64, OR_0_0_0, OR_1_0_0, 1, 1
            copy.partial_i2r .reset_values, 64, OR_0_0_0, OR_1_0_0, 1, 1
            copy.trans 4096, OR_1_0_0, OR_0_0_0, 1, 1, 8, 8
            copy.threshold_lt .cmplx .abs_abs_proc .rst_wr, 1024, OR_1_0_0, OR_2_0_0, 1, 1, WR_42
            copy.threshold_gt_step .rst_wr, 1024, OR_1_0_0, OR_2_0_0, 1, 1, WR_42, 0x100
            copy.scat_gath .mask, 24, OR_0_0_0, OR_4_0_0, 0, 0, TR_0_0_0, 0x55aa
            copy.clear 4096, OR_7_0_0, 1, 0xffff
            copy.clear 4096, OR_0_0_0, OR_7_0_0, 1, 0xffff
            copy.clear 256, OR_0_0_0, OR_7_0_0, 2, 1, 0x00ff
            /* VMT variants */
            vmt.sq1 .cmplx .in_48 .op_on, 256, OR_0_0_0, OR_1_0_0, 1, 1
            vmt.no_sq2s2 .cmplx .rst_sum .in_48 .op_off .mag_sq2s1 .sum_sq2s3, 128, OR_1_0_0, OR_2_0_0, 1, 1, WR_37
            vmt.shift_sq2s2.ind .cmplx .no_rst .in_48 .op_off .no_sq2s1 WR_46 .no_sq2s3, 128, WR_20, 1, 1
            vmt.wr_off_sq2s2 .real .rst_sum .in_24real .op_off .abs_sq2s1 WR_36 .no_sq2s3, 512, OR_0_0_0, OR_1_0_0, 4, 1, WR_1
            vmt.imm_off_sq2s2 .cmplx .no_rst .in_48 .op_off .conj_sq2s1 #0x123 #0x456 .no_sq2s3, 32, OR_0_0_0, OR_1_0_0, 1, 1
            vmt.vec_sq2s2 .real .rst_sum .in_24real .op_off .no_sq2s1 TR_0_0_0 .no_sq2s3, 64, OR_0_0_0, OR_1_0_0, 1, 1
            vmt.vec_shift_sq2s2 .cmplx .no_rst .in_48 .op_off .no_sq2s1 TR_0_0_0 .no_sq2s3, 16, OR_0_0_0, OR_1_0_0, 1, 1
            vmt.atan2_sq2s2 .cmplx .no_rst .in_48 .op_off .no_sq2s1 20 .no_sq2s3, 16, OR_2_0_0, OR_3_0_0, 1, 1
            vmt.vec_sub_sq2s2 .cmplx .no_rst .in_48 .op_off .no_sq2s1 OR_5_0_0 .no_sq2s3, 16, OR_2_0_0, OR_3_0_0, 1, 1
            /* SCP / FIR / HIST / MAXS / PDMA / SORT */
            scp .cmplx .coef_cmplx .shift8 8, 64, OR_2_0_0, OR_3_0_0, 2, 4, TR_0_16_0
            scp .real .coef_re .nosft 16, 64, OR_2_0_0, OR_3_0_0, 1, 1, TR_0_0_0
            fir .real .real_win_real_tram .const_init .shift3 8, 1024, OR_1_0_0, OR_6_384_0, 1, 1, TR_1_448_0
            hist .log2 .abs_mag_proc .read_store .64bins .no_pack_real .24bits, 128, OR_0_0_0, OR_1_0_0, 1, 1, 5
            maxs.gm .maxsn_8 .log2 .no_preproc .in_48packed .preload, 64, OR_1_0_0, WR_10, 1, 1, OR_2_0_0
            maxs.lmth .log2 .no_preproc .tag_in .cyc_ext .in_24real .ge_thld .bfld .16bits, 64, OR_1_0_0, OR_2_0_0, 1, 1, WR_30
            pdma.ind .signext .CP4Q_FMTB .sysram2opram .sync, 512, 0x33c00000, WR_11, 0, 1, 0, 1
            pdma .zeropad .16cmplx .opram2sysram .async, 32, 0x34000000, OR_4_0_0, 2, 4, 1, 8
            sort .real .abs_abs_proc .ss16 .in_48packed .rank3 11, 512, OR_0_0_0, OR_1_0_0, 1, 1
        target_b:
            stop
        """
        base_va = 0x34380000
        code, _ = assemble_pspt(src, base_va=base_va)
        build_dir = Path(os.environ.get("S32R_BUILD", REPO_ROOT / "build"))
        dis_bin = build_dir / "spt35dis"

        # 1) Python disasm (both symbolized and raw hex, with comments & split_stops)
        for symbolize in (True, False):
            for comments in (False, True):
                py_src = disasm_pspt(code, base_va=base_va, symbolize=symbolize, comments=comments, split_stops=True)
                self.assertNotIn(".word128", py_src)
                rt_code, _ = assemble_pspt(py_src, base_va=base_va)
                self.assertEqual(rt_code, code, f"Python round-trip failed (sym={symbolize}, cmt={comments})")

        # 2) C11 `spt35dis --pspt` exact character equality vs Python & 0-bit round-trip
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(code)
            tmp = Path(tf.name)
        out_pspt = tmp.with_suffix(".pspt")
        try:
            for extra_cli, kwargs in (
                ([], {"symbolize": True, "comments": False, "header": True, "split_stops": False}),
                (["--no-sym", "--comments", "--no-header", "--split-stop"], {"symbolize": False, "comments": True, "header": False, "split_stops": True}),
            ):
                res = subprocess.run(
                    [str(dis_bin), "--pspt", *extra_cli, str(tmp), hex(base_va)],
                    capture_output=True, text=True, check=True,
                )
                expected = disasm_pspt(code, base_va=base_va, **kwargs)
                self.assertEqual(res.stdout, expected)
                rt_c, _ = assemble_pspt(res.stdout, base_va=base_va)
                self.assertEqual(rt_c, code)

            # Verify `-o` file output on C11 CLI and Python module CLI
            subprocess.run(
                [str(dis_bin), "--pspt", "-o", str(out_pspt), str(tmp), hex(base_va)],
                check=True,
            )
            self.assertEqual(assemble_pspt(out_pspt.read_text(), base_va=base_va)[0], code)

            res_py_cli = subprocess.run(
                [sys.executable, "-m", "s32r.spt35_disasm", "--comments", str(tmp), hex(base_va)],
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(res_py_cli.stdout, disasm_pspt(code, base_va=base_va, comments=True))
        finally:
            tmp.unlink(missing_ok=True)
            out_pspt.unlink(missing_ok=True)

        # 3) Live VM `disasm_pspt_at` + strict `.word128` preservation for unknown/reserved bits
        with Spt35Vm() as vm:
            vm.load_code(code, base_va=base_va)
            self.assertEqual(vm.disasm_pspt_at(base_va), "set #0x123456789abc, WR_1")
            self.assertEqual(vm.disasm_pspt_at(base_va, symbolize=False), "set #0x123456789abc, 0x0001")

        # Unknown opcode (0x3F) + `stop` with non-zero reserved bit -> lossless `.word128` round-trip
        exotic = (
            ((0x3F << 122) | 0xDEADBEEFCAFEBABE).to_bytes(16, "little")
            + ((0x04 << 122) | (1 << 40)).to_bytes(16, "little")
        )
        exotic_src = disasm_pspt(exotic, base_va=0x1000)
        self.assertEqual(exotic_src.count(".word128"), 2)
        self.assertEqual(assemble_pspt(exotic_src, base_va=0x1000)[0], exotic)
        self.assertEqual(disasm_pspt_insn(exotic[:16], 0x1000), ".word128 0xfc00000000000000, 0xdeadbeefcafebabe")
        self.assertEqual(format_spt_addr(0x8000 + 3 * 0x1000 + 7 * 8 + 5), "OR_3_7_5")

    def test_maxs_tag_bit23_and_spr_1014_hit_count(self):
        """Verify MAXS .tag uses bit 23 (sign-extended 0xFF80xxxx), .tag_in reads bit 23, and SPR 0x1014 counts hits."""
        src = """
            set #100, WR_10
            set #0xFFFFE9, WR_11   /* -23 in 24-bit signed */
            /* 16-element array in OR_0_0_0: 2 strict local maxima above 100 at idx 3 (500) and idx 11 (800) */
            maxs.lmth .real .no_preproc .in_24real .gt_thld .tag .16bits, 16, OR_0_0_0, OR_1_0_0, 1, 1, WR_10
            get 0x1014, WR_1
            cmp 0x1014, #2, WR_2
            /* Arithmetic right-shift by 23 extracts -1 for tagged peaks and 0 for untagged */
            vmt.shift_sq2s2 .real .no_rst .in_24real .op_off .no_sq2s1 WR_11 .no_sq2s3, 16, OR_1_0_0, OR_2_0_0, 1, 1
            /* Feed .tag output into .tag_in threshold pass (thr = 600 -> keeps only idx 11) */
            set #600, WR_12
            maxs.th .real .no_preproc .tag_in .in_24real .gt_thld .idx .16bits, 16, OR_1_0_0, OR_3_0_0, 1, 1, WR_12
            get 0x1014, WR_3
            stop
        """
        with Spt35Vm() as vm:
            arr = [10, 40, 80, 500, 90, 50, 120, 60, 20, 30, 70, 800, 110, 40, 20, 10]
            # Note: idx 6 (120) is also a local max > 100, so 3 peaks total (idx 3, 6, 11)!
            arr[6] = 60  # keep strictly 2 peaks: idx 3 (500) and idx 11 (800)
            vm.oram_re[0:16] = arr
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # First maxs.lmth found 2 hits -> SPR 0x1014 == 2, EQ bit0 set
            self.assertEqual(vm.get_wr(1), 2)
            self.assertEqual(vm.get_wr(2) & 1, 1)
            # Tagged outputs have bit 23 set (sign-extended 0xFF80xxxx -> negative int32)
            for i in range(16):
                got_u32 = int(vm.oram_re[0x1000 + i]) & 0xFFFFFFFF
                if i in (3, 11):
                    self.assertEqual(got_u32, 0xFF800000 | arr[i])
                    self.assertEqual(int(vm.oram_re[0x2000 + i]), -1)
                else:
                    self.assertEqual(got_u32, arr[i])
                    self.assertEqual(int(vm.oram_re[0x2000 + i]), 0)
            # Second maxs.th (.tag_in, > 600) keeps only idx 11 -> SPR 0x1014 == 1
            self.assertEqual(vm.get_wr(3), 1)
            self.assertEqual(vm.spr_maxs_cnt, 1)
            self.assertEqual(int(vm.oram_re[0x3000]), 11)
            self.assertEqual(int(vm.oram_im[0x3000]), 800)

    def test_col_inc_zero_broadcast_and_win_mca_stride(self):
        """Verify col_inc==0 8-cell column broadcast in COPY/WIN and WIN mca_inc column stride + mca_mod."""
        src = """
            /* Broadcast 8-cell column TR_0_2_0 across 3 columns TR_0_3_0..TR_0_5_0 via si=0 */
            copy.simple 24, TR_0_2_0, TR_0_3_0, 0, 1
            /* Broadcast OR_0_0_0 (si=0) x TR_0_0_0 with mca_inc=16 columns (cols 0, 16, 32) */
            win .cmplx .cmplx_win .caddr .nosft, 24, OR_0_0_0, OR_1_0_0, 0, 1, TR_0_0_0, .mod0, 16
            /* WIN .mod2 wraps coefficient column modulo 2 columns (cols 0, 1, 0, 1) */
            win .cmplx .real_win_real_tram .caddr .nosft, 32, OR_0_0_0, OR_2_0_0, 0, 1, TR_0_0_0, .mod2, 1
            stop
        """
        with Spt35Vm() as vm:
            # TR_0_2_0 (indices 16..23)
            vm.tram_re[16:24] = [10, 20, 30, 40, 50, 60, 70, 80]
            vm.tram_im[16:24] = [-1, -2, -3, -4, -5, -6, -7, -8]
            # OR_0_0_0 (indices 0..7): constant (1000, 0)
            vm.oram_re[0:8] = 1000
            vm.oram_im[0:8] = 0
            # TR cols 0, 1, 16, 32: Q15 gains 0.25, 0.5, -0.5, +0.75 (0x2000, 0x4000, -0x4000, 0x6000)
            vm.tram_re[0:8] = 0x2000
            vm.tram_re[8:16] = 0x4000
            vm.tram_re[16 * 8 : 17 * 8] = -0x4000
            vm.tram_re[32 * 8 : 33 * 8] = 0x6000

            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # COPY broadcast check: TR cols 3, 4, 5 all match col 2
            for col in (3, 4, 5):
                self.assertEqual(vm.tram_re[col * 8 : (col + 1) * 8].tolist(), [10, 20, 30, 40, 50, 60, 70, 80])
                self.assertEqual(vm.tram_im[col * 8 : (col + 1) * 8].tolist(), [-1, -2, -3, -4, -5, -6, -7, -8])
            # WIN mca_inc=16 check: cols 0, 1, 2 of OR_1 = 250, -500, 750
            self.assertTrue(np.all(vm.oram_re[0x1000 : 0x1008] == 250))
            self.assertTrue(np.all(vm.oram_re[0x1008 : 0x1010] == -500))
            self.assertTrue(np.all(vm.oram_re[0x1010 : 0x1018] == 750))
            # WIN .mod2 check: cols 0, 1, 2, 3 of OR_2 = 250, 500, 250, 500
            self.assertTrue(np.all(vm.oram_re[0x2000 : 0x2008] == 250))
            self.assertTrue(np.all(vm.oram_re[0x2008 : 0x2010] == 500))
            self.assertTrue(np.all(vm.oram_re[0x2010 : 0x2018] == 250))
            self.assertTrue(np.all(vm.oram_re[0x2018 : 0x2020] == 500))

    def test_add_sub_shift_left_by_one(self):
        """Verify ADD .shift and SUB .shift left-shift the 24-bit result by 1 bit."""
        src = """
            set #0x000005000007, WR_1   /* im=5, re=7 */
            add .shift .mod24 WR_1, WR_1, WR_2  /* (7+7)<<1=28, (5+5)<<1=20 */
            add .noshift .mod24 WR_2, WR_2, WR_3 /* 56, 40 (= 8 * WR_1) */
            set #0x00000A000010, WR_4   /* im=10, re=16 */
            sub .shift .mod24 WR_4, WR_1, WR_5  /* (16-7)<<1=18, (10-5)<<1=10 */
            stop
        """
        with Spt35Vm() as vm:
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            self.assertEqual(vm.get_wr(2), (20 << 24) | 28)
            self.assertEqual(vm.get_wr(3), (40 << 24) | 56)
            self.assertEqual(vm.get_wr(5), (10 << 24) | 18)

    def test_copy_threshold_spr_1012_uniform_reject_counter(self):
        """Verify SPR 0x1012 counts rejected (!hit) elements uniformly across gt, ge, and lt."""
        src = """
            set #100, WR_10
            copy.threshold_gt .real .no_preproc .rst_wr, 8, OR_0_0_0, OR_1_0_0, 1, 1, WR_10
            get 0x1012, WR_1
            copy.threshold_ge .real .no_preproc .rst_wr, 8, OR_0_0_0, OR_2_0_0, 1, 1, WR_10
            get 0x1012, WR_2
            copy.threshold_lt .real .no_preproc .rst_wr, 8, OR_0_0_0, OR_3_0_0, 1, 1, WR_10
            get 0x1012, WR_3
            stop
        """
        with Spt35Vm() as vm:
            # 3 values < 100, 2 values == 100, 3 values > 100
            vm.oram_re[0:8] = [10, 50, 99, 100, 100, 101, 200, 300]
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # threshold_gt (>100): 3 hits, 5 rejected (<=100)
            self.assertEqual(vm.get_wr(1), 5)
            self.assertEqual(vm.oram_re[0x1000 : 0x1008].tolist(), [0, 0, 0, 0, 0, 101, 200, 300])
            # threshold_ge (>=100): 5 hits, 3 rejected (<100)
            self.assertEqual(vm.get_wr(2), 3)
            self.assertEqual(vm.oram_re[0x2000 : 0x2008].tolist(), [0, 0, 0, 100, 100, 101, 200, 300])
            # threshold_lt (<100): 3 hits, 5 rejected (>=100)
            self.assertEqual(vm.get_wr(3), 5)
            self.assertEqual(vm.spr_rej, 5)
            self.assertEqual(vm.oram_re[0x3000 : 0x3008].tolist(), [10, 50, 99, 0, 0, 0, 0, 0])

    def test_pdma_cp16_fmtc_16_complex_per_3_beats(self):
        """Verify PDMA CP16_FMTC packs 16 complex cells into 3 beats (24 B) with strided SysRAM."""
        src = """
            .set SYS, 0x33C80000
            /* 32 complex cells -> 2 groups x 3 beats (sys_cont=3, sys_skip=5 -> stride 64 B/group) */
            pdma .signext .cp16_fmtc .opram2sysram .sync, 32, SYS, OR_0_0_0, 0, 1, 5, 3
            /* 6 beats (2 groups x 3 beats) -> 32 complex cells in OR_1_0_0 */
            pdma .signext .cp16_fmtc .sysram2opram .sync, 6,  SYS, OR_1_0_0, 0, 1, 5, 3
            stop
        """
        with Spt35Vm(sysram_be=False) as vm:
            # Fill guard bytes in skipped gap [SYS+24..SYS+64) with 0xAA to verify exact 24B writes
            vm.bus.write(0x33C80000, b"\xAA" * 128)
            re_in = np.array([((k % 7) - 3) * (100 if k < 16 else 4000) for k in range(32)], dtype=np.int32)
            im_in = np.array([(((k + 2) % 7) - 3) * (100 if k < 16 else 4000) for k in range(32)], dtype=np.int32)
            vm.oram_re[0:32] = re_in
            vm.oram_im[0:32] = im_in
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            # Skipped SysRAM gap [24:64] and [88:128] must remain untouched
            self.assertEqual(vm.bus.read(0x33C80000 + 24, 40), b"\xAA" * 40)
            self.assertEqual(vm.bus.read(0x33C80000 + 88, 40), b"\xAA" * 40)
            # Decoded 32 complex cells match within 5-bit BFP quantization tolerance (~7%)
            for k in range(32):
                self.assertLessEqual(abs(int(vm.oram_re[0x1000 + k]) - int(re_in[k])), abs(int(re_in[k])) // 12 + 2)
                self.assertLessEqual(abs(int(vm.oram_im[0x1000 + k]) - int(im_in[k])), abs(int(im_in[k])) // 12 + 2)

    def test_copy_trans_block_increments(self):
        """Verify COPY.TRANS blk_src_inc / blk_dest_inc multi-tile column strides."""
        # 2 tiles x 8x8 = 128 cells:
        #   Source layout: 2 tiles stacked along columns (si=2, blk_src_inc=16 columns/tile -> tile0 cols 0,2..14, tile1 cols 16,18..30)
        #   Dest layout:   interleaved columns across tiles (di=2, blk_dest_inc=1 column/tile -> tile0 cols 0,2..14, tile1 cols 1,3..15)
        src = """
            copy.trans 128, OR_0_0_0, OR_1_0_0, 2, 2, 16, 1
            stop
        """
        with Spt35Vm() as vm:
            for tile in range(2):
                for r in range(8):
                    col = tile * 16 + r * 2
                    for c in range(8):
                        vm.oram_re[col * 8 + c] = 1000 * tile + 10 * r + c
                        vm.oram_im[col * 8 + c] = -(1000 * tile + 10 * r + c)
            vm.load_pspt(src, base_va=0x0)
            stop, _ = vm.run(0x0)
            self.assertEqual(stop, Spt35Stop.OK)
            for tile in range(2):
                for c in range(8):
                    dcol = tile * 1 + c * 2
                    for r in range(8):
                        expected = 1000 * tile + 10 * r + c
                        self.assertEqual(int(vm.oram_re[0x1000 + dcol * 8 + r]), expected)
                        self.assertEqual(int(vm.oram_im[0x1000 + dcol * 8 + r]), -expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
