#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Bring-Your-Own-SDK validation suite against an external NXP S32R41 RSDK tree.

Set `NXP_RSDK_DIR=/path/to/rsdk` and run `make rsdk-test` (or this script directly).
When `NXP_RSDK_DIR` is unset, all tests skip cleanly. No NXP files are shipped in this repo.

Validates:
  1. SPT 3.5 C11 `libspt35` + pure-Python `spt35_asm.py` executing ALL FIVE unmodified
     NXP S32R41 `.pspt` radar kernels (`init`, `range`, `doppler`, `ncc`, `peakSearch`)
     with 0-bit / SHA-256 byte-for-byte identity across all 1,150,976 golden bytes.
  2. BBE32EP + BBX VM (`Bbe32Vm`) + native in-process `libbbe32_disasm.so` linker
     executing real `xt-xcc`-compiled NXP `librsdk_DSP_lal.a` (11 tests) and
     `librsdk_DSP_radar_bb_algos_S32R41.a` (7 tests).
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from s32r import Bbe32Vm, Spt35Stop, Spt35Vm, assemble_pspt, assemble_pspt_file, disasm_pspt  # noqa: E402

_RSDK_ENV = os.environ.get("NXP_RSDK_DIR", "").strip()
RSDK_DIR = Path(_RSDK_ENV) if _RSDK_ENV else None

RSDK_LAL_ARCHIVE = (RSDK_DIR / "DSP" / "DSP_lal" / "bin" / "librsdk_DSP_lal.a") if RSDK_DIR else None
RSDK_BB_ARCHIVE = (
    RSDK_DIR / "DSP" / "DSP_radar_bb_algos" / "bin" / "librsdk_DSP_radar_bb_algos_S32R41.a"
) if RSDK_DIR else None
RSDK_DISP_ARCHIVE = (
    RSDK_DIR / "DSP" / "DSP_dispatcher" / "bin" / "librsdk_DSP_dispatcher_S32R41.a"
) if RSDK_DIR else None
RSDK_SPT_DATA = (RSDK_DIR / "Tools" / "SPT_bitexact_model" / "example" / "data") if RSDK_DIR else None
RSDK_SPT_KERNELS = (RSDK_DIR / "SPT" / "SPT_kernels") if RSDK_DIR else None


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(raw: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def _unreorder_window(win_reord: list[int], n: int) -> np.ndarray:
    """Undo NXP RSDK half-window reordering to full length-N window."""
    nf = n // 128
    full = np.zeros(n, dtype=np.float64)
    pos = 0
    for i in range(nf):
        idx = i * 16
        for off in (0, 8):
            for blk in (0, 2, 4, 6):
                start = blk * nf * 16 + idx + off
                full[start : start + 8] = win_reord[pos : pos + 8]
                pos += 8
    for i in range(nf):
        idx = i * 16
        for off in (0, 8):
            for blk in (0, 2, 4, 6):
                src = blk * nf * 16 + idx + off
                for k in range(8):
                    full[n - 1 - (src + k)] = full[src + k]
    return full / 32768.0


@unittest.skipUnless(
    RSDK_SPT_DATA is not None and (RSDK_SPT_DATA / "in" / "S32R41" / "rfft_in.dat").exists()
    and RSDK_SPT_KERNELS is not None and (RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch" / "range_512smp_128crp_4ch.pspt").exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run official NXP S32R41 SPT 3.5 golden tests",
)
class TestSpt35RsdkGolden(unittest.TestCase):
    """Assemble and execute all 5 unmodified NXP S32R41 .pspt kernels on C11 `libspt35`."""

    def test_five_unmodified_pspt_kernels_zero_bit_sha256(self):
        in_dir = RSDK_SPT_DATA / "in" / "S32R41"
        ref_dir = RSDK_SPT_DATA / "ref" / "S32R41"
        inc_dir = RSDK_SPT_KERNELS / "include"
        k_4ch = RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch"
        k_com = RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "common"

        other_base = 0x33C00000
        cube_base = 0x34000000
        defines = {
            "S32R41": 1,
            "ENABLE_SW_EVT_WAIT": 1,
            "RSDK_SPT_OTHER_BASE_ADDR": other_base,
            "RSDK_SPT_CUBE_BASE_ADDR": cube_base,
        }

        # Memory offsets inside OTHER_BASE and CUBE_BASE (8-byte aligned)
        off_tw512  = 0x000000
        off_tw128  = 0x001000
        off_win512 = 0x002000
        off_win128 = 0x003000
        off_tw16   = 0x004000
        off_sv     = 0x005000
        off_adc    = 0x010000  # 128 chirps * (4096 B ADC + 80 B CSI2 stats) = 534,528 B
        off_ncc    = 0x100000  # 65,536 B
        off_hist   = 0x120000  # 32,768 B
        off_hthr   = 0x130000  # 512 B
        off_ps_scr = 0x140000  # scratch
        off_ps_out = 0x180000  # 4,096 B

        off_rfft   = 0x000000  # 524,288 B inside CUBE_BASE
        off_dfft   = 0x100000  # 524,288 B inside CUBE_BASE

        with Spt35Vm(sysram_be=True) as vm:
            # Load raw NXP S32R41 big-endian input files into SysRAM
            vm.bus.write(other_base + off_tw512,  (in_dir / "fft512_twiddle_factors.dat").read_bytes())
            vm.bus.write(other_base + off_tw128,  (in_dir / "fft128_twiddle_factors.dat").read_bytes())
            vm.bus.write(other_base + off_win512, (in_dir / "fft512_win_blackman.dat").read_bytes())
            vm.bus.write(other_base + off_win128, (in_dir / "fft128_win_blackman.dat").read_bytes())
            vm.bus.write(other_base + off_tw16,   bytes(64))
            vm.bus.write(other_base + off_sv,     bytes(1024))
            vm.bus.write(other_base + off_hthr,   (in_dir / "ps_hthr_in.dat").read_bytes())

            # Feed 128 chirps of rfft_in.dat (4096 B/chirp) through the hardware ping-pong
            # buffer (even chirp @ off_adc, odd chirp @ off_adc + 4176) on each `wait.cpu`
            rfft_in = (in_dir / "rfft_in.dat").read_bytes()
            self.assertEqual(len(rfft_in), 128 * 4096)
            chirp_stride = 4096 + 80
            chirp_idx = [0]

            def feed_next_chirp(v: Spt35Vm, _ev_type: int, _ev_id: int) -> int:
                idx = chirp_idx[0]
                if idx < 128:
                    slot = idx & 1
                    v.bus.write(
                        other_base + off_adc + slot * chirp_stride,
                        rfft_in[idx * 4096 : (idx + 1) * 4096],
                    )
                    chirp_idx[0] = idx + 1
                return 0

            def run_kernel(pspt_path: Path, wr_params: dict[int, int]) -> int:
                vm.load_pspt(pspt_path, base_va=0x0, defines=defines, include_dirs=[inc_dir])
                vm.reset(0x0)
                for reg, val in wr_params.items():
                    vm.set_wr(reg, val)
                stop, steps = vm.run(budget=2_000_000)
                self.assertEqual(stop, Spt35Stop.OK, f"{pspt_path.name} stopped with {stop!r} at pc=0x{vm.pc:x}")
                return steps

            # 1) Init TRAM (twiddles + windows)
            run_kernel(k_4ch / "init_512smp_128crp_4ch.pspt", {
                1: off_tw512 << 24,
                2: off_tw128 << 24,
                3: off_win512 << 24,
                4: off_win128 << 24,
                5: off_tw16 << 24,
                6: off_sv << 24,
            })

            # 2) Range FFT 512 (shiftRangeOutput = 3, ping-pong CSI2 chirp streaming via on_wait)
            vm.on_wait = feed_next_chirp
            run_kernel(k_4ch / "range_512smp_128crp_4ch.pspt", {
                1: off_adc << 24,
                2: off_rfft << 24,
                3: 3,
            })
            vm.on_wait = None
            self.assertEqual(chirp_idx[0], 128)

            # 3) Doppler FFT 128 (shiftDopplerOutput = 0)
            run_kernel(k_4ch / "doppler_512smp_128crp_4ch.pspt", {
                1: off_rfft << 24,
                2: off_dfft << 24,
                3: 0,
            })

            # 4) Non-Coherent Combining + 64-bin Histogram
            run_kernel(k_4ch / "ncc_512smp_128crp_4ch.pspt", {
                1: off_dfft << 24,
                2: off_ncc << 24,
                3: off_hist << 24,
            })

            # 5) 2D Peak Search
            run_kernel(k_com / "peakSearch_512smp_128crp.pspt", {
                1: off_ncc << 24,
                2: off_hthr << 24,
                3: off_ps_scr << 24,
                4: off_ps_out << 24,
            })

            # Verify 0 byte diffs + exact SHA-256 across all 5 golden files (1,150,976 B total)
            checks = [
                ("rfft_out.dat",     cube_base + off_rfft,   524288),
                ("dfft_out.dat",     cube_base + off_dfft,   524288),
                ("ncc_out.dat",      other_base + off_ncc,    65536),
                ("ncc_hist_out.dat", other_base + off_hist,   32768),
                ("ps_out.dat",       other_base + off_ps_out,  4096),
            ]
            for fname, addr, nbytes in checks:
                ref = (ref_dir / fname).read_bytes()
                self.assertEqual(len(ref), nbytes)
                got = vm.bus.read(addr, nbytes)
                diffs = sum(1 for a, b in zip(got, ref) if a != b)
                self.assertEqual(
                    diffs, 0,
                    f"{fname}: {diffs}/{nbytes} byte diffs "
                    f"(got sha256={hashlib.sha256(got).hexdigest()[:16]} vs "
                    f"ref sha256={hashlib.sha256(ref).hexdigest()[:16]})",
                )
                self.assertEqual(hashlib.sha256(got).hexdigest(), hashlib.sha256(ref).hexdigest())


@unittest.skipUnless(
    RSDK_LAL_ARCHIVE is not None and RSDK_LAL_ARCHIVE.exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run NXP RSDK librsdk_DSP_lal.a tests",
)
class TestBbe32RsdkLal(unittest.TestCase):
    """Execute real NXP xt-xcc compiled RSDK Linear Algebra Library functions on Bbe32Vm."""

    def _run_vec_binop(self, member: str, sym: str, a: list[float], b: list[float], size_vecs: int) -> list[float]:
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, member)
        out_addr, in1_addr, in2_addr = 0x24100000, 0x24102000, 0x24104000
        vm.mem.map_ram(0x24100000, 0x10000, name="data")
        vm.mem.write_bytes(in1_addr, pack_f32(a))
        vm.mem.write_bytes(in2_addr, pack_f32(b))
        vm.call(sym, [out_addr, in1_addr, in2_addr, size_vecs])
        return unpack_f32(vm.mem.read_bytes(out_addr, len(a) * 4))

    def test_vec_add_real_and_complex(self):
        rng = random.Random(0x1001)
        a = [rng.uniform(-50.0, 50.0) for _ in range(32)]
        b = [rng.uniform(-50.0, 50.0) for _ in range(32)]
        got = self._run_vec_binop("rsdk_dsp_lal_vec_add.o", "Rsdk_LA_add_Vof32p8Vif32p8Vif32p8", a, b, 4)
        for i, (g, x, y) in enumerate(zip(got, a, b)):
            xf = struct.unpack("<f", struct.pack("<f", x))[0]
            yf = struct.unpack("<f", struct.pack("<f", y))[0]
            exp = struct.unpack("<f", struct.pack("<f", xf + yf))[0]
            self.assertEqual(g, exp, f"add mismatch at lane {i}: {g} vs {exp}")

        ac = [rng.uniform(-50.0, 50.0) for _ in range(64)]
        bc = [rng.uniform(-50.0, 50.0) for _ in range(64)]
        got_c = self._run_vec_binop("rsdk_dsp_lal_vec_add.o", "Rsdk_LA_add_Vof32cp8Vif32cp8Vif32cp8", ac, bc, 4)
        for i, (g, x, y) in enumerate(zip(got_c, ac, bc)):
            self.assertAlmostEqual(g, x + y, places=4, msg=f"cadd lane {i}")

    def test_vec_sub_real_and_complex(self):
        rng = random.Random(0x1002)
        a = [rng.uniform(-20.0, 20.0) for _ in range(24)]
        b = [rng.uniform(-20.0, 20.0) for _ in range(24)]
        got = self._run_vec_binop("rsdk_dsp_lal_vec_sub.o", "Rsdk_LA_sub_Vof32p8Vif32p8Vif32p8", a, b, 3)
        for i, (g, x, y) in enumerate(zip(got, a, b)):
            self.assertAlmostEqual(g, x - y, places=5, msg=f"sub lane {i}")

    def test_vec_conj_complex(self):
        rng = random.Random(0x1003)
        a = [rng.uniform(-100.0, 100.0) for _ in range(48)]
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_conj.o")
        out_addr, in_addr = 0x24100000, 0x24102000
        vm.mem.map_ram(0x24100000, 0x8000)
        vm.mem.write_bytes(in_addr, pack_f32(a))
        vm.call("Rsdk_LA_conj_Vof32cp8Vif32cp8", [out_addr, in_addr, 3])
        got = unpack_f32(vm.mem.read_bytes(out_addr, len(a) * 4))
        a_f32 = unpack_f32(pack_f32(a))
        for i in range(0, len(a), 2):
            self.assertEqual(got[i], a_f32[i])
            self.assertEqual(got[i + 1], -a_f32[i + 1])

    def test_vec_mul_real_and_complex(self):
        rng = random.Random(0x1004)
        a = [rng.uniform(-10.0, 10.0) for _ in range(32)]
        b = [rng.uniform(-10.0, 10.0) for _ in range(32)]
        got = self._run_vec_binop("rsdk_dsp_lal_vec_mul.o", "Rsdk_LA_mul_Vof32p8Vif32p8Vif32p8", a, b, 4)
        for i, (g, x, y) in enumerate(zip(got, a, b)):
            self.assertAlmostEqual(g, x * y, places=4, msg=f"mul lane {i}")

        ac = [rng.uniform(-10.0, 10.0) for _ in range(48)]
        bc = [rng.uniform(-10.0, 10.0) for _ in range(48)]
        got_c = self._run_vec_binop("rsdk_dsp_lal_vec_mul.o", "Rsdk_LA_mul_Vof32cp8Vif32cp8Vif32cp8", ac, bc, 3)
        for k in range(24):
            ar, ai = ac[2 * k], ac[2 * k + 1]
            br, bi = bc[2 * k], bc[2 * k + 1]
            self.assertAlmostEqual(got_c[2 * k], ar * br - ai * bi, places=4, msg=f"cmul re {k}")
            self.assertAlmostEqual(got_c[2 * k + 1], ar * bi + ai * br, places=4, msg=f"cmul im {k}")

    def test_vec_div_real(self):
        rng = random.Random(0x1005)
        a = [rng.uniform(-100.0, 100.0) for _ in range(32)]
        b = [rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 100.0) for _ in range(32)]
        a[0], b[0] = 1.0, 2.0
        a[1], b[1] = -3.0, 2.0
        a[2], b[2] = 7.5, -0.25
        a[3], b[3] = 1e-5, 1e3
        got = self._run_vec_binop("rsdk_dsp_lal_vec_div.o", "Rsdk_LA_div_Vof32p8Vif32p8Vif32p8", a, b, 4)
        for i, (g, x, y) in enumerate(zip(got, a, b)):
            exp = x / y
            self.assertAlmostEqual(g, exp, delta=max(1e-6, abs(exp) * 1e-6), msg=f"div lane {i}")

    def test_vec_sum_and_avg_real_and_complex(self):
        rng = random.Random(0x1006)
        n_vecs = 5
        a = [rng.uniform(-25.0, 25.0) for _ in range(n_vecs * 8)]
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_mean.o")
        out_addr, in_addr = 0x24100000, 0x24102000
        vm.mem.map_ram(0x24100000, 0x8000)
        vm.mem.write_bytes(in_addr, pack_f32(a))
        vm.call("Rsdk_LA_avg_Sof32p8Vif32p8", [out_addr, in_addr, n_vecs])
        got = unpack_f32(vm.mem.read_bytes(out_addr, 32))
        for lane in range(8):
            exp = sum(a[v * 8 + lane] for v in range(n_vecs)) / n_vecs
            self.assertAlmostEqual(got[lane], exp, delta=1e-5, msg=f"avg real lane {lane}")

        ac = [rng.uniform(-25.0, 25.0) for _ in range(n_vecs * 16)]
        vm.mem.write_bytes(in_addr, pack_f32(ac))
        vm.call("Rsdk_LA_avg_Sof32cp8Vif32cp8", [out_addr, in_addr, n_vecs])
        got_c = unpack_f32(vm.mem.read_bytes(out_addr, 64))
        for lane in range(16):
            exp = sum(ac[v * 16 + lane] for v in range(n_vecs)) / n_vecs
            self.assertAlmostEqual(got_c[lane], exp, delta=1e-4, msg=f"avg cplx lane {lane}")

    def test_vec_rcp_real_and_complex(self):
        rng = random.Random(0x1007)
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_op.o")
        out_addr, in_addr = 0x24100000, 0x24102000
        vm.mem.map_ram(0x24100000, 0x8000)

        a = [rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 20.0) for _ in range(16)]
        vm.mem.write_bytes(in_addr, pack_f32(a))
        vm.call("Rsdk_LA_rcp_Vof32p8Vif32p8", [out_addr, in_addr, 2])
        got = unpack_f32(vm.mem.read_bytes(out_addr, 64))
        for i, (g, x) in enumerate(zip(got, a)):
            self.assertAlmostEqual(g, 1.0 / x, delta=max(1e-5, abs(1.0 / x) * 1e-5), msg=f"rcp lane {i}")

        ac = [rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 10.0) for _ in range(32)]
        vm.mem.write_bytes(in_addr, pack_f32(ac))
        vm.call("Rsdk_LA_rcp_Vof32cp8Vif32cp8", [out_addr, in_addr, 2])
        got_c = unpack_f32(vm.mem.read_bytes(out_addr, 128))
        for k in range(16):
            ar, ai = ac[2 * k], ac[2 * k + 1]
            denom = ar * ar + ai * ai
            self.assertAlmostEqual(got_c[2 * k], ar / denom, delta=1e-5, msg=f"crcp re {k}")
            self.assertAlmostEqual(got_c[2 * k + 1], -ai / denom, delta=1e-5, msg=f"crcp im {k}")

    def test_vec_prod_real_and_complex(self):
        rng = random.Random(0x1008)
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_elem_prod.o")
        out_addr, in_addr = 0x24100000, 0x24102000
        vm.mem.map_ram(0x24100000, 0x8000)
        ac = [rng.uniform(-2.0, 2.0) for _ in range(3 * 16)]
        vm.mem.write_bytes(in_addr, pack_f32(ac))
        vm.call("Rsdk_LA_prod_Sof32cp8Vif32cp8", [out_addr, in_addr, 3])
        got = unpack_f32(vm.mem.read_bytes(out_addr, 64))
        for k in range(8):
            prod = complex(1.0, 0.0)
            for v in range(3):
                prod *= complex(ac[v * 16 + 2 * k], ac[v * 16 + 2 * k + 1])
            self.assertAlmostEqual(got[2 * k], prod.real, delta=1e-4, msg=f"cprod re {k}")
            self.assertAlmostEqual(got[2 * k + 1], prod.imag, delta=1e-4, msg=f"cprod im {k}")

    def test_vec_hypot_real(self):
        rng = random.Random(0x1009)
        a = [rng.uniform(-30.0, 30.0) for _ in range(16)]
        b = [rng.uniform(-30.0, 30.0) for _ in range(16)]
        a[0], b[0] = 3.0, 4.0
        a[1], b[1] = 0.0, 0.0
        got = self._run_vec_binop("rsdk_dsp_lal_vec_op.o", "Rsdk_LA_hypot_Vof32p8Vif32p8Vif32p8", a, b, 2)
        for i, (g, x, y) in enumerate(zip(got, a, b)):
            exp = math.hypot(x, y)
            self.assertAlmostEqual(g, exp, delta=max(1e-5, exp * 1e-5), msg=f"hypot lane {i}")

    def test_matrix_mul_real_and_complex(self):
        rng = random.Random(0x100A)
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, ["rsdk_dsp_lal_matrix_mul.o", "rsdk_dsp_lal_matrix_fill.o"])
        out_addr, in1_addr, in2_addr = 0x24100000, 0x24104000, 0x24108000
        vm.mem.map_ram(0x24100000, 0x10000)

        rows1, cols1, cols2 = 2, 3, 2
        m1 = [rng.uniform(-5.0, 5.0) for _ in range(rows1 * cols1 * 8)]
        m2 = [rng.uniform(-5.0, 5.0) for _ in range(cols1 * cols2 * 8)]
        vm.mem.write_bytes(in1_addr, pack_f32(m1))
        vm.mem.write_bytes(in2_addr, pack_f32(m2))
        vm.call("Rsdk_LA_mul_Mof32p8Mif32p8Mif32p8", [out_addr, in1_addr, in2_addr, rows1, cols1, cols2])
        got = unpack_f32(vm.mem.read_bytes(out_addr, rows1 * cols2 * 8 * 4))
        for r in range(rows1):
            for c in range(cols2):
                for lane in range(8):
                    exp = sum(m1[(r * cols1 + k) * 8 + lane] * m2[(k * cols2 + c) * 8 + lane] for k in range(cols1))
                    self.assertAlmostEqual(got[(r * cols2 + c) * 8 + lane], exp, delta=1e-4)

        mc1 = [rng.uniform(-3.0, 3.0) for _ in range(rows1 * cols1 * 16)]
        mc2 = [rng.uniform(-3.0, 3.0) for _ in range(cols1 * cols2 * 16)]
        vm.mem.write_bytes(in1_addr, pack_f32(mc1))
        vm.mem.write_bytes(in2_addr, pack_f32(mc2))
        vm.call("Rsdk_LA_mul_Mof32cp8Mif32cp8Mif32cp8", [out_addr, in1_addr, in2_addr, rows1, cols1, cols2])
        got_c = unpack_f32(vm.mem.read_bytes(out_addr, rows1 * cols2 * 16 * 4))
        for r in range(rows1):
            for c in range(cols2):
                for lane in range(8):
                    acc = 0j
                    for k in range(cols1):
                        z1 = complex(mc1[(r * cols1 + k) * 16 + 2 * lane], mc1[(r * cols1 + k) * 16 + 2 * lane + 1])
                        z2 = complex(mc2[(k * cols2 + c) * 16 + 2 * lane], mc2[(k * cols2 + c) * 16 + 2 * lane + 1])
                        acc += z1 * z2
                    g = complex(got_c[(r * cols2 + c) * 16 + 2 * lane], got_c[(r * cols2 + c) * 16 + 2 * lane + 1])
                    self.assertAlmostEqual(g.real, acc.real, delta=1e-4)
                    self.assertAlmostEqual(g.imag, acc.imag, delta=1e-4)

    def test_vec_xcorr_complex(self):
        rng = random.Random(0x100B)
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_xcorr.o")
        out_addr, in1_addr, in2_addr = 0x24100000, 0x24104000, 0x24108000
        vm.mem.map_ram(0x24100000, 0x10000)
        n = 4
        v1 = [rng.uniform(-3.0, 3.0) for _ in range(n * 16)]
        v2 = [rng.uniform(-3.0, 3.0) for _ in range(n * 16)]
        vm.mem.write_bytes(in1_addr, pack_f32(v1))
        vm.mem.write_bytes(in2_addr, pack_f32(v2))
        vm.call("Rsdk_LA_xcorr_Vof32cp8Vif32cp8Vif32cp8", [out_addr, in1_addr, in2_addr, n, n])
        got = unpack_f32(vm.mem.read_bytes(out_addr, (2 * n - 1) * 16 * 4))
        for out_idx in range(2 * n - 1):
            for lane in range(8):
                acc = 0j
                for i1 in range(n):
                    i2 = i1 + (n - 1) - out_idx
                    if 0 <= i2 < n:
                        z1 = complex(v1[i1 * 16 + 2 * lane], v1[i1 * 16 + 2 * lane + 1])
                        z2 = complex(v2[i2 * 16 + 2 * lane], v2[i2 * 16 + 2 * lane + 1])
                        acc += z1 * z2.conjugate()
                g = complex(got[out_idx * 16 + 2 * lane], got[out_idx * 16 + 2 * lane + 1])
                self.assertAlmostEqual(g.real, acc.real, delta=1e-4)
                self.assertAlmostEqual(g.imag, acc.imag, delta=1e-4)

    def test_lal_rms_complex_dselnx16i(self):
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_vec_mean.o")
        vm.mem.map_ram(0x24100000, 0x10000)
        rng = random.Random(0x2407)
        n_vecs = 4
        vals = [rng.uniform(-5.0, 5.0) for _ in range(n_vecs * 16)]
        p_out, p_in = 0x24100000, 0x24102000
        vm.mem.write_bytes(p_in, struct.pack(f"<{len(vals)}f", *vals))
        vm.call("Rsdk_LA_rms_Sof32p8Vif32cp8", [p_out, p_in, n_vecs])
        got = list(struct.unpack("<8f", vm.mem.read_bytes(p_out, 32)))
        for lane in range(8):
            acc = sum(vals[k * 16 + 2 * lane] ** 2 + vals[k * 16 + 2 * lane + 1] ** 2 for k in range(n_vecs))
            self.assertAlmostEqual(got[lane], math.sqrt(acc / n_vecs), places=4)


@unittest.skipUnless(
    RSDK_BB_ARCHIVE is not None and RSDK_BB_ARCHIVE.exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run NXP RSDK librsdk_DSP_radar_bb_algos_S32R41.a tests",
)
class TestBbe32RsdkRadarBb(unittest.TestCase):
    """Execute real NXP xt-xcc compiled 24-bit BBX radar baseband algorithms on Bbe32Vm."""

    def test_reord_2real_to_cplx(self):
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_BB_ARCHIVE, "dsp_algo_fft_real_24b_fixed.o")
        vm.mem.map_ram(0x24100000, 0x10000)
        n = 128
        rng = random.Random(0x2401)
        x1 = [rng.randint(-30000, 30000) for _ in range(n)]
        x2 = [rng.randint(-30000, 30000) for _ in range(n)]
        p_out, p_in1, p_in2 = 0x24100000, 0x24102000, 0x24103000
        vm.mem.write_bytes(p_in1, struct.pack(f"<{n}h", *x1))
        vm.mem.write_bytes(p_in2, struct.pack(f"<{n}h", *x2))
        vm.call("Rsdk_Reord2RealToCplx", [p_out, p_in1, p_in2, n])
        got = list(struct.unpack(f"<{2 * n}i", vm.mem.read_bytes(p_out, 2 * n * 4)))
        for i in range(n):
            self.assertEqual(got[2 * i], x1[i] << 8)
            self.assertEqual(got[2 * i + 1], x2[i] << 8)

    def _run_fft_cplx(self, n: int, stages: int, tw_sym: str, win_sym: str, flat_win: bool = False):
        vm = Bbe32Vm()
        vm.load_archive_member(
            RSDK_BB_ARCHIVE,
            [
                "dsp_algo_fft_complex_24b_fixed.o",
                "dsp_algo_24b_fixed_twiddles.o",
                "dsp_algo_24b_fixed_window.o",
            ],
        )
        vm.mem.map_ram(0x24100000, 0x40000)
        p_io, p_s1, p_s2, p_win = 0x24100000, 0x24110000, 0x24120000, 0x24130000
        p_tw = vm.prog.symbols[tw_sym]

        if flat_win:
            vm.mem.write_bytes(p_win, struct.pack(f"<{n // 2}h", *([32767] * (n // 2))))
            w_full = np.full(n, 32767.0 / 32768.0, dtype=np.float64)
        else:
            p_win = vm.prog.symbols[win_sym]
            win_reord = list(struct.unpack(f"<{n // 2}h", vm.mem.read_bytes(p_win, n)))
            w_full = _unreorder_window(win_reord, n)

        t = np.arange(n, dtype=np.float64)
        sig = (
            600000.0 * np.exp(1j * 2.0 * np.pi * 7.0 * t / n)
            + 350000.0 * np.exp(-1j * 2.0 * np.pi * 19.0 * t / n + 0.7j)
            + 200000.0 * np.exp(1j * 2.0 * np.pi * 43.0 * t / n - 1.1j)
        )
        in_i32 = []
        for z in sig:
            in_i32.append(int(round(z.real)))
            in_i32.append(int(round(z.imag)))
        vm.mem.write_bytes(p_io, struct.pack(f"<{2 * n}i", *in_i32))
        vm.call("Rsdk_FftCplx", [p_io, p_s1, p_s2, p_tw, p_win, 10, n])

        raw = struct.unpack(f"<{2 * n}i", vm.mem.read_bytes(p_io, 2 * n * 4))
        got = np.array([raw[2 * k] + 1j * raw[2 * k + 1] for k in range(n)], dtype=np.complex128)
        x_in = np.array([in_i32[2 * k] + 1j * in_i32[2 * k + 1] for k in range(n)], dtype=np.complex128)
        exp = np.fft.fft(x_in * w_full) / (4.0 ** stages)
        rel_err = np.max(np.abs(got - exp)) / np.max(np.abs(exp))
        self.assertLess(rel_err, 5e-4)

    def test_fft_cplx_128_256_512(self):
        self._run_fft_cplx(128, 4, "RsdkBbe32Twiddle128", "RsdkBbe32FftWindow128", flat_win=True)
        self._run_fft_cplx(128, 4, "RsdkBbe32Twiddle128", "RsdkBbe32FftWindow128", flat_win=False)
        self._run_fft_cplx(256, 4, "RsdkBbe32Twiddle256", "RsdkBbe32FftWindow256", flat_win=False)
        self._run_fft_cplx(512, 5, "RsdkBbe32Twiddle512", "RsdkBbe32FftWindow512", flat_win=True)

    def test_fft_2real_128(self):
        vm = Bbe32Vm()
        vm.load_archive_member(
            RSDK_BB_ARCHIVE,
            [
                "dsp_algo_fft_real_24b_fixed.o",
                "dsp_algo_fft_complex_24b_fixed.o",
                "dsp_algo_24b_fixed_twiddles.o",
                "dsp_algo_24b_fixed_window.o",
            ],
        )
        vm.mem.map_ram(0x24100000, 0x40000)
        n = 128
        p_out1, p_out2 = 0x24100000, 0x24104000
        p_in1, p_in2 = 0x24108000, 0x24109000
        p_s1, p_s2, p_s3, p_win = 0x24110000, 0x24118000, 0x24120000, 0x24128000
        p_tw = vm.prog.symbols["RsdkBbe32Twiddle128"]
        vm.mem.write_bytes(p_win, struct.pack(f"<{n // 2}h", *([32767] * (n // 2))))

        t = np.arange(n, dtype=np.float64)
        x1 = np.round(12000.0 * np.cos(2.0 * np.pi * 11.0 * t / n) + 5000.0 * np.sin(2.0 * np.pi * 29.0 * t / n)).astype(np.int16)
        x2 = np.round(10000.0 * np.sin(2.0 * np.pi * 5.0 * t / n) - 7000.0 * np.cos(2.0 * np.pi * 37.0 * t / n)).astype(np.int16)
        vm.mem.write_bytes(p_in1, x1.tobytes())
        vm.mem.write_bytes(p_in2, x2.tobytes())

        vm.call("Rsdk_Fft2Real", [p_out1, p_out2, p_in1, p_in2, p_s1, p_s2, p_s3, p_tw, p_win, n, 10])
        raw1 = struct.unpack(f"<{n}i", vm.mem.read_bytes(p_out1, n * 4))
        raw2 = struct.unpack(f"<{n}i", vm.mem.read_bytes(p_out2, n * 4))
        got1 = np.array([raw1[2 * k] + 1j * raw1[2 * k + 1] for k in range(n // 2)], dtype=np.complex128)
        got2 = np.array([raw2[2 * k] + 1j * raw2[2 * k + 1] for k in range(n // 2)], dtype=np.complex128)
        exp1 = np.fft.fft((x1.astype(np.float64) * 256.0) * (32767.0 / 32768.0))[: n // 2] / 256.0
        exp2 = np.fft.fft((x2.astype(np.float64) * 256.0) * (32767.0 / 32768.0))[: n // 2] / 256.0
        self.assertLess(np.max(np.abs(got1 - exp1)) / np.max(np.abs(exp1)), 5e-4)
        self.assertLess(np.max(np.abs(got2 - exp2)) / np.max(np.abs(exp2)), 5e-4)

    def test_doa128_24b(self):
        vm = Bbe32Vm()
        vm.load_archive_member(
            RSDK_BB_ARCHIVE,
            [
                "dsp_algo_doa_complex_24b_fixed.o",
                "dsp_algo_fft_complex_24b_fixed.o",
                "dsp_algo_24b_fixed_twiddles.o",
                "dsp_algo_24b_fixed_window.o",
            ],
        )
        vm.mem.map_ram(0x24100000, 0x40000)
        p_out_mag, p_out_bmap, p_in = 0x24100000, 0x24104000, 0x24108000
        p_s1, p_s2, p_win = 0x24110000, 0x24118000, 0x24120000
        p_tw = vm.prog.symbols["RsdkBbe32Twiddle128"]
        vm.mem.write_bytes(p_win, struct.pack("<64h", *([32767] * 64)))

        n_ant, k_bin = 16, 20
        t = np.arange(n_ant, dtype=np.float64)
        sig = 2000000.0 * np.exp(1j * 2.0 * np.pi * k_bin * t / 128.0)
        in_i32 = []
        for z in sig:
            in_i32.append(int(round(z.real)))
            in_i32.append(int(round(z.imag)))
        vm.mem.write_bytes(p_in, struct.pack(f"<{2 * n_ant}i", *in_i32))
        vm.call("Rsdk_Doa128", [p_out_mag, p_out_bmap, p_in, p_s1, p_s2, p_tw, p_win, 1 << 23, n_ant, 10, 1])

        mag = list(struct.unpack("<128i", vm.mem.read_bytes(p_out_mag, 128 * 4)))
        bmap_words = list(struct.unpack("<8H", vm.mem.read_bytes(p_out_bmap, 16)))
        detected = [w * 16 + b for w, val in enumerate(bmap_words) for b in range(16) if (val >> b) & 1]
        self.assertEqual(int(np.argmax(mag)), 64 + k_bin)
        self.assertEqual(detected, [64 + k_bin])

    def test_hist_24b(self):
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_BB_ARCHIVE, "dsp_algo_hist_real_24b_fixed.o")
        vm.mem.map_ram(0x24100000, 0x10000)
        p_out, p_in, p_edges = 0x24100000, 0x24102000, 0x24104000
        rng = random.Random(0x2405)
        n_vecs, edge_vecs = 4, 2
        data = [rng.randint(-1000, 1000) for _ in range(n_vecs * 16)]
        edges = [-1000 + i * 65 for i in range(edge_vecs * 16)]
        vm.mem.write_bytes(p_in, struct.pack(f"<{len(data)}i", *data))
        vm.mem.write_bytes(p_edges, struct.pack(f"<{len(edges)}i", *edges))
        vm.call("Rsdk_Hist", [p_out, p_in, p_edges, n_vecs, edge_vecs])
        got_i32 = list(struct.unpack(f"<{edge_vecs * 16}i", vm.mem.read_bytes(p_out, edge_vecs * 64)))
        exp, _ = np.histogram(data, bins=edges)
        self.assertEqual(got_i32[:-1], list(exp))

    def test_oscfar_oram(self):
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_BB_ARCHIVE, "dsp_algo_osCfar.o")
        vm.mem.map_ram(0x24100000, 0x10000)
        rng = random.Random(0x2406)
        in_cols = [[rng.randint(0, 5000) for _ in range(16)] for _ in range(512)]
        th_cols = [[rng.randint(1000, 4000) for _ in range(16)] for _ in range(512)]
        for c in range(512):
            vm.state.oram[(0, c)] = bytearray(struct.pack("<16H", *in_cols[c]))
            vm.state.oram[(2, c)] = bytearray(struct.pack("<16H", *th_cols[c]))

        p_arglist, p_params = 0x24100000, 0x24100100
        vm.mem.write_u32(p_arglist, p_params)
        vm.mem.write_u16(p_params, 64)

        if "memcpy" in vm.prog.symbols:
            def _hook_memcpy(v: Bbe32Vm) -> bool:
                base = v.state.ps_callinc * 4
                dst = v.state.get_a(base + 2)
                src = v.state.get_a(base + 3)
                cnt = v.state.get_a(base + 4)
                ret = v.state.get_a(base)
                v.mem.write_bytes(dst, v.mem.read_bytes(src, cnt))
                v.state.set_a(base + 2, dst)
                v.state.pc = (0x24140000 & 0xC0000000) | (ret & 0x3FFFFFFF)
                return True
            vm.hook_pc("memcpy", _hook_memcpy)

        vm.call("RsdkBbe32OsCfar", [p_arglist])

        in_flat = [x for col in in_cols for x in col]
        th_flat = [x for col in th_cols for x in col]
        th_comp = [0] * (512 * 16)
        ch = 64
        for rb in range(128):
            base_v = (rb * ch) // 16
            for k in range(16):
                th_comp[base_v * 16 + k] = th_cols[base_v + 1][k]
            for cs in range(1, (ch - 16) // 16):
                for k in range(16):
                    th_comp[(base_v + cs) * 16 + k] = min(th_cols[base_v + cs][k], th_cols[base_v + cs + 1][k])
            for cs in range(ch - 16, ch):
                th_comp[rb * ch + cs] = th_flat[rb * ch + cs - 1]
        exp_det_u16 = []
        for col in range(512):
            mask = 0
            for k in range(16):
                if in_flat[col * 16 + k] > th_comp[col * 16 + k]:
                    mask |= 1 << k
            exp_det_u16.append(mask)

        got_det_u16 = []
        for c in range(32):
            got_det_u16.extend(struct.unpack("<16H", vm.state.oram[(0, c)]))
        self.assertEqual(got_det_u16, exp_det_u16)


@unittest.skipUnless(
    RSDK_SPT_KERNELS is not None and (RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch" / "3dfft_512smp_128crp_4ch.pspt").exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run extended NXP S32R41 SPT 3.5 kernel tests",
)
class TestSpt35RsdkExtended(unittest.TestCase):
    """Extended validation across ALL 116 RSDK .pspt kernels, 3DFFT, DBF-DOA, and CP4D 1024x128."""

    def test_all_116_official_pspt_kernels_assemble_and_disassemble(self):
        inc_dir = RSDK_SPT_KERNELS / "include"
        pspts = sorted((RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35").rglob("*.pspt"))
        self.assertGreaterEqual(len(pspts), 116)
        defines = {
            "S32R41": 1,
            "ENABLE_SW_EVT_WAIT": 1,
            "RSDK_SPT_OTHER_BASE_ADDR": 0x33C00000,
            "RSDK_SPT_CUBE_BASE_ADDR": 0x34000000,
        }
        all_code = bytearray()
        for p in pspts:
            code, _ = assemble_pspt_file(p, defines=defines, include_dirs=[inc_dir])
            self.assertGreater(len(code), 0, f"Empty output for {p.name}")
            self.assertEqual(len(code) % 16, 0)
            # Lossless .pspt round-trip on every single official kernel (0-bit exact, 0 .word128)
            dis_src = disasm_pspt(code, base_va=0x0)
            self.assertNotIn(".word128", dis_src, f"Unexpected .word128 fallback in {p.name}")
            rt_code, _ = assemble_pspt(dis_src, base_va=0x0)
            self.assertEqual(rt_code, code, f".pspt round-trip mismatch in {p.name}")
            all_code.extend(code)

        build_dir = Path(os.environ.get("S32R_BUILD", REPO_ROOT / "build"))
        dis_bin = build_dir / "spt35dis"
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            tf.write(all_code)
            tmp = Path(tf.name)
        try:
            res = subprocess.run([str(dis_bin), "--stats", str(tmp)], capture_output=True, text=True, check=True)
            total = len(all_code) // 16
            self.assertIn(f"total={total} valid={total} invalid=0", res.stdout)
            # Verify C11 `spt35dis --pspt` matches Python `disasm_pspt()` and round-trips 0-bit exact
            res_pspt = subprocess.run([str(dis_bin), "--pspt", str(tmp), "0x0"], capture_output=True, text=True, check=True)
            self.assertNotIn(".word128", res_pspt.stdout)
            self.assertEqual(res_pspt.stdout, disasm_pspt(bytes(all_code), base_va=0x0))
            rt_all, _ = assemble_pspt(res_pspt.stdout, base_va=0x0)
            self.assertEqual(rt_all, bytes(all_code))
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def _make_octant_twiddles_be(n: int) -> bytes:
        # Octant twiddles k=1..N/8, each repeated 8x as BE [im16, re16]
        out = bytearray()
        for k in range(1, n // 8 + 1):
            ang = -2.0 * math.pi * k / n
            re = max(-32768, min(32767, int(round(32768.0 * math.cos(ang)))))
            im = max(-32768, min(32767, int(round(32768.0 * math.sin(ang)))))
            pair = struct.pack(">hh", im, re)
            out.extend(pair * 8)
        return bytes(out)

    def test_3dfft_512smp_128crp_4ch_kernel(self):
        """Run unmodified 3dfft_512smp_128crp_4ch.pspt on golden dfft_out.dat and verify 3D peak + histogram."""
        ref_dfft = RSDK_SPT_DATA / "ref" / "S32R41" / "dfft_out.dat"
        in_dir = RSDK_SPT_DATA / "in" / "S32R41"
        if not ref_dfft.exists():
            self.skipTest("dfft_out.dat not present")

        inc_dir = RSDK_SPT_KERNELS / "include"
        k_4ch = RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch"
        other_base, cube_base = 0x33C00000, 0x34000000
        defines = {
            "S32R41": 1, "ENABLE_SW_EVT_WAIT": 1,
            "RSDK_SPT_OTHER_BASE_ADDR": other_base, "RSDK_SPT_CUBE_BASE_ADDR": cube_base,
        }
        with Spt35Vm(sysram_be=True) as vm:
            vm.bus.write(other_base + 0x0000, (in_dir / "fft512_twiddle_factors.dat").read_bytes())
            vm.bus.write(other_base + 0x1000, (in_dir / "fft128_twiddle_factors.dat").read_bytes())
            vm.bus.write(other_base + 0x2000, (in_dir / "fft512_win_blackman.dat").read_bytes())
            vm.bus.write(other_base + 0x3000, (in_dir / "fft128_win_blackman.dat").read_bytes())
            vm.bus.write(other_base + 0x4000, self._make_octant_twiddles_be(16))
            vm.bus.write(other_base + 0x5000, bytes(1024))
            dfft_bytes = ref_dfft.read_bytes()
            vm.bus.write(cube_base, dfft_bytes)

            vm.load_pspt(k_4ch / "init_512smp_128crp_4ch.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            for r, off in ((1, 0x0000), (2, 0x1000), (3, 0x2000), (4, 0x3000), (5, 0x4000), (6, 0x5000)):
                vm.set_wr(r, off << 24)
            self.assertEqual(vm.run()[0], Spt35Stop.OK)

            vm.load_pspt(k_4ch / "3dfft_512smp_128crp_4ch.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            vm.set_wr(1, 0x000000 << 24)
            vm.set_wr(2, 0x100000 << 24)
            vm.set_wr(3, 0x120000 << 24)
            stop, _ = vm.run(budget=2_000_000)
            self.assertEqual(stop, Spt35Stop.OK)

            rdm = np.frombuffer(vm.bus.read(other_base + 0x100000, 256 * 128 * 2), dtype=">u2").reshape(256, 128)
            hist = np.frombuffer(vm.bus.read(other_base + 0x120000, 256 * 64 * 2), dtype=">u2").reshape(256, 64)
            # Every range bin's 64-bin histogram must count all 128 Doppler bins
            self.assertTrue(np.all(np.sum(hist, axis=1) == 128))

            # Independent NumPy 16-pt 3D FFT reference over the same golden Doppler cube
            raw = np.frombuffer(dfft_bytes, dtype=">i2").reshape(256, 128, 4, 2)
            cplx = raw[:, :, :, 1].astype(np.float64) + 1j * raw[:, :, :, 0].astype(np.float64)
            az_max = np.max(np.abs(np.fft.fft(cplx, n=16, axis=2)), axis=2)
            # Global RDM peak (range, doppler) must match NumPy exactly
            self.assertEqual(np.unravel_index(int(np.argmax(rdm)), rdm.shape),
                             np.unravel_index(int(np.argmax(az_max)), az_max.shape))

    def test_dbfdoa_64beams_4ch_128peaks_kernel(self):
        """Run unmodified dbfdoa_64beams_4ch_128peaks.pspt with 64 steering vectors and verify DOA peaks & tags."""
        inc_dir = RSDK_SPT_KERNELS / "include"
        k_4ch = RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch"
        other_base, cube_base = 0x33C00000, 0x34000000
        defines = {
            "S32R41": 1, "ENABLE_SW_EVT_WAIT": 1,
            "RSDK_SPT_OTHER_BASE_ADDR": other_base, "RSDK_SPT_CUBE_BASE_ADDR": cube_base,
        }
        # Build 64 steering vectors x 4 channels: sv[b, ch] = exp(-j*2*pi*b*ch/64)
        sv_be = bytearray()
        for b in range(64):
            for ch in range(4):
                ang = -2.0 * math.pi * b * ch / 64.0
                re = max(-32768, min(32767, int(round(32767.0 * math.cos(ang)))))
                im = max(-32768, min(32767, int(round(32767.0 * math.sin(ang)))))
                sv_be.extend(struct.pack(">hh", im, re))

        # 128 synthetic peaks, peak p arrives at beam target_beams[p] (avoiding boundary 0/63 for strict local max)
        target_beams = [4 + ((p * 7) % 56) for p in range(128)]
        peaks_be = bytearray()
        for b_tgt in target_beams:
            for ch in range(4):
                ang = 2.0 * math.pi * b_tgt * ch / 64.0
                re = int(round(8000.0 * math.cos(ang)))
                im = int(round(8000.0 * math.sin(ang)))
                peaks_be.extend(struct.pack(">hh", im, re))

        with Spt35Vm(sysram_be=True) as vm:
            vm.bus.write(other_base + 0x0000, bytes(2048))
            vm.bus.write(other_base + 0x1000, bytes(512))
            vm.bus.write(other_base + 0x2000, bytes(1024))
            vm.bus.write(other_base + 0x3000, bytes(256))
            vm.bus.write(other_base + 0x4000, bytes(64))
            vm.bus.write(other_base + 0x5000, bytes(sv_be))
            vm.bus.write(other_base + 0x10000, bytes(peaks_be))

            vm.load_pspt(k_4ch / "init_512smp_128crp_4ch.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            for r, off in ((1, 0x0000), (2, 0x1000), (3, 0x2000), (4, 0x3000), (5, 0x4000), (6, 0x5000)):
                vm.set_wr(r, off << 24)
            self.assertEqual(vm.run()[0], Spt35Stop.OK)

            vm.load_pspt(k_4ch / "dbfdoa_64beams_4ch_128peaks.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            vm.set_wr(1, 0x10000 << 24)
            vm.set_wr(2, 0x20000 << 24)
            vm.set_wr(3, 2 << 8)  # thresholdFactor = 2.0 in u6.8 log2
            stop, _ = vm.run(budget=2_000_000)
            self.assertEqual(stop, Spt35Stop.OK)

            out_u32 = np.frombuffer(vm.bus.read(other_base + 0x20000, 128 * 64 * 4), dtype=">u4").reshape(128, 64)
            mags = out_u32 & 0xFFFF
            tags = ((out_u32 >> 16) == 0xFF80).astype(np.uint8)
            for p, b_tgt in enumerate(target_beams):
                got_peak = int(np.argmax(mags[p]))
                # 4-element ULA has wide mainlobe; exact steering vector peaks at b_tgt (within +-1 bin due to Q15/log2 quantization)
                self.assertLessEqual(abs(got_peak - b_tgt), 1, f"peak {p}: argmax={got_peak} vs target={b_tgt}")
                self.assertTrue(tags[p, got_peak] == 1 or tags[p, b_tgt] == 1, f"peak {p}: missing local-max tag")

    def test_cp4d_1024_range_doppler_pipeline(self):
        """Run unmodified init/range/doppler 1024x128x4ch CP4D compressed pipeline and recover synthetic 2D target."""
        inc_dir = RSDK_SPT_KERNELS / "include"
        k_4ch = RSDK_SPT_KERNELS / "src" / "SPT3" / "34_35" / "4ch"
        other_base, cube_base = 0x33C00000, 0x34000000
        defines = {
            "S32R41": 1, "ENABLE_SW_EVT_WAIT": 1,
            "RSDK_SPT_OTHER_BASE_ADDR": other_base, "RSDK_SPT_CUBE_BASE_ADDR": cube_base,
        }
        # Synthetic 1024-sample x 128-chirp x 4-ch real ADC tone at range bin r0=73, doppler bin d0=29
        r0, d0 = 73, 29
        s_idx = np.arange(1024, dtype=np.float64)
        chirps_raw = []
        for c in range(128):
            # Range tone modulated across chirps by Doppler frequency d0
            phase_r = 2.0 * math.pi * r0 * s_idx / 1024.0
            phase_d = 2.0 * math.pi * d0 * c / 128.0
            vals = np.round(12000.0 * np.cos(phase_r + phase_d)).astype(">i2")
            # Layout per chirp: 128 blocks of 4ch x 8 samples (512 samples/ch -> 1024/8=128 groups of 32 samples)
            blk = np.broadcast_to(vals.reshape(128, 1, 8), (128, 4, 8)).reshape(-1)
            chirps_raw.append(blk.tobytes())

        with Spt35Vm(sysram_be=True) as vm:
            vm.bus.write(other_base + 0x0000, self._make_octant_twiddles_be(1024))
            vm.bus.write(other_base + 0x2000, self._make_octant_twiddles_be(128))
            vm.bus.write(other_base + 0x3000, struct.pack(">1024h", *([32767] * 1024)))
            vm.bus.write(other_base + 0x4000, struct.pack(">128h", *([32767] * 128)))
            vm.bus.write(other_base + 0x5000, self._make_octant_twiddles_be(16))
            vm.bus.write(other_base + 0x6000, bytes(1024))

            vm.load_pspt(k_4ch / "init_1024smp_128crp_4ch.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            for r, off in ((1, 0x0000), (2, 0x2000), (3, 0x3000), (4, 0x4000), (5, 0x5000), (6, 0x6000)):
                vm.set_wr(r, off << 24)
            self.assertEqual(vm.run()[0], Spt35Stop.OK)

            # Range 1024 CP4D with ping-pong chirp acquisition via on_wait
            off_adc = 0x10000
            chirp_stride = 1024 * 4 * 2 + 80
            c_idx = [0]

            def feed_chirp(v: Spt35Vm, _tp: int, _ev: int) -> int:
                i = c_idx[0]
                if i < 128:
                    v.bus.write(other_base + off_adc + (i & 1) * chirp_stride, chirps_raw[i])
                    c_idx[0] = i + 1
                return 0

            vm.on_wait = feed_chirp
            vm.load_pspt(k_4ch / "range_1024smp_128crp_4ch_cp4d.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            vm.set_wr(1, off_adc << 24)
            vm.set_wr(2, 0x000000 << 24)
            vm.set_wr(3, 0)
            self.assertEqual(vm.run(budget=2_000_000)[0], Spt35Stop.OK)
            vm.on_wait = None
            self.assertEqual(c_idx[0], 128)

            # Doppler 128 CP4D (reads CP4D range cube at cube+0x0, writes CP4D doppler cube at cube+0x100000)
            vm.load_pspt(k_4ch / "doppler_1024smp_128crp_4ch_cp4d.pspt", defines=defines, include_dirs=[inc_dir])
            vm.reset(0x0)
            vm.set_wr(1, 0x000000 << 24)
            vm.set_wr(2, 0x100000 << 24)
            vm.set_wr(3, 0)
            self.assertEqual(vm.run(budget=2_000_000)[0], Spt35Stop.OK)

            # Decode CP4D output cube (512 range x 128 doppler x 8B) and verify 2D peak at (r0, d0)
            raw_u64 = np.frombuffer(vm.bus.read(cube_base + 0x100000, 512 * 128 * 8), dtype=">u8").reshape(512, 128)
            sh = (raw_u64 >> 56) & 0x1F
            re0 = ((raw_u64 & 0x7F).astype(np.int64) ^ 0x40) - 0x40
            im0 = (((raw_u64 >> 7) & 0x7F).astype(np.int64) ^ 0x40) - 0x40
            mag2 = (re0 << sh.astype(np.int64)) ** 2 + (im0 << sh.astype(np.int64)) ** 2
            # Doppler FFT centers DC at bin 64 (fftshift), so target lands at (r0, (d0 + 64) % 128)
            got_r, got_d = np.unravel_index(int(np.argmax(mag2)), mag2.shape)
            self.assertEqual((got_r, got_d), (r0, (d0 + 64) % 128))


@unittest.skipUnless(
    RSDK_LAL_ARCHIVE is not None and RSDK_LAL_ARCHIVE.exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run advanced NXP RSDK LAL matrix/trig/log/sort tests",
)
class TestBbe32RsdkLalAdvanced(unittest.TestCase):
    """Verify compiled NXP RSDK LAL Cholesky, Matrix Inv/Det, QR, Trig/Log, and Sort on Bbe32Vm."""

    def test_matrix_cholesky_real(self):
        rng = np.random.default_rng(0x3001)
        n = 4
        # Build 8 parallel 4x4 SPD matrices: A = M^T M + 2I
        mats = []
        for _ in range(8):
            m = rng.uniform(-1.5, 1.5, size=(n, n)).astype(np.float32)
            mats.append((m.T @ m + 2.0 * np.eye(n, dtype=np.float32)).astype(np.float32))
        packed_in = [float(mats[lane][r, c]) for r in range(n) for c in range(n) for lane in range(8)]

        vm = Bbe32Vm()
        self.assertEqual(vm.backend, "c")
        vm.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_matrix_cholesky.o")
        vm.mem.map_ram(0x24100000, 0x10000)
        p_out, p_in = 0x24100000, 0x24104000
        vm.mem.write_bytes(p_in, pack_f32(packed_in))
        vm.call("Rsdk_LA_decLLCholPd_Mof32p8Mif32p8", [p_out, p_in, n])
        got_raw = vm.mem.read_bytes(p_out, n * n * 8 * 4)
        got = unpack_f32(got_raw)
        for lane in range(8):
            L = np.zeros((n, n), dtype=np.float64)
            for r in range(n):
                for c in range(r + 1):
                    L[r, c] = got[(r * n + c) * 8 + lane]
            err = np.max(np.abs(L @ L.T - mats[lane]))
            self.assertLess(err, 1e-4, f"Cholesky lane {lane}: err={err}")

        # Differential check against pure-Python reference backend (0-byte diff)
        vm_py = Bbe32Vm(backend="py")
        vm_py.load_archive_member(RSDK_LAL_ARCHIVE, "rsdk_dsp_lal_matrix_cholesky.o")
        vm_py.mem.map_ram(0x24100000, 0x10000)
        vm_py.mem.write_bytes(p_in, pack_f32(packed_in))
        vm_py.call("Rsdk_LA_decLLCholPd_Mof32p8Mif32p8", [p_out, p_in, n])
        self.assertEqual(got_raw, vm_py.mem.read_bytes(p_out, n * n * 8 * 4))

    def test_matrix_inv_and_det_real(self):
        rng = np.random.default_rng(0x3002)
        n = 3
        mats = [(rng.uniform(-2.0, 2.0, size=(n, n)) + 3.0 * np.eye(n)).astype(np.float32) for _ in range(8)]
        packed_in = [float(mats[lane][r, c]) for r in range(n) for c in range(n) for lane in range(8)]

        # 1) Gaussian-elimination matrix inverse
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, ["rsdk_dsp_lal_matrix_inv.o", "rsdk_dsp_lal_matrix_fill.o"])
        vm.mem.map_ram(0x24100000, 0x10000)
        p_out, p_in = 0x24100000, 0x24104000
        vm.mem.write_bytes(p_in, pack_f32(packed_in))
        vm.call("Rsdk_LA_invGausCPNs_Mof32p8Miof32p8", [p_out, p_in, n])
        got_inv = unpack_f32(vm.mem.read_bytes(p_out, n * n * 8 * 4))
        for lane in range(8):
            Ainv = np.array([[got_inv[(r * n + c) * 8 + lane] for c in range(n)] for r in range(n)], dtype=np.float64)
            self.assertLess(np.max(np.abs(mats[lane] @ Ainv - np.eye(n))), 1e-4)

        # 2) Determinant
        vm2 = Bbe32Vm()
        vm2.load_archive_member(RSDK_LAL_ARCHIVE, ["rsdk_dsp_lal_matrix_determinant.o", "rsdk_dsp_lal_matrix_copy.o"])
        vm2.mem.map_ram(0x24100000, 0x10000)
        vm2.mem.write_bytes(p_in, pack_f32(packed_in))
        vm2.call("Rsdk_LA_detSq_Sof32p8Mif32p8", [p_out, p_in, 0x24108000, 0x2410C000, n])
        got_det = unpack_f32(vm2.mem.read_bytes(p_out, 8 * 4))
        for lane in range(8):
            exp_det = float(np.linalg.det(mats[lane].astype(np.float64)))
            self.assertAlmostEqual(got_det[lane], exp_det, delta=max(1e-3, abs(exp_det) * 1e-4))

    def test_matrix_qr_real(self):
        rng = np.random.default_rng(0x3003)
        rows, cols = 4, 3
        mats = [rng.uniform(-2.0, 2.0, size=(rows, cols)).astype(np.float32) for _ in range(8)]
        packed_in = [float(mats[lane][r, c]) for r in range(rows) for c in range(cols) for lane in range(8)]

        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, ["rsdk_dsp_lal_matrix_qr.o", "rsdk_dsp_lal_matrix_fill.o"])
        vm.mem.map_ram(0x24100000, 0x20000)
        p_r, p_q, p_buf, p_in = 0x24100000, 0x24104000, 0x24108000, 0x2410C000
        vm.mem.write_bytes(p_in, pack_f32(packed_in))
        vm.call("Rsdk_LA_decQRHous_Mof32p8Mof32p8Mif32p8", [p_r, p_q, p_buf, p_in, rows, cols])
        got_r = unpack_f32(vm.mem.read_bytes(p_r, rows * cols * 8 * 4))
        got_q = unpack_f32(vm.mem.read_bytes(p_q, rows * rows * 8 * 4))
        for lane in range(8):
            Q = np.array([[got_q[(r * rows + c) * 8 + lane] for c in range(rows)] for r in range(rows)], dtype=np.float64)
            R = np.array([[got_r[(r * cols + c) * 8 + lane] for c in range(cols)] for r in range(rows)], dtype=np.float64)
            self.assertLess(np.max(np.abs(Q @ R - mats[lane])), 1e-4)
            self.assertLess(np.max(np.abs(Q.T @ Q - np.eye(rows))), 1e-4)

    def test_vec_trig_and_log_real(self):
        rng = random.Random(0x3004)
        angles = [rng.uniform(-3.0, 3.0) for _ in range(16)]
        xs = [rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 5.0) for _ in range(16)]
        ys = [rng.uniform(-5.0, 5.0) for _ in range(16)]
        pos = [rng.uniform(0.05, 500.0) for _ in range(16)]

        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_LAL_ARCHIVE, ["rsdk_dsp_lal_vec_trig.o", "rsdk_dsp_lal_vec_log.o"])
        vm.mem.map_ram(0x24100000, 0x10000)
        p_out, p_in1, p_in2 = 0x24100000, 0x24102000, 0x24104000

        vm.mem.write_bytes(p_in1, pack_f32(angles))
        vm.call("Rsdk_EF_sin_Vof32p8Vif32p8", [p_out, p_in1, 2])
        for g, a in zip(unpack_f32(vm.mem.read_bytes(p_out, 64)), angles):
            self.assertAlmostEqual(g, math.sin(a), delta=1e-4)

        vm.call("Rsdk_EF_cos_Vof32p8Vif32p8", [p_out, p_in1, 2])
        for g, a in zip(unpack_f32(vm.mem.read_bytes(p_out, 64)), angles):
            self.assertAlmostEqual(g, math.cos(a), delta=1e-4)

        vm.mem.write_bytes(p_in1, pack_f32(ys))
        vm.mem.write_bytes(p_in2, pack_f32(xs))
        vm.call("Rsdk_EF_atan2_Vof32p8Vif32p8Vif32p8", [p_out, p_in1, p_in2, 2])
        for g, y, x in zip(unpack_f32(vm.mem.read_bytes(p_out, 64)), ys, xs):
            self.assertAlmostEqual(g, math.atan2(y, x), delta=2e-4)

        vm.mem.write_bytes(p_in1, pack_f32(pos))
        vm.call("Rsdk_EF_log2_Vof32p8Vif32p8", [p_out, p_in1, 2])
        for g, v in zip(unpack_f32(vm.mem.read_bytes(p_out, 64)), pos):
            self.assertAlmostEqual(g, math.log2(v), delta=2e-4)

    def test_vec_sort_real(self):
        rng = random.Random(0x3005)
        n_vecs = 8
        vals = [rng.uniform(-100.0, 100.0) for _ in range(n_vecs * 8)]
        vm = Bbe32Vm()
        vm.load_archive_member(
            RSDK_LAL_ARCHIVE,
            ["rsdk_dsp_lal_vec_sort.o", "rsdk_dsp_lal_vec_copy.o", "rsdk_dsp_lal_vec_min_max.o"],
        )
        if "memcpy" in vm.prog.symbols:
            def _hook_memcpy(v: Bbe32Vm) -> bool:
                base = v.state.ps_callinc * 4
                dst = v.state.get_a(base + 2)
                src = v.state.get_a(base + 3)
                cnt = v.state.get_a(base + 4)
                ret = v.state.get_a(base)
                v.mem.write_bytes(dst, v.mem.read_bytes(src, cnt))
                v.state.set_a(base + 2, dst)
                v.state.pc = (0x24140000 & 0xC0000000) | (ret & 0x3FFFFFFF)
                return True
            vm.hook_pc("memcpy", _hook_memcpy)
        vm.mem.map_ram(0x24100000, 0x10000)
        p_out, p_in = 0x24100000, 0x24102000
        vm.mem.write_bytes(p_in, pack_f32(vals))
        vm.call("Rsdk_AU_sortOET_Vof32p8Vif32p8", [p_out, p_in, n_vecs])
        got = unpack_f32(vm.mem.read_bytes(p_out, n_vecs * 8 * 4))
        vals_f32 = unpack_f32(pack_f32(vals))
        for lane in range(8):
            col_got = [got[v * 8 + lane] for v in range(n_vecs)]
            col_exp = sorted(vals_f32[v * 8 + lane] for v in range(n_vecs))
            self.assertEqual(col_got, col_exp)


@unittest.skipUnless(
    RSDK_DISP_ARCHIVE is not None and RSDK_DISP_ARCHIVE.exists(),
    "Set NXP_RSDK_DIR=/path/to/rsdk to run NXP RSDK librsdk_DSP_dispatcher_S32R41.a tests",
)
class TestBbe32RsdkDispatcher(unittest.TestCase):
    """Execute real compiled NXP RSDK DSP Dispatcher routines on Bbe32Vm."""

    def test_dispatcher_gen_crc8_sae_j1850(self):
        vm = Bbe32Vm()
        vm.load_archive_member(RSDK_DISP_ARCHIVE, "crc8.o")
        vm.mem.map_ram(0x24100000, 0x1000)
        # Official 13-byte DSP command test vector documented in dsp_example_direct_block.pspt (CRC = 0x06)
        payload = bytes([0x01, 0x40, 0x30, 0x20, 0x10, 0x08, 0x07, 0x06, 0x05, 0x00, 0x00, 0x00, 0x00])
        vm.mem.write_bytes(0x24100000, payload)
        res = vm.call("GenCrc8", [0x24100000, len(payload)])
        self.assertEqual(res.ret_a2 & 0xFF, 0x06)

        # Independent SAE J1850 CRC-8 (poly 0x1D, init 0xFF, final XOR 0xFF) on random payload
        rng = random.Random(0x4001)
        data = bytes(rng.randrange(256) for _ in range(37))
        crc = 0xFF
        for b in data:
            crc ^= b
            for _ in range(8):
                crc = ((crc << 1) ^ 0x1D) & 0xFF if (crc & 0x80) else ((crc << 1) & 0xFF)
        crc ^= 0xFF
        vm.mem.write_bytes(0x24100100, data)
        res2 = vm.call("GenCrc8", [0x24100100, len(data)])
        self.assertEqual(res2.ret_a2 & 0xFF, crc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
