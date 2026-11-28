# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""ConnX BBE32EP 256-bit SIMD (16x16b, 8xf32 / 4xcf32, 4x64b), 16x40b accumulators, align, and vbool ops."""

from __future__ import annotations

import math
import struct
from typing import Callable

from .flix import BundleTx
from .ir import Instruction, SlotOp
from .memory import Memory
from .ops_core import parse_imm, reg_a, reg_b
from .ops_fp import (
    FP_CONST_TABLE,
    f32_fma,
    f32_trunc_to_i32,
    f32_trunc_to_u32,
    reg_v,
    reg_vb,
    xt_addexp_bits,
    xt_addexpm_bits,
    xt_div0_bits,
    xt_divn_bits,
    xt_mkdadj_bits,
    xt_mksadj_bits,
    xt_nexp01_bits,
    xt_recip0_bits,
    xt_rsqrt0_bits,
    xt_sqrt0_bits,
)
from .state import Bbe32State, f32_to_u32, s16, s32, s40, sat16, sat40, u16, u32, u32_to_f32

Handler = Callable[[Bbe32State, Memory, Instruction, SlotOp, BundleTx], None]


def reg_u(op: str) -> int:
    if not op.startswith("u"):
        raise ValueError(f"Expected valign register u0..u3, got {op!r}")
    return int(op[1:])


def reg_s(op: str) -> int:
    if not op.startswith("s"):
        raise ValueError(f"Expected vsa register s0..s7, got {op!r}")
    return int(op[1:])


def reg_wv(op: str) -> int:
    if not op.startswith("wv"):
        raise ValueError(f"Expected wvec register wv0..wv3, got {op!r}")
    return int(op[2:])


# ---------------------------------------------------------------------------
# Constant selection patterns for bbe_selnx16i (indices into 32 halfwords: a[0..15], b[16..31])
# Verified against Cadence ConnX BBE32EP & NXP RSDK librsdk_DSP_lal.a!
# ---------------------------------------------------------------------------

def _w32_to_h16(w_indices: list[int]) -> tuple[int, ...]:
    out: list[int] = []
    for w in w_indices:
        out.append(2 * w)
        out.append(2 * w + 1)
    return tuple(out)


# Each entry maps sel_imm -> 16 element source indices in [0..31] (0..15 = lo/vt, 16..31 = hi/vs)
_SELNX16I_TABLE: dict[int, tuple[int, ...]] = {
    # 16-bit rotate / deinterleave / interleave patterns (verified via RSDK Hist, LAL, FFT, Mag2!)
    0:  (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),      # BBE_SELI_ROTATE_RIGHT_1
    1:  (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),   # even 16b from lo,hi
    2:  (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31),   # odd 16b from lo,hi
    3:  (0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),      # interleave lo 16b
    4:  (8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31), # interleave hi 16b
    5:  tuple((i + 1) for i in range(16)),
    8:  tuple((i + 2) for i in range(16)),
    # BBE_SELI_EXTRACT_1_OF_2_OFF_0
    11: (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
    12: (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31),   # BBE_SELI_EXTRACT_1_OF_2_OFF_1
    17: tuple((i + 8) for i in range(16)),
    # 64-bit interleave / deinterleave / 4-of-8 extract patterns
    22: _w32_to_h16([0, 1, 8, 9, 2, 3, 10, 11]),                       # interleave lo 64-bit
    # 32-bit deinterleave even/odd
    23: _w32_to_h16([0, 2, 4, 6, 8, 10, 12, 14]),                      # BBE_DSELN_I_DEINTERLEAVE_EVEN_32
    24: _w32_to_h16([1, 3, 5, 7, 9, 11, 13, 15]),                      # BBE_DSELN_I_DEINTERLEAVE_ODD_32
    # 4-of-8 extract patterns
    25: (0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27),    # BBE_SELI_16B_EXTRACT_4_OF_8_OFF_0
    26: (4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31),  # BBE_SELI_16B_EXTRACT_4_OF_8_OFF_4
    # 16-bit even/odd duplicate patterns
    29: (0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14),
    30: (1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15),
    # 32-bit interleave low / high
    32: _w32_to_h16([0, 8, 1, 9, 2, 10, 3, 11]),
    33: _w32_to_h16([4, 12, 5, 13, 6, 14, 7, 15]),
    36: _w32_to_h16([0, 1, 2, 3, 8, 9, 10, 11]),
    37: _w32_to_h16([4, 5, 6, 7, 12, 13, 14, 15]),
    38: _w32_to_h16([2, 3, 6, 7, 10, 11, 14, 15]),
    43: _w32_to_h16([7, 8, 9, 10, 11, 12, 13, 14]),                     # BBE_SELI_32B_ROTATE_LEFT_1
    44: _w32_to_h16([4, 4, 5, 5, 6, 6, 7, 7]),
    45: _w32_to_h16([0, 1, 2, 3, 4, 5, 6, 7]),
    # Half extract patterns (verified via Rsdk_FftCplx Stage 3!)
    49: (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23),      # BBE_SELI_EXTRACT_LO_HALVES
    50: (8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31), # BBE_SELI_EXTRACT_HI_HALVES
}

# Dual-output selection patterns for bbe_dselnx16i & bbx_dselnx24s0/s1: imm -> (hi_pat, lo_pat)
_DSELNX16I_TABLE: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
    # 0: BBE_DSELI_DEINTERLEAVE_1 (lo=even 1s, hi=odd 1s)
    0: (
        (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31),
        (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
    ),
    # 1: BBE_DSELI_DEINTERLEAVE_4 (lo=even 4s, hi=odd 4s)
    1: (
        (4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31),
        (0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27),
    ),
    # 2: BBE_DSELI_DEINTERLEAVE_8 (lo=lo halves, hi=hi halves)
    2: (
        (8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31),
        (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23),
    ),
    # 3: BBE_DSELI_DEINTERLEAVE_2 (verified via Rsdk_FftCplx stage 4 & Rsdk_LA_rms!)
    3: (
        (2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31),
        (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29),
    ),
    # 4: BBE_DSELI_INTERLEAVE_1 (verified via Rsdk_FftCplx stage 1 & Rsdk_Reord2RealToCplx!)
    4: (
        (8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31),
        (0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
    ),
    # 5: BBE_DSELI_INTERLEAVE_2 (interleave 2-element complex pairs)
    5: (
        (8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31),
        (0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23),
    ),
    # 6: BBE_DSELI_INTERLEAVE_4 (verified via Rsdk_FftCplx stage 3!)
    6: (
        (8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31),
        (0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23),
    ),
    # 7: BBE_DSELI_INTERLEAVE_8
    7: (
        (8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31),
        (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23),
    ),
}


def _shfl_nx16i(h: list[int], mode: int) -> list[int]:
    """BBE_SHFLNX16I(v, mode): fixed butterfly / deinterleave / rotate / reverse permutations."""
    if mode == 0:
        # 16-bit deinterleave: even halfwords then odd halfwords
        return [h[2 * i] for i in range(8)] + [h[2 * i + 1] for i in range(8)]
    if mode == 1:
        # 64-bit rotate right by 1 (moves 64-bit lane 1 -> lane 0)
        return h[4:16] + h[0:4]
    if mode == 2:
        # 32-bit deinterleave
        return [h[4 * i + k] for i in range(4) for k in (0, 1)] + [h[4 * i + k] for i in range(4) for k in (2, 3)]
    if mode == 3:
        # 64-bit deinterleave
        return h[0:4] + h[8:12] + h[4:8] + h[12:16]
    if mode == 4:
        # Swap adjacent 16-bit lanes
        return [h[i ^ 1] for i in range(16)]
    if mode == 5:
        # Swap adjacent 32-bit lanes
        return [h[i ^ 2] for i in range(16)]
    if mode == 6:
        # Swap adjacent 64-bit lanes
        return [h[i ^ 4] for i in range(16)]
    if mode == 7:
        # Swap 128-bit halves
        return [h[i ^ 8] for i in range(16)]
    if mode == 20:
        # BBE_SHFLI_REVERSE_1
        return list(reversed(h))
    raise ValueError(f"Unsupported bbe_shflnx16i mode={mode}")


def _mulmn_eval(a: list[float], b: list[float], s2: int, m4: int) -> list[float]:
    """Core partial complex FP32 multiply across (s2, m4) modes."""
    out = [0.0] * 8
    sel_a0 = (m4 >> 1) & 1
    sel_b0 = m4 & 1
    sel_a1 = (m4 >> 3) & 1
    sel_b1 = (m4 >> 2) & 1
    neg0 = bool(s2 & 1)
    neg1 = bool(s2 & 2)
    for k in range(4):
        base = 2 * k
        p0 = a[base + sel_a0] * b[base + sel_b0]
        p1 = a[base + sel_a1] * b[base + sel_b1]
        out[base] = -p0 if neg0 else p0
        out[base + 1] = -p1 if neg1 else p1
    return out


def register_bbe_ops(table: dict[str, Handler]) -> None:
    """Populate dispatch table with ConnX BBE32EP vector, accumulator, align, and vbool ops."""

    # =====================================================================
    # 1. Scalar slot-1 loads & modular add
    # =====================================================================
    def op_l32i_s1(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_u32(addr))

    def op_l16si_s1(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_s16(addr))

    def op_addmod16u(st, mem, insn, slot, tx):
        # Modular / saturating 16-bit unsigned add used in circular indexing
        res = (st.get_a(reg_a(slot.operands[1])) + st.get_a(reg_a(slot.operands[2]))) & 0xFFFF
        tx.set_a(reg_a(slot.operands[0]), res)

    table["bbe_l32i_n_s1"] = op_l32i_s1
    table["bbe_l16si_s1"] = op_l16si_s1
    table["bbe_addmod16u"] = op_addmod16u

    # =====================================================================
    # 2. Vector Memory Loads & Stores (256b full, 64b 4x64, 32b lpnx16/spnx16, aligned & unaligned)
    # =====================================================================
    def make_vload(mode: str, nbytes: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            vd = reg_v(slot.operands[0])
            ra = reg_a(slot.operands[1])
            base = st.get_a(ra)
            if mode == "i":
                off = parse_imm(slot.operands[2])
                addr = u32(base + off)
            elif mode == "ip":
                off = parse_imm(slot.operands[2])
                addr = base
                tx.set_a(ra, u32(base + off))
            elif mode == "x":
                off = s32(st.get_a(reg_a(slot.operands[2])))
                addr = u32(base + off)
            elif mode == "xp":
                off = s32(st.get_a(reg_a(slot.operands[2])))
                addr = base
                tx.set_a(ra, u32(base + off))
            else:
                raise ValueError(mode)
            raw = mem.read_bytes(addr, nbytes)
            if nbytes == 32:
                tx.set_v_bytes(vd, raw)
            elif nbytes == 8:
                # 64-bit load into low 8 bytes (broadcast or zero-extend? keep lane 0..1 intact, zero upper)
                buf = bytearray(32)
                buf[:8] = raw
                tx.set_v_bytes(vd, buf)
            elif nbytes == 4:
                # 32-bit scalar/complex16 load into lane 0 (bytes [0:4])
                tx.set_f32_bits(vd, struct.unpack("<I", raw)[0])
        return fn

    def make_vstore(mode: str, nbytes: int, pred: str | None = None) -> Handler:
        def fn(st, mem, insn, slot, tx):
            vs = reg_v(slot.operands[0])
            ra = reg_a(slot.operands[1])
            base = st.get_a(ra)
            if mode == "i":
                off = parse_imm(slot.operands[2])
                addr = u32(base + off)
            elif mode == "ip":
                off = parse_imm(slot.operands[2])
                addr = base
                tx.set_a(ra, u32(base + off))
            elif mode == "x":
                off = s32(st.get_a(reg_a(slot.operands[2])))
                addr = u32(base + off)
            elif mode == "xp":
                off = s32(st.get_a(reg_a(slot.operands[2])))
                addr = base
                tx.set_a(ra, u32(base + off))
            else:
                raise ValueError(mode)

            if pred is None:
                tx.write_mem(addr, bytes(st.v[vs][:nbytes]))
            else:
                vb = st.vb[reg_vb(slot.operands[3])]
                cur = bytearray(mem.read_bytes(addr, 32))
                for lane in range(16):
                    bit = (vb >> lane) & 1
                    take = (bit == 1) if pred == "t" else (bit == 0)
                    if take:
                        cur[2 * lane : 2 * lane + 2] = st.v[vs][2 * lane : 2 * lane + 2]
                tx.write_mem(addr, bytes(cur))
        return fn

    # Full 32-byte vector load/store
    table["bbe_lvnx16_i"] = make_vload("i", 32)
    table["bbe_lvnx16_i_n"] = make_vload("i", 32)
    table["bbe_lvnx16_ip"] = make_vload("ip", 32)
    table["bbe_lvnx16_x"] = make_vload("x", 32)
    table["bbe_lvnx16_xp"] = make_vload("xp", 32)
    table["bbe_svnx16_i"] = make_vstore("i", 32)
    table["bbe_svnx16_i_n"] = make_vstore("i", 32)
    table["bbe_svnx16_ip"] = make_vstore("ip", 32)
    table["bbe_svnx16_x"] = make_vstore("x", 32)
    table["bbe_svnx16_xp"] = make_vstore("xp", 32)
    table["bbe_svnx16t_i"] = make_vstore("i", 32, pred="t")
    table["bbe_svnx16f_i"] = make_vstore("i", 32, pred="f")
    table["bbe_svnx16t_x"] = make_vstore("x", 32, pred="t")
    table["bbe_svnx16f_x"] = make_vstore("x", 32, pred="f")

    def op_lvnx16f_i(st, mem, insn, slot, tx):
        vd = reg_v(slot.operands[0])
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        vb = st.vb[reg_vb(slot.operands[3])]
        loaded = mem.read_bytes(addr, 32)
        cur = bytearray(st.v[vd])
        for lane in range(16):
            if ((vb >> lane) & 1) == 0:
                cur[2 * lane : 2 * lane + 2] = loaded[2 * lane : 2 * lane + 2]
        tx.set_v_bytes(vd, cur)

    table["bbe_lvnx16f_i"] = op_lvnx16f_i

    # 64-bit (4x64 scalar lane 0) load/store
    table["bbe_lsn_4x64_i"] = make_vload("i", 8)
    table["bbe_lsn_4x64_ip"] = make_vload("ip", 8)
    table["bbe_ssn_4x64_i"] = make_vstore("i", 8)
    table["bbe_ssn_4x64_ip"] = make_vstore("ip", 8)

    # 32-bit (pair of i16 / 1 f32 / 1 cplx_i16) load/store
    table["bbe_lpnx16_i"] = make_vload("i", 4)
    table["bbe_lpnx16_ip"] = make_vload("ip", 4)
    table["bbe_lpnx16_x"] = make_vload("x", 4)
    table["bbe_lpnx16_xp"] = make_vload("xp", 4)
    table["bbe_spnx16_i"] = make_vstore("i", 4)
    table["bbe_spnx16_ip"] = make_vstore("ip", 4)
    table["bbe_spnx16_x"] = make_vstore("x", 4)
    table["bbe_spnx16_xp"] = make_vstore("xp", 4)

    # Alignment load/store stream (valign u0..u3)
    def op_lalign_i(st, mem, insn, slot, tx):
        ru = reg_u(slot.operands[0])
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        aligned = addr & ~31
        tx.set_u(ru, mem.read_bytes(aligned, 32), addr & 31)

    def op_lalign_ip(st, mem, insn, slot, tx):
        ru = reg_u(slot.operands[0])
        ra = reg_a(slot.operands[1])
        base = st.get_a(ra)
        aligned = base & ~31
        tx.set_u(ru, mem.read_bytes(aligned, 32), base & 31)
        tx.set_a(ra, u32(base + parse_imm(slot.operands[2])))

    def op_lanx16_ip(st, mem, insn, slot, tx):
        # bbe_lanx16_ip vd, u, a_ptr: unaligned 32-byte priming load (advances ptr by 32)
        vd = reg_v(slot.operands[0])
        ru = reg_u(slot.operands[1])
        ra = reg_a(slot.operands[2])
        ptr = st.get_a(ra)
        off = ptr & 31
        aligned_next = (ptr & ~31) + 32
        hi = mem.read_bytes(aligned_next, 32)
        if off == 0:
            tx.set_v_bytes(vd, st.u[ru])
        else:
            tx.set_v_bytes(vd, bytes(st.u[ru][off:]) + hi[:off])
        tx.set_u(ru, hi, off)
        tx.set_a(ra, u32(ptr + 32))

    def op_lavnx16_xp(st, mem, insn, slot, tx):
        # bbe_lavnx16_xp vd, u, a_ptr, a_len (variable-length unaligned load, advances ptr by len)
        vd = reg_v(slot.operands[0])
        ru = reg_u(slot.operands[1])
        ra = reg_a(slot.operands[2])
        rlen = reg_a(slot.operands[3])
        ptr = st.get_a(ra)
        nbytes = st.get_a(rlen) & 0xFFFFFFFF
        raw = mem.read_bytes(ptr, 32)
        tx.set_v_bytes(vd, raw)
        tx.set_u(ru, mem.read_bytes((ptr + nbytes) & ~31, 32), (ptr + nbytes) & 31)
        tx.set_a(ra, u32(ptr + nbytes))

    def op_salign_i(st, mem, insn, slot, tx):
        ru = reg_u(slot.operands[0])
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_u(ru, bytes(32), addr & 31)

    def op_savnx16_xp(st, mem, insn, slot, tx):
        # Variable-length unaligned store of min(len, 32) bytes at ptr, advancing ptr by len
        vs = reg_v(slot.operands[0])
        ru = reg_u(slot.operands[1])
        ra = reg_a(slot.operands[2])
        rlen = reg_a(slot.operands[3])
        ptr = st.get_a(ra)
        nbytes = min(32, max(0, s32(st.get_a(rlen))))
        if nbytes > 0:
            tx.write_mem(ptr, bytes(st.v[vs][:nbytes]))
        tx.set_a(ra, u32(ptr + nbytes))

    table["bbe_lalign_i"] = op_lalign_i
    table["bbe_lalign_ip"] = op_lalign_ip
    table["bbe_lanx16_ip"] = op_lanx16_ip
    table["bbe_lavnx16_xp"] = op_lavnx16_xp
    table["bbe_salign_i"] = op_salign_i
    table["bbe_savnx16_xp"] = op_savnx16_xp

    # Boolean vector loads/stores (16-bit full, 8-bit _2, 4-bit _4)
    def op_lbn_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_vb(reg_vb(slot.operands[0]), mem.read_u16(addr))

    def op_lbn_2_i(st, mem, insn, slot, tx):
        # Load 8-bit vboolN_2 -> expand bit i into bit pair 0x3 << (2*i)
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        raw = mem.read_u8(addr)
        mask = 0
        for i in range(8):
            if (raw >> i) & 1:
                mask |= 0x3 << (2 * i)
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    def op_lbn_4_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_vb(reg_vb(slot.operands[0]), mem.read_u8(addr))

    def op_sbn_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, struct.pack("<H", st.vb[reg_vb(slot.operands[0])]))

    def op_sbn_ip(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        tx.write_mem(addr, struct.pack("<H", st.vb[reg_vb(slot.operands[0])]))
        tx.set_a(ra, u32(addr + parse_imm(slot.operands[2])))

    def _pack_vbool_n2(vb_val: int) -> int:
        out = 0
        for i in range(8):
            if (vb_val >> (2 * i)) & 1:
                out |= 1 << i
        return out

    def op_sbn_2_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, bytes([_pack_vbool_n2(st.vb[reg_vb(slot.operands[0])])]))

    def op_sbn_2_ip(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        tx.write_mem(addr, bytes([_pack_vbool_n2(st.vb[reg_vb(slot.operands[0])])]))
        tx.set_a(ra, u32(addr + parse_imm(slot.operands[2])))

    table["bbe_lbn_i"] = op_lbn_i
    table["bbe_lbn_2_i"] = op_lbn_2_i
    table["bbe_lbn_4_i"] = op_lbn_4_i
    table["bbe_sbn_i"] = op_sbn_i
    table["bbe_sbn_ip"] = op_sbn_ip
    table["bbe_sbn_2_i"] = op_sbn_2_i
    table["bbe_sbn_2_ip"] = op_sbn_2_ip

    # =====================================================================
    # 3. Vector Moves, Broadcasts, Extracts, Selects, Shuffles
    # =====================================================================
    table["bbe_movvv"] = lambda st, mem, insn, slot, tx: tx.set_v_bytes(reg_v(slot.operands[0]), st.v[reg_v(slot.operands[1])])
    table["bbe_movww"] = lambda st, mem, insn, slot, tx: tx.set_wv(reg_wv(slot.operands[0]), st.wv[reg_wv(slot.operands[1])])
    table["bbe_movvint16"] = lambda st, mem, insn, slot, tx: tx.set_v_i16(reg_v(slot.operands[0]), [s16(parse_imm(slot.operands[1]))] * 16)
    table["bbe_movvint32"] = lambda st, mem, insn, slot, tx: tx.set_v_i32(reg_v(slot.operands[0]), [s32(parse_imm(slot.operands[1]))] * 8)
    table["bbe_movpint16"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), parse_imm(slot.operands[1]) & 0xFFFF)
    table["bbe_movva16"] = lambda st, mem, insn, slot, tx: tx.set_v_u16(reg_v(slot.operands[0]), [st.get_a(reg_a(slot.operands[1])) & 0xFFFF] * 16)
    table["bbe_movva16c"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(reg_v(slot.operands[0]), [st.get_a(reg_a(slot.operands[1]))] * 8)
    table["bbe_movwint40"] = lambda st, mem, insn, slot, tx: tx.set_wv(reg_wv(slot.operands[0]), [parse_imm(slot.operands[1])] * 16)
    table["bbe_movwa32"] = lambda st, mem, insn, slot, tx: tx.set_wv(reg_wv(slot.operands[0]), [s32(st.get_a(reg_a(slot.operands[1])))] * 16)
    table["bbe_movsva64"] = lambda st, mem, insn, slot, tx: tx.set_v_u64(
        reg_v(slot.operands[0]),
        [(st.get_a(reg_a(slot.operands[1])) | (st.get_a(reg_a(slot.operands[2])) << 32))] * 4,
    )

    # Extract lane 0 from vector into AR
    table["bbe_movav16"] = lambda st, mem, insn, slot, tx: tx.set_a(reg_a(slot.operands[0]), s16(st.get_v_u16(reg_v(slot.operands[1]))[0]))
    table["bbe_movav16_s2"] = table["bbe_movav16"]
    table["bbe_movavu16_s2"] = lambda st, mem, insn, slot, tx: tx.set_a(reg_a(slot.operands[0]), st.get_v_u16(reg_v(slot.operands[1]))[0])
    table["bbe_movav16c"] = lambda st, mem, insn, slot, tx: tx.set_a(reg_a(slot.operands[0]), st.get_v_u32(reg_v(slot.operands[1]))[0])
    table["bbe_movav16c_s2"] = table["bbe_movav16c"]

    table["bbe_extrnx16"] = lambda st, mem, insn, slot, tx: tx.set_a(
        reg_a(slot.operands[0]),
        s16(st.get_v_u16(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 15]),
    )
    table["bbe_extranx16"] = lambda st, mem, insn, slot, tx: tx.set_a(
        reg_a(slot.operands[0]),
        s16(st.get_v_u16(reg_v(slot.operands[1]))[st.get_a(reg_a(slot.operands[2])) & 15]),
    )
    table["bbe_extrnx16c"] = lambda st, mem, insn, slot, tx: tx.set_a(
        reg_a(slot.operands[0]),
        st.get_v_u32(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 7],
    )

    # SCF save/restore (used in cosf prologue/epilogue)
    table["bbe_movvscf"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), st.scf)
    table["bbe_movscfv"] = lambda st, mem, insn, slot, tx: tx.set_attr("scf", st.get_f32_bits(reg_v(slot.operands[0])))

    # Boolean / BR / VBOOL transfers & ops
    table["bbe_movab1"] = lambda st, mem, insn, slot, tx: tx.set_a(reg_a(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] & 1)
    table["bbe_movbrbv"] = lambda st, mem, insn, slot, tx: tx.set_br_bit(reg_b(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] & 1)
    table["bbe_movbvbr"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), (st.br >> reg_b(slot.operands[1])) & 1)
    table["bbe_mb"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])])
    table["bbe_notb"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), (~st.vb[reg_vb(slot.operands[1])]) & 0xFFFF)
    table["bbe_andb"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] & st.vb[reg_vb(slot.operands[2])])
    table["bbe_andbc"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] & (~st.vb[reg_vb(slot.operands[2])] & 0xFFFF))
    table["bbe_orb"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] | st.vb[reg_vb(slot.operands[2])])
    table["bbe_orbc"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] | (~st.vb[reg_vb(slot.operands[2])] & 0xFFFF))
    table["bbe_xorb"] = lambda st, mem, insn, slot, tx: tx.set_vb(reg_vb(slot.operands[0]), st.vb[reg_vb(slot.operands[1])] ^ st.vb[reg_vb(slot.operands[2])])

    def op_joinb(st, mem, insn, slot, tx):
        # bbe_joinb vb_out, vb_hi, vb_lo: compress two 8-lane vboolN_2 masks (pair bits 2*i) into 16-bit vboolN
        hi = st.vb[reg_vb(slot.operands[1])]
        lo = st.vb[reg_vb(slot.operands[2])]
        out = 0
        for i in range(8):
            if (lo >> (2 * i)) & 1:
                out |= 1 << i
            if (hi >> (2 * i)) & 1:
                out |= 1 << (8 + i)
        tx.set_vb(reg_vb(slot.operands[0]), out)

    def op_extractb(st, mem, insn, slot, tx):
        # bbe_extractb vb_hi, vb_lo, vb_src: inverse of joinb (Cadence (hi, lo) operand order!)
        src = st.vb[reg_vb(slot.operands[2])]
        hi_out = 0
        lo_out = 0
        for i in range(8):
            if (src >> i) & 1:
                lo_out |= 0x3 << (2 * i)
            if (src >> (8 + i)) & 1:
                hi_out |= 0x3 << (2 * i)
        tx.set_vb(reg_vb(slot.operands[0]), hi_out)
        tx.set_vb(reg_vb(slot.operands[1]), lo_out)

    table["bbe_joinb"] = op_joinb
    table["bbe_ext0ib"] = lambda st, mem, insn, slot, tx: tx.set_vb(
        reg_vb(slot.operands[0]),
        (st.vb[reg_vb(slot.operands[1])] >> (parse_imm(slot.operands[2]) & 15)) & 1,
    )
    table["bbe_extractb"] = op_extractb

    def op_extrbn(st, mem, insn, slot, tx):
        # Extract bit `imm` from each 16-bit lane of vs into vb[0..15]
        h = st.get_v_u16(reg_v(slot.operands[1]))
        bit = parse_imm(slot.operands[2]) & 15
        mask = 0
        for i, val in enumerate(h):
            if (val >> bit) & 1:
                mask |= 1 << i
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    def op_extrbn_2(st, mem, insn, slot, tx):
        # Extract bit `imm` from each 32-bit lane of vs into vb (bits 0..7)
        w = st.get_v_u32(reg_v(slot.operands[1]))
        bit = parse_imm(slot.operands[2]) & 31
        mask = 0
        for i, val in enumerate(w):
            if (val >> bit) & 1:
                mask |= 1 << i
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    table["bbe_extrbn"] = op_extrbn
    table["bbe_extrbn_2"] = op_extrbn_2

    # Conditional vector select & index fill
    def op_movnx16t(st, mem, insn, slot, tx):
        # bbe_movnx16t vd, v_true, v_false, vb
        vt = st.get_v_u16(reg_v(slot.operands[1]))
        vf = st.get_v_u16(reg_v(slot.operands[2]))
        vb = st.vb[reg_vb(slot.operands[3])]
        tx.set_v_u16(reg_v(slot.operands[0]), [vt[i] if ((vb >> i) & 1) else vf[i] for i in range(16)])

    def op_movidxnx16(cond_bit: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            # bbe_movidxnx16t/f vd, v_old, a_base, vb: write base+i where vb[i]==cond_bit
            old = st.get_v_u16(reg_v(slot.operands[1]))
            base = st.get_a(reg_a(slot.operands[2]))
            vb = st.vb[reg_vb(slot.operands[3])]
            tx.set_v_u16(
                reg_v(slot.operands[0]),
                [((base + i) & 0xFFFF) if (((vb >> i) & 1) == cond_bit) else old[i] for i in range(16)],
            )
        return fn

    table["bbe_movnx16t"] = op_movnx16t
    table["bbe_movidxnx16t"] = op_movidxnx16(1)
    table["bbe_movidxnx16f"] = op_movidxnx16(0)

    # Replicate & single-lane select
    def op_repn_4x64(st, mem, insn, slot, tx):
        q = st.get_v_u64(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 3]
        tx.set_v_u64(reg_v(slot.operands[0]), [q] * 4)

    def op_repnx16c(st, mem, insn, slot, tx):
        w = st.get_v_u32(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 7]
        tx.set_v_u32(reg_v(slot.operands[0]), [w] * 8)

    def op_selsn_4x64(st, mem, insn, slot, tx):
        q = st.get_v_u64(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 3]
        buf = bytearray(32)
        struct.pack_into("<Q", buf, 0, q)
        tx.set_v_bytes(reg_v(slot.operands[0]), buf)

    def op_selsnx16(st, mem, insn, slot, tx):
        h = st.get_v_u16(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 15]
        tx.set_v_u16(reg_v(slot.operands[0]), [h] * 16)

    def op_selsnx16c(st, mem, insn, slot, tx):
        w = st.get_v_u32(reg_v(slot.operands[1]))[parse_imm(slot.operands[2]) & 7]
        tx.set_v_u32(reg_v(slot.operands[0]), [w] * 8)

    table["bbe_repn_4x64"] = op_repn_4x64
    table["bbe_repn_4x64_s0"] = op_repn_4x64
    table["bbe_repnx16c"] = op_repnx16c
    table["bbe_repnx16c_s0"] = op_repnx16c
    table["bbe_selsn_4x64"] = op_selsn_4x64
    table["bbe_selsnx16"] = op_selsnx16
    table["bbe_selsnx16c"] = op_selsnx16c

    # VSA select registers & programmable/constant select/shuffle
    def op_movvsv(st, mem, insn, slot, tx):
        # bbe_movvsv s_d, v_s, imm (loads 16 7-bit select indices from v_s)
        h = st.get_v_u16(reg_v(slot.operands[1]))
        tx.set_s(reg_s(slot.operands[0]), [x & 0x7F for x in h])

    def op_movvsa32(st, mem, insn, slot, tx):
        # bbe_movvsa32 s_d, a_s: broadcast low 7 bits of a_s to all 16 lanes of s_d
        val = st.get_a(reg_a(slot.operands[1])) & 0x7F
        tx.set_s(reg_s(slot.operands[0]), [val] * 16)

    def op_movvvs(st, mem, insn, slot, tx):
        s_lanes = st.s[reg_s(slot.operands[1])]
        tx.set_v_u16(reg_v(slot.operands[0]), [x & 0x7F for x in s_lanes])

    def op_selnx16(st, mem, insn, slot, tx):
        # Cadence BBE_SELNX16(hi, lo, sel): indices 0..15 select from lo (vt), 16..31 from hi (vs)
        hi = st.get_v_u16(reg_v(slot.operands[1]))
        lo = st.get_v_u16(reg_v(slot.operands[2]))
        comb = lo + hi
        sel = st.s[reg_s(slot.operands[3])]
        tx.set_v_u16(reg_v(slot.operands[0]), [comb[idx & 31] for idx in sel])

    def op_selunx16(st, mem, insn, slot, tx):
        hi = st.get_v_u16(reg_v(slot.operands[1]))
        lo = st.get_v_u16(reg_v(slot.operands[2]))
        comb = lo + hi
        sel = st.s[reg_s(slot.operands[3])]
        step = st.get_a(reg_a(slot.operands[4]))
        tx.set_v_u16(reg_v(slot.operands[0]), [comb[idx & 31] for idx in sel])
        tx.set_s(reg_s(slot.operands[3]), [(idx + step) & 0x7F for idx in sel])

    def op_selnx16i(st, mem, insn, slot, tx):
        # Cadence BBE_SELNX16I(hi, lo, imm): indices 0..15 = lo (vt), 16..31 = hi (vs)
        hi = st.get_v_u16(reg_v(slot.operands[1]))
        lo = st.get_v_u16(reg_v(slot.operands[2]))
        imm = parse_imm(slot.operands[3])
        pat = _SELNX16I_TABLE.get(imm)
        if pat is None:
            raise NotImplementedError(f"bbe_selnx16i pattern imm={imm} not mapped ({slot.raw_text})")
        comb = lo + hi
        tx.set_v_u16(reg_v(slot.operands[0]), [comb[idx] for idx in pat])

    def op_dselnx16i(st, mem, insn, slot, tx):
        # Cadence BBE_DSELNX16I(hi_out, lo_out, hi_in, lo_in, imm)
        hi_in = st.get_v_u16(reg_v(slot.operands[2]))
        lo_in = st.get_v_u16(reg_v(slot.operands[3]))
        imm = parse_imm(slot.operands[4])
        pats = _DSELNX16I_TABLE.get(imm)
        if pats is None:
            raise NotImplementedError(f"bbe_dselnx16i pattern imm={imm} not mapped ({slot.raw_text})")
        hi_pat, lo_pat = pats
        comb = lo_in + hi_in
        tx.set_v_u16(reg_v(slot.operands[0]), [comb[idx] for idx in hi_pat])
        tx.set_v_u16(reg_v(slot.operands[1]), [comb[idx] for idx in lo_pat])

    def op_shflnx16i(st, mem, insn, slot, tx):
        h = st.get_v_u16(reg_v(slot.operands[1]))
        tx.set_v_u16(reg_v(slot.operands[0]), _shfl_nx16i(h, parse_imm(slot.operands[2])))

    table["bbe_movvsv"] = op_movvsv
    table["bbe_movvsa32"] = op_movvsa32
    table["bbe_movvvs"] = op_movvvs
    table["bbe_selnx16"] = op_selnx16
    table["bbe_selunx16"] = op_selunx16
    table["bbe_selnx16i"] = op_selnx16i
    table["bbe_dselnx16i"] = op_dselnx16i
    table["bbe_shflnx16i"] = op_shflnx16i

    # =====================================================================
    # 4. 256-bit Vector FP32 (8xf32 / 4xcf32 = _2xf32)
    # =====================================================================
    table["bbe_constn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [FP_CONST_TABLE[parse_imm(slot.operands[1]) & 0xF]] * 8
    )
    table["bbe_absn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [w & 0x7FFFFFFF for w in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_negn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [w ^ 0x80000000 for w in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_conjn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]),
        [w ^ (0x80000000 if (i & 1) else 0) for i, w in enumerate(st.get_v_u32(reg_v(slot.operands[1])))],
    )
    table["bbe_addn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_f32(
        reg_v(slot.operands[0]),
        [a + b for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))],
    )
    table["bbe_subn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_f32(
        reg_v(slot.operands[0]),
        [a - b for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))],
    )
    table["bbe_muln_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_f32(
        reg_v(slot.operands[0]),
        [a * b for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))],
    )

    def op_mulann_2xf32(st, mem, insn, slot, tx):
        rd = reg_v(slot.operands[0])
        tx.set_v_f32(
            rd,
            [f32_fma(a, b, c) for c, a, b in zip(st.get_v_f32(rd), st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))],
        )

    def op_mulsnn_2xf32(st, mem, insn, slot, tx):
        rd = reg_v(slot.operands[0])
        tx.set_v_f32(
            rd,
            [f32_fma(-a, b, c) for c, a, b in zip(st.get_v_f32(rd), st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))],
        )

    def op_mulmn_2xf32(st, mem, insn, slot, tx):
        a = st.get_v_f32(reg_v(slot.operands[1]))
        b = st.get_v_f32(reg_v(slot.operands[2]))
        tx.set_v_f32(reg_v(slot.operands[0]), _mulmn_eval(a, b, parse_imm(slot.operands[3]), parse_imm(slot.operands[4])))

    def op_mulmasn_2xf32(st, mem, insn, slot, tx):
        rd = reg_v(slot.operands[0])
        acc = st.get_v_f32(rd)
        a = st.get_v_f32(reg_v(slot.operands[1]))
        b = st.get_v_f32(reg_v(slot.operands[2]))
        s2 = parse_imm(slot.operands[3])
        m4 = parse_imm(slot.operands[4])
        sel_a0, sel_b0 = (m4 >> 1) & 1, m4 & 1
        sel_a1, sel_b1 = (m4 >> 3) & 1, (m4 >> 2) & 1
        neg0, neg1 = bool(s2 & 1), bool(s2 & 2)
        out = [0.0] * 8
        for k in range(4):
            base = 2 * k
            x0, y0 = a[base + sel_a0], b[base + sel_b0]
            x1, y1 = a[base + sel_a1], b[base + sel_b1]
            out[base] = f32_fma(-x0 if neg0 else x0, y0, acc[base])
            out[base + 1] = f32_fma(-x1 if neg1 else x1, y1, acc[base + 1])
        tx.set_v_f32(rd, out)

    def op_addsubn_2xf32(st, mem, insn, slot, tx):
        # bbe_addsubn_2xf32 vd_add, vd_sub, vs, vt -> vd_add = vs + vt, vd_sub = vs - vt
        a = st.get_v_f32(reg_v(slot.operands[2]))
        b = st.get_v_f32(reg_v(slot.operands[3]))
        tx.set_v_f32(reg_v(slot.operands[0]), [x + y for x, y in zip(a, b)])
        tx.set_v_f32(reg_v(slot.operands[1]), [x - y for x, y in zip(a, b)])

    table["bbe_addsubn_2xf32"] = op_addsubn_2xf32
    table["bbe_mulann_2xf32"] = op_mulann_2xf32
    table["bbe_mulan_2xf32"] = op_mulann_2xf32
    table["bbe_mulsnn_2xf32"] = op_mulsnn_2xf32
    table["bbe_mulsn_2xf32"] = op_mulsnn_2xf32
    table["bbe_mulmn_2xf32"] = op_mulmn_2xf32
    table["bbe_mulmasn_2xf32"] = op_mulmasn_2xf32

    # Vector FP32 conversions & div/sqrt/rsqrt/recip helpers
    def op_floatn_2x32(st, mem, insn, slot, tx):
        scale = 2.0 ** (-parse_imm(slot.operands[2]))
        tx.set_v_f32(reg_v(slot.operands[0]), [float(x) * scale for x in st.get_v_i32(reg_v(slot.operands[1]))])

    def op_ufloatn_2x32(st, mem, insn, slot, tx):
        scale = 2.0 ** (-parse_imm(slot.operands[2]))
        tx.set_v_f32(reg_v(slot.operands[0]), [float(x) * scale for x in st.get_v_u32(reg_v(slot.operands[1]))])

    def op_truncn_2xf32(st, mem, insn, slot, tx):
        sh = parse_imm(slot.operands[2])
        tx.set_v_i32(reg_v(slot.operands[0]), [f32_trunc_to_i32(x, sh) for x in st.get_v_f32(reg_v(slot.operands[1]))])

    def op_utruncn_2xf32(st, mem, insn, slot, tx):
        sh = parse_imm(slot.operands[2])
        tx.set_v_u32(reg_v(slot.operands[0]), [f32_trunc_to_u32(x, sh) for x in st.get_v_f32(reg_v(slot.operands[1]))])

    table["bbe_floatn_2x32"] = op_floatn_2x32
    table["bbe_ufloatn_2x32"] = op_ufloatn_2x32
    table["bbe_truncn_2xf32"] = op_truncn_2xf32
    table["bbe_utruncn_2xf32"] = op_utruncn_2xf32

    table["bbe_nexp01n_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_nexp01_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_div0n_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_div0_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_sqrt0n_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_sqrt0_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_recip0n_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_recip0_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_rsqrt0n_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_rsqrt0_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_mkdadjn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]),
        [xt_mkdadj_bits(d, n) for d, n in zip(st.get_v_u32(reg_v(slot.operands[0])), st.get_v_u32(reg_v(slot.operands[1])))],
    )
    table["bbe_mksadjn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]), [xt_mksadj_bits(b) for b in st.get_v_u32(reg_v(slot.operands[1]))]
    )
    table["bbe_addexpn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]),
        [xt_addexp_bits(a, b) for a, b in zip(st.get_v_u32(reg_v(slot.operands[0])), st.get_v_u32(reg_v(slot.operands[1])))],
    )
    table["bbe_addexpmn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]),
        [xt_addexpm_bits(a, b) for a, b in zip(st.get_v_u32(reg_v(slot.operands[0])), st.get_v_u32(reg_v(slot.operands[1])))],
    )
    table["bbe_divnn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_u32(
        reg_v(slot.operands[0]),
        [
            xt_divn_bits(a, b, c)
            for a, b, c in zip(
                st.get_v_u32(reg_v(slot.operands[0])),
                st.get_v_u32(reg_v(slot.operands[1])),
                st.get_v_u32(reg_v(slot.operands[2])),
            )
        ],
    )

    # Vector FP32 min/max, rounding, comparisons (vboolN_2 sets bit pair 0x3 << (2*i) for bbe_movnx16t compatibility!)
    def make_vfp_cmp(pred: Callable[[float, float], bool]) -> Handler:
        def fn(st, mem, insn, slot, tx):
            a = st.get_v_f32(reg_v(slot.operands[1]))
            b = st.get_v_f32(reg_v(slot.operands[2]))
            mask = 0
            for i in range(8):
                if pred(a[i], b[i]):
                    mask |= 0x3 << (2 * i)
            tx.set_vb(reg_vb(slot.operands[0]), mask)
        return fn

    table["bbe_olen_2xf32"] = make_vfp_cmp(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a <= b)
    table["bbe_oltn_2xf32"] = make_vfp_cmp(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a < b)
    table["bbe_oeqn_2xf32"] = make_vfp_cmp(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a == b)
    table["bbe_oneqn_2xf32"] = make_vfp_cmp(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a != b)
    table["bbe_ultn_2xf32"] = make_vfp_cmp(lambda a, b: math.isnan(a) or math.isnan(b) or a < b)
    table["bbe_ulen_2xf32"] = make_vfp_cmp(lambda a, b: math.isnan(a) or math.isnan(b) or a <= b)
    table["bbe_ueqn_2xf32"] = make_vfp_cmp(lambda a, b: math.isnan(a) or math.isnan(b) or a == b)
    table["bbe_uneqn_2xf32"] = make_vfp_cmp(lambda a, b: math.isnan(a) or math.isnan(b) or a != b)
    table["bbe_unn_2xf32"] = make_vfp_cmp(lambda a, b: math.isnan(a) or math.isnan(b))

    def op_eqnx16c(st, mem, insn, slot, tx):
        a = st.get_v_u32(reg_v(slot.operands[1]))
        b = st.get_v_u32(reg_v(slot.operands[2]))
        mask = 0
        for i in range(8):
            if a[i] == b[i]:
                mask |= 0x3 << (2 * i)
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    table["bbe_eqnx16c"] = op_eqnx16c

    table["bbe_fifloorn_2xf32"] = lambda st, mem, insn, slot, tx: tx.set_v_f32(
        reg_v(slot.operands[0]),
        [x if (math.isnan(x) or math.isinf(x)) else math.floor(x) for x in st.get_v_f32(reg_v(slot.operands[1]))],
    )

    def op_minn_2xf32(st, mem, insn, slot, tx):
        tx.set_v_f32(reg_v(slot.operands[0]), [min(a, b) for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))])

    def op_maxn_2xf32(st, mem, insn, slot, tx):
        tx.set_v_f32(reg_v(slot.operands[0]), [max(a, b) for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2])))])

    def op_minnumn_2xf32(st, mem, insn, slot, tx):
        out = []
        for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2]))):
            if math.isnan(a):
                out.append(b)
            elif math.isnan(b):
                out.append(a)
            else:
                out.append(a if a < b else b)
        tx.set_v_f32(reg_v(slot.operands[0]), out)

    def op_maxnumn_2xf32(st, mem, insn, slot, tx):
        out = []
        for a, b in zip(st.get_v_f32(reg_v(slot.operands[1])), st.get_v_f32(reg_v(slot.operands[2]))):
            if math.isnan(a):
                out.append(b)
            elif math.isnan(b):
                out.append(a)
            else:
                out.append(a if a > b else b)
        tx.set_v_f32(reg_v(slot.operands[0]), out)

    def op_rbmaxnumn_2xf32(st, mem, insn, slot, tx):
        # Horizontal max across 8 f32 lanes: vd broadcast max, vb marks lane(s) == max (pair bits)
        vals = st.get_v_f32(reg_v(slot.operands[2]))
        non_nan = [x for x in vals if not math.isnan(x)]
        best = max(non_nan) if non_nan else float("nan")
        mask = 0
        for i, x in enumerate(vals):
            if x == best:
                mask |= 0x3 << (2 * i)
        tx.set_vb(reg_vb(slot.operands[0]), mask)
        tx.set_v_f32(reg_v(slot.operands[1]), [best] * 8)

    table["bbe_minn_2xf32"] = op_minn_2xf32
    table["bbe_maxn_2xf32"] = op_maxn_2xf32
    table["bbe_minnumn_2xf32"] = op_minnumn_2xf32
    table["bbe_maxnumn_2xf32"] = op_maxnumn_2xf32
    table["bbe_rbmaxnumn_2xf32"] = op_rbmaxnumn_2xf32

    # Generic predicated (_2xf32t / _2xf32f) wrappers for all 8-lane vector FP32 ops
    def _make_pred_2xf32(base_fn: Handler, cond_bit: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            vb = st.vb[reg_vb(slot.operands[-1])]
            vd = reg_v(slot.operands[0])
            old_u32 = st.get_v_u32(vd)
            sub_tx = BundleTx()
            sub_slot = SlotOp(slot.mnemonic[:-1], slot.operands[:-1], slot.raw_text)
            base_fn(st, mem, insn, sub_slot, sub_tx)
            if sub_tx.v_writes:
                new_u32 = list(struct.unpack("<8I", sub_tx.v_writes[-1][1]))
                merged = [new_u32[i] if (((vb >> (2 * i)) & 1) == cond_bit) else old_u32[i] for i in range(8)]
                tx.set_v_u32(vd, merged)
        return fn

    for base_mn in (
        "bbe_absn_2xf32", "bbe_negn_2xf32", "bbe_conjn_2xf32",
        "bbe_addn_2xf32", "bbe_subn_2xf32", "bbe_muln_2xf32",
        "bbe_mulann_2xf32", "bbe_mulsnn_2xf32", "bbe_mulsn_2xf32",
        "bbe_mulmn_2xf32",
        "bbe_nexp01n_2xf32", "bbe_div0n_2xf32", "bbe_sqrt0n_2xf32",
        "bbe_recip0n_2xf32", "bbe_rsqrt0n_2xf32",
        "bbe_mkdadjn_2xf32", "bbe_mksadjn_2xf32",
        "bbe_addexpn_2xf32", "bbe_addexpmn_2xf32", "bbe_divnn_2xf32",
    ):
        table[base_mn + "t"] = _make_pred_2xf32(table[base_mn], 1)
        table[base_mn + "f"] = _make_pred_2xf32(table[base_mn], 0)

    # =====================================================================
    # 5. 16 x 16-bit Integer Vector ALU, Compare, Min/Max, Shifts
    # =====================================================================
    table["bbe_addnx16"] = lambda st, mem, insn, slot, tx: tx.set_v_i16(
        reg_v(slot.operands[0]), [s16(a + b) for a, b in zip(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])))]
    )
    table["bbe_subnx16"] = lambda st, mem, insn, slot, tx: tx.set_v_i16(
        reg_v(slot.operands[0]), [s16(a - b) for a, b in zip(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])))]
    )
    table["bbe_andnx16"] = lambda st, mem, insn, slot, tx: tx.set_v_u16(
        reg_v(slot.operands[0]), [a & b for a, b in zip(st.get_v_u16(reg_v(slot.operands[1])), st.get_v_u16(reg_v(slot.operands[2])))]
    )
    table["bbe_ornx16"] = lambda st, mem, insn, slot, tx: tx.set_v_u16(
        reg_v(slot.operands[0]), [a | b for a, b in zip(st.get_v_u16(reg_v(slot.operands[1])), st.get_v_u16(reg_v(slot.operands[2])))]
    )
    table["bbe_sllinx16"] = lambda st, mem, insn, slot, tx: tx.set_v_u16(
        reg_v(slot.operands[0]), [(x << parse_imm(slot.operands[2])) & 0xFFFF for x in st.get_v_u16(reg_v(slot.operands[1]))]
    )
    table["bbe_srainx16"] = lambda st, mem, insn, slot, tx: tx.set_v_i16(
        reg_v(slot.operands[0]), [x >> parse_imm(slot.operands[2]) for x in st.get_v_i16(reg_v(slot.operands[1]))]
    )

    def op_sranx16(st, mem, insn, slot, tx):
        # bbe_sranx16 vd, vs, s_shift: per-lane signed arithmetic right shift by s[i] (0..15)
        vals = st.get_v_i16(reg_v(slot.operands[1]))
        shs = st.s[reg_s(slot.operands[2])]
        tx.set_v_i16(reg_v(slot.operands[0]), [x >> min(15, sh & 31) for x, sh in zip(vals, shs)])

    table["bbe_sranx16"] = op_sranx16

    def op_addsnx16f(st, mem, insn, slot, tx):
        vd = reg_v(slot.operands[0])
        old = st.get_v_i16(vd)
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        vb = st.vb[reg_vb(slot.operands[3])]
        tx.set_v_i16(vd, [sat16(a[i] + b[i]) if ((vb >> i) & 1) == 0 else old[i] for i in range(16)])

    def op_subnx16f(st, mem, insn, slot, tx):
        vd = reg_v(slot.operands[0])
        old = st.get_v_i16(vd)
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        vb = st.vb[reg_vb(slot.operands[3])]
        tx.set_v_i16(vd, [s16(a[i] - b[i]) if ((vb >> i) & 1) == 0 else old[i] for i in range(16)])

    table["bbe_addsnx16f"] = op_addsnx16f
    table["bbe_subnx16f"] = op_subnx16f

    def make_v16_cmp(signed: bool, pred: Callable[[int, int], bool]) -> Handler:
        def fn(st, mem, insn, slot, tx):
            a = st.get_v_i16(reg_v(slot.operands[1])) if signed else st.get_v_u16(reg_v(slot.operands[1]))
            b = st.get_v_i16(reg_v(slot.operands[2])) if signed else st.get_v_u16(reg_v(slot.operands[2]))
            mask = 0
            for i in range(16):
                if pred(a[i], b[i]):
                    mask |= 1 << i
            tx.set_vb(reg_vb(slot.operands[0]), mask)
        return fn

    table["bbe_eqnx16"] = make_v16_cmp(False, lambda a, b: a == b)
    table["bbe_ltnx16"] = make_v16_cmp(True, lambda a, b: a < b)
    table["bbe_ltunx16"] = make_v16_cmp(False, lambda a, b: a < b)
    table["bbe_leunx16"] = make_v16_cmp(False, lambda a, b: a <= b)

    table["bbe_maxnx16"] = lambda st, mem, insn, slot, tx: tx.set_v_i16(
        reg_v(slot.operands[0]), [max(a, b) for a, b in zip(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])))]
    )
    table["bbe_minunx16"] = lambda st, mem, insn, slot, tx: tx.set_v_u16(
        reg_v(slot.operands[0]), [min(a, b) for a, b in zip(st.get_v_u16(reg_v(slot.operands[1])), st.get_v_u16(reg_v(slot.operands[2])))]
    )

    def op_bmaxnx16(st, mem, insn, slot, tx):
        # bbe_bmaxnx16 vb, vd, vs, vt -> vd[i]=max(vs,vt), vb[i]=(vt[i] > vs[i])
        a = st.get_v_i16(reg_v(slot.operands[2]))
        b = st.get_v_i16(reg_v(slot.operands[3]))
        out = []
        mask = 0
        for i in range(16):
            if b[i] > a[i]:
                out.append(b[i])
                mask |= 1 << i
            else:
                out.append(a[i])
        tx.set_vb(reg_vb(slot.operands[0]), mask)
        tx.set_v_i16(reg_v(slot.operands[1]), out)

    def op_bminnx16(st, mem, insn, slot, tx):
        a = st.get_v_i16(reg_v(slot.operands[2]))
        b = st.get_v_i16(reg_v(slot.operands[3]))
        out = []
        mask = 0
        for i in range(16):
            if b[i] < a[i]:
                out.append(b[i])
                mask |= 1 << i
            else:
                out.append(a[i])
        tx.set_vb(reg_vb(slot.operands[0]), mask)
        tx.set_v_i16(reg_v(slot.operands[1]), out)

    def op_rbmaxnx16(st, mem, insn, slot, tx):
        # Horizontal signed 16-bit max reduction: vd = [best]*16, vb[i] = (vs[i] == best)
        vals = st.get_v_i16(reg_v(slot.operands[2]))
        best = max(vals)
        mask = 0
        for i, v in enumerate(vals):
            if v == best:
                mask |= 1 << i
        tx.set_vb(reg_vb(slot.operands[0]), mask)
        tx.set_v_i16(reg_v(slot.operands[1]), [best] * 16)

    table["bbe_bmaxnx16"] = op_bmaxnx16
    table["bbe_bminnx16"] = op_bminnx16
    table["bbe_rbmaxnx16"] = op_rbmaxnx16

    # =====================================================================
    # 6. 16 x 40-bit Wide Accumulator (wv0..wv3) Multiply / MAC / Reduce / Pack
    # =====================================================================
    def op_addnx40(st, mem, insn, slot, tx):
        a = st.wv[reg_wv(slot.operands[1])]
        b = st.wv[reg_wv(slot.operands[2])]
        tx.set_wv(reg_wv(slot.operands[0]), [s40(x + y) for x, y in zip(a, b)])

    def op_srainx40(st, mem, insn, slot, tx):
        sh = parse_imm(slot.operands[2]) & 63
        tx.set_wv(reg_wv(slot.operands[0]), [s40(x >> sh) for x in st.wv[reg_wv(slot.operands[1])]])

    def op_mulnx16(st, mem, insn, slot, tx):
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        tx.set_wv(reg_wv(slot.operands[0]), [s40(x * y) for x, y in zip(a, b)])

    def op_muluunx16(st, mem, insn, slot, tx):
        a = st.get_v_u16(reg_v(slot.operands[1]))
        b = st.get_v_u16(reg_v(slot.operands[2]))
        tx.set_wv(reg_wv(slot.operands[0]), [s40(x * y) for x, y in zip(a, b)])

    def op_mulanx16(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        acc = st.wv[rw]
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        tx.set_wv(rw, [s40(c + x * y) for c, x, y in zip(acc, a, b)])

    def op_mulanx16t(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        acc = st.wv[rw]
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        vb = st.vb[reg_vb(slot.operands[3])]
        tx.set_wv(rw, [s40(acc[i] + a[i] * b[i]) if ((vb >> i) & 1) else acc[i] for i in range(16)])

    def op_muluuanx16(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        acc = st.wv[rw]
        a = st.get_v_u16(reg_v(slot.operands[1]))
        b = st.get_v_u16(reg_v(slot.operands[2]))
        tx.set_wv(rw, [s40(c + x * y) for c, x, y in zip(acc, a, b)])

    def op_mulusanx16(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        acc = st.wv[rw]
        a = st.get_v_u16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        tx.set_wv(rw, [s40(c + x * y) for c, x, y in zip(acc, a, b)])

    def _cplx16_mul_lanes(a: list[int], b: list[int], conj: bool) -> list[int]:
        out = [0] * 16
        for k in range(8):
            ar, ai = a[2 * k], a[2 * k + 1]
            br, bi = b[2 * k], b[2 * k + 1]
            if conj:
                # a * conj(b) = (ar*br + ai*bi) + j(ai*br - ar*bi)
                out[2 * k] = s40(ar * br + ai * bi)
                out[2 * k + 1] = s40(ai * br - ar * bi)
            else:
                # a * b = (ar*br - ai*bi) + j(ar*bi + ai*br)
                out[2 * k] = s40(ar * br - ai * bi)
                out[2 * k + 1] = s40(ar * bi + ai * br)
        return out

    def op_mulnx16c(st, mem, insn, slot, tx):
        tx.set_wv(reg_wv(slot.operands[0]), _cplx16_mul_lanes(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])), conj=False))

    def op_mulnx16j(st, mem, insn, slot, tx):
        tx.set_wv(reg_wv(slot.operands[0]), _cplx16_mul_lanes(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])), conj=True))

    def op_mulanx16j(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        prod = _cplx16_mul_lanes(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])), conj=True)
        tx.set_wv(rw, [s40(c + p) for c, p in zip(st.wv[rw], prod)])

    def op_mulanx16ct(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        acc = st.wv[rw]
        prod = _cplx16_mul_lanes(st.get_v_i16(reg_v(slot.operands[1])), st.get_v_i16(reg_v(slot.operands[2])), conj=False)
        vb = st.vb[reg_vb(slot.operands[3])]
        out = list(acc)
        for k in range(8):
            if (vb >> k) & 1:
                out[2 * k] = s40(acc[2 * k] + prod[2 * k])
                out[2 * k + 1] = s40(acc[2 * k + 1] + prod[2 * k + 1])
        tx.set_wv(rw, out)

    def op_maginx16c(st, mem, insn, slot, tx):
        # ConnX BBE32EP BBE_MAGINX16C(hi, lo): interleaved complex |z|^2 into 16 x 40-bit lanes
        # Even lanes 2k = |lo[k]|^2, Odd lanes 2k+1 = |hi[k]|^2
        hi = st.get_v_i16(reg_v(slot.operands[1]))
        lo = st.get_v_i16(reg_v(slot.operands[2]))
        out = [0] * 16
        for k in range(8):
            out[2 * k] = s40(lo[2 * k] * lo[2 * k] + lo[2 * k + 1] * lo[2 * k + 1])
            out[2 * k + 1] = s40(hi[2 * k] * hi[2 * k] + hi[2 * k + 1] * hi[2 * k + 1])
        tx.set_wv(reg_wv(slot.operands[0]), out)

    def op_raddnx40c(st, mem, insn, slot, tx):
        # Horizontal complex sum across 8 complex 40-bit lanes -> lane 0 = sum_re, lane 1 = sum_im
        src = st.wv[reg_wv(slot.operands[1])]
        s_re = s40(sum(src[2 * k] for k in range(8)))
        s_im = s40(sum(src[2 * k + 1] for k in range(8)))
        out = [0] * 16
        out[0] = s_re
        out[1] = s_im
        tx.set_wv(reg_wv(slot.operands[0]), out)

    def op_packlnx40(st, mem, insn, slot, tx):
        tx.set_v_u16(reg_v(slot.operands[0]), [x & 0xFFFF for x in st.wv[reg_wv(slot.operands[1])]])

    def op_packsnx40(st, mem, insn, slot, tx):
        tx.set_v_i16(reg_v(slot.operands[0]), [sat16(x) for x in st.wv[reg_wv(slot.operands[1])]])

    # 4 x 64-bit unpack/pack of 16 x 40-bit wv register (each 40-bit lane sign-extended to 64-bit!)
    def op_movvwll(st, mem, insn, slot, tx):
        w = st.wv[reg_wv(slot.operands[1])]
        tx.set_v_u64(reg_v(slot.operands[0]), [w[i] & 0xFFFFFFFFFFFFFFFF for i in range(0, 4)])

    def op_movvwlh(st, mem, insn, slot, tx):
        w = st.wv[reg_wv(slot.operands[1])]
        tx.set_v_u64(reg_v(slot.operands[0]), [w[i] & 0xFFFFFFFFFFFFFFFF for i in range(4, 8)])

    def op_movvwhl(st, mem, insn, slot, tx):
        w = st.wv[reg_wv(slot.operands[1])]
        tx.set_v_u64(reg_v(slot.operands[0]), [w[i] & 0xFFFFFFFFFFFFFFFF for i in range(8, 12)])

    def op_movvwhh(st, mem, insn, slot, tx):
        w = st.wv[reg_wv(slot.operands[1])]
        tx.set_v_u64(reg_v(slot.operands[0]), [w[i] & 0xFFFFFFFFFFFFFFFF for i in range(12, 16)])

    def op_movw2vl(st, mem, insn, slot, tx):
        # bbe_movw2vl wvd, v_hi(lanes 4..7), v_lo(lanes 0..3) — writes low 8 lanes of wv
        rw = reg_wv(slot.operands[0])
        cur = list(st.wv[rw])
        vhi = st.get_v_u64(reg_v(slot.operands[1]))
        vlo = st.get_v_u64(reg_v(slot.operands[2]))
        for i in range(4):
            cur[i] = s40(vlo[i])
            cur[4 + i] = s40(vhi[i])
        tx.set_wv(rw, cur)

    def op_movw2vh(st, mem, insn, slot, tx):
        rw = reg_wv(slot.operands[0])
        cur = list(st.wv[rw])
        vhi = st.get_v_u64(reg_v(slot.operands[1]))
        vlo = st.get_v_u64(reg_v(slot.operands[2]))
        for i in range(4):
            cur[8 + i] = s40(vlo[i])
            cur[12 + i] = s40(vhi[i])
        tx.set_wv(rw, cur)

    table["bbe_addnx40"] = op_addnx40
    table["bbe_srainx40"] = op_srainx40
    table["bbe_mulnx16"] = op_mulnx16
    table["bbe_muluunx16"] = op_muluunx16
    table["bbe_mulanx16"] = op_mulanx16
    table["bbe_mulanx16t"] = op_mulanx16t
    table["bbe_muluuanx16"] = op_muluuanx16
    table["bbe_mulusanx16"] = op_mulusanx16
    table["bbe_mulnx16c"] = op_mulnx16c
    table["bbe_mulnx16j"] = op_mulnx16j
    table["bbe_mulanx16j"] = op_mulanx16j
    table["bbe_mulanx16ct"] = op_mulanx16ct
    table["bbe_maginx16c"] = op_maginx16c
    table["bbe_raddnx40c"] = op_raddnx40c
    table["bbe_packlnx40"] = op_packlnx40
    table["bbe_packsnx40"] = op_packsnx40
    table["bbe_movvwll"] = op_movvwll
    table["bbe_movvwlh"] = op_movvwlh
    table["bbe_movvwhl"] = op_movvwhl
    table["bbe_movvwhh"] = op_movvwhh
    # Reduced-precision / FIR / descramble ConnX BBE32EP ops (complete ISA coverage)
    def op_mulrnx16pr(st, mem, insn, slot, tx):
        # bbe_mulrnx16pr wvd, vs, vt, a_idx, s_sel: multiply vs with selected/rotated vt
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        sel = st.s[reg_s(slot.operands[4])]
        tx.set_wv(reg_wv(slot.operands[0]), [s40(a[i] * b[sel[i] & 15]) for i in range(16)])

    def op_mulrnx16c(st, mem, insn, slot, tx):
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        sel = st.s[reg_s(slot.operands[3])]
        b_sel = [b[sel[i] & 15] for i in range(16)]
        tx.set_wv(reg_wv(slot.operands[0]), _cplx16_mul_lanes(a, b_sel, conj=False))

    def op_mulrnx16j(st, mem, insn, slot, tx):
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_i16(reg_v(slot.operands[2]))
        sel = st.s[reg_s(slot.operands[3])]
        b_sel = [b[sel[i] & 15] for i in range(16)]
        tx.set_wv(reg_wv(slot.operands[0]), _cplx16_mul_lanes(a, b_sel, conj=True))

    def op_descrnx16(st, mem, insn, slot, tx):
        # bbe_descrnx16 vd, vs, vt, imm: BPSK descramble (+/- vs based on bitmask vt)
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_u16(reg_v(slot.operands[2]))
        bit = parse_imm(slot.operands[3]) & 15
        tx.set_v_i16(reg_v(slot.operands[0]), [s16(-a[i]) if ((b[i] >> bit) & 1) else a[i] for i in range(16)])

    def op_descrnx16c(st, mem, insn, slot, tx):
        # bbe_descrnx16c vd, vs, vt, imm_off, imm_conj: QPSK descramble
        a = st.get_v_i16(reg_v(slot.operands[1]))
        b = st.get_v_u16(reg_v(slot.operands[2]))
        sh = parse_imm(slot.operands[3]) & 15
        out = [0] * 16
        for k in range(8):
            code = (b[2 * k] >> sh) & 3
            re, im = a[2 * k], a[2 * k + 1]
            if code == 0:
                out[2 * k], out[2 * k + 1] = re, im
            elif code == 1:
                out[2 * k], out[2 * k + 1] = s16(-im), re
            elif code == 2:
                out[2 * k], out[2 * k + 1] = s16(-re), s16(-im)
            else:
                out[2 * k], out[2 * k + 1] = im, s16(-re)
        tx.set_v_i16(reg_v(slot.operands[0]), out)

    table["bbe_mulrnx16pr"] = op_mulrnx16pr
    table["bbe_mulrnx16c"] = op_mulrnx16c
    table["bbe_mulrnx16j"] = op_mulrnx16j
    table["bbe_descrnx16"] = op_descrnx16
    table["bbe_descrnx16c"] = op_descrnx16c
    table["bbe_descrnx8c"] = op_descrnx16c
    table["bbe_movw2vl"] = op_movw2vl
    table["bbe_movw2vh"] = op_movw2vh
