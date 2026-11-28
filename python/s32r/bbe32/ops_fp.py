# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Scalar IEEE-754 single-precision VFPU instructions (mapped onto v0..v15 lane 0 and vb0..vb7 bit 0).

Precision notes (reference backend):
  - `div0`/`sqrt0`/`recip0`/`rsqrt0` use an 8-bit mantissa truncation model (`& 0xFFFF8000`)
    rather than a dumped Cadence silicon seed ROM (multi-step NR converges to 0-1 ULP).
  - Non-default `FCR` rounding modes and subnormal FTZ are not yet silicon-verified.
"""

from __future__ import annotations

import math
import struct
from typing import Callable

from .flix import BundleTx
from .ir import Instruction, SlotOp
from .memory import Memory
from .ops_core import parse_imm, reg_a
from .state import Bbe32State, f32_to_u32, round_f32, s32, u32, u32_to_f32

Handler = Callable[[Bbe32State, Memory, Instruction, SlotOp, BundleTx], None]

# Xtensa FP / BBE32EP CONST.S & BBE_CONSTN_2XF32 lookup table
FP_CONST_TABLE: tuple[int, ...] = (
    0x00000000,  # 0: 0.0f
    0x3F800000,  # 1: 1.0f
    0x40000000,  # 2: 2.0f
    0x3F000000,  # 3: 0.5f
    0x3F800000,  # 4..15 fallback (unused in observed S32R41 binaries)
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
    0x3F800000,
)


def reg_v(op: str) -> int:
    if op.startswith("v") and not op.startswith("vb"):
        return int(op[1:])
    if op.startswith("f"):
        return int(op[1:])
    raise ValueError(f"Expected vector/FP register, got {op!r}")


def reg_vb(op: str) -> int:
    if op.startswith("vb"):
        return int(op[2:])
    if op.startswith("b"):
        return int(op[1:])
    raise ValueError(f"Expected vbool register, got {op!r}")


# ---------------------------------------------------------------------------
# Bit-accurate IEEE-754 f32 primitives (shared with ops_bbe.py vector FP32!)
# ---------------------------------------------------------------------------

def f32_fma(a: float, b: float, c: float) -> float:
    """IEEE-754 single-precision fused multiply-add: round_f32(a * b + c).

    Python float is IEEE-754 binary64 (53-bit significand), and the exact product
    of two binary32 values (24+24 = 48 bits) fits with ZERO rounding error in f64!
    Adding c in f64 can only double-round in rare sticky-bit edge cases; for complete
    exactness we fall back to math.fma when available (Python 3.13+) or f64 sum.
    """
    if hasattr(math, "fma"):
        return round_f32(math.fma(a, b, c))
    return round_f32(a * b + c)


def f32_round_nearest_even(x: float) -> float:
    """Xtensa firound.s: round to nearest integer, ties to even (returns float)."""
    if math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    fl = math.floor(x)
    diff = x - fl
    if diff > 0.5:
        return round_f32(fl + 1.0)
    if diff < 0.5:
        return round_f32(fl)
    # exact tie: pick even integer
    return round_f32(fl if (int(fl) & 1) == 0 else fl + 1.0)


def f32_trunc_to_i32(x: float, scale_pow2: int = 0) -> int:
    if math.isnan(x):
        return 0x7FFFFFFF
    val = x * (2.0 ** scale_pow2)
    if val >= 2147483647.0:
        return 0x7FFFFFFF
    if val <= -2147483648.0:
        return -0x80000000
    return int(math.trunc(val))


def f32_trunc_to_u32(x: float, scale_pow2: int = 0) -> int:
    if math.isnan(x):
        return 0xFFFFFFFF
    val = x * (2.0 ** scale_pow2)
    if val <= 0.0:
        return 0
    if val >= 4294967295.0:
        return 0xFFFFFFFF
    return int(math.trunc(val))


# ---------------------------------------------------------------------------
# Xtensa FP2000 / BBE32EP division & square-root helper instructions
# ---------------------------------------------------------------------------

def xt_nexp01_bits(bits: int) -> int:
    """NEXP01.S: negative normalized mantissa in (-1.0, -0.25] matching parity for div & sqrt.

    For normal input with biased exponent E:
      - If E is odd  (unbiased e = E - 127 is even): exp_out = 0x7D (2^-2 -> [-0.5, -0.25))
      - If E is even (unbiased e = E - 127 is odd):  exp_out = 0x7E (2^-1 -> [-1.0, -0.5))
    For subnormal input: normalize first so parity is preserved.
    """
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        return bits | 0x80000000 if mant == 0 else (0x7FC00000 | mant)
    if exp == 0:
        if mant == 0:
            return 0x80000000  # -0.0
        # Normalize subnormal
        e = 1
        m = mant
        while (m & 0x800000) == 0:
            m <<= 1
            e -= 1
        mant = m & 0x7FFFFF
        exp_out = 0x7D if (e & 1) else 0x7E
        return 0x80000000 | (exp_out << 23) | mant
    exp_out = 0x7D if (exp & 1) else 0x7E
    return 0x80000000 | (exp_out << 23) | mant


def xt_div0_bits(bits: int) -> int:
    """DIV0.S: initial reciprocal seed of |nexp01(fs)| (positive, >= 8-bit accuracy)."""
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant != 0:
            return 0x7FC00000 | mant
        return 0x00000000  # 1/Inf -> +0
    if exp == 0 and mant == 0:
        return 0x7F800000  # 1/0 -> +Inf
    norm_bits = xt_nexp01_bits(bits) & 0x7FFFFFFF
    norm_val = u32_to_f32(norm_bits)
    # 8-bit mantissa approximation seed (2-3 NR steps refine to 0-ULP IEEE-754!)
    seed_bits = f32_to_u32(1.0 / norm_val)
    return seed_bits & 0xFFFF8000


def xt_sqrt0_bits(bits: int) -> int:
    """SQRT0.S: initial inverse-sqrt seed of |nexp01(fs)|."""
    sign = (bits >> 31) & 1
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        if mant != 0 or sign:
            return 0x7FC00000
        return 0x7F800000  # sqrt(+Inf) -> Inf
    if exp == 0 and mant == 0:
        return bits  # ±0.0
    if sign:
        return 0x7FC00000  # NaN
    norm_bits = xt_nexp01_bits(bits) & 0x7FFFFFFF
    norm_val = u32_to_f32(norm_bits)
    seed_bits = f32_to_u32(1.0 / math.sqrt(norm_val))
    return seed_bits & 0xFFFF8000


def xt_recip0_bits(bits: int) -> int:
    """RECIP0.S: initial approximate 1.0 / fs (full exponent + sign)."""
    val = u32_to_f32(bits)
    if math.isnan(val):
        return 0x7FC00000
    if val == 0.0:
        return (bits & 0x80000000) | 0x7F800000
    if math.isinf(val):
        return bits & 0x80000000
    return f32_to_u32(1.0 / val) & 0xFFFF8000


def xt_rsqrt0_bits(bits: int) -> int:
    """RSQRT0.S: initial approximate 1.0 / sqrt(fs) (full exponent)."""
    val = u32_to_f32(bits)
    if math.isnan(val) or val < 0.0:
        return 0x7FC00000
    if val == 0.0:
        return (bits & 0x80000000) | 0x7F800000
    if math.isinf(val):
        return 0x00000000
    return f32_to_u32(1.0 / math.sqrt(val)) & 0xFFFF8000


def _unbiased_even_shift(bits: int) -> tuple[int, str]:
    """Return (even_exp_shift, kind) where x = |nexp01(x)| * 2^even_exp_shift."""
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0xFF:
        return 0, ("nan" if mant else "inf")
    if exp == 0:
        if mant == 0:
            return 0, "zero"
        e = 1
        m = mant
        while (m & 0x800000) == 0:
            m <<= 1
            e -= 1
        exp_out = 0x7D if (e & 1) else 0x7E
        return e - exp_out, "normal"
    exp_out = 0x7D if (exp & 1) else 0x7E
    return exp - exp_out, "normal"


# Special tag encoded in mantissa bits [22:20] of mkdadj/mksadj result (mirrors Xtensa ISA!)
_ADJ_NORMAL = 0
_ADJ_ZERO = 1
_ADJ_INF = 2
_ADJ_NAN = 3


def xt_mkdadj_bits(denom_bits: int, numer_bits: int) -> int:
    """MKDADJ.S fr(=denom), fs(=numer): construct div exponent/sign adjustment word."""
    sign = ((denom_bits ^ numer_bits) & 0x80000000)
    sh_n, kn = _unbiased_even_shift(numer_bits)
    sh_d, kd = _unbiased_even_shift(denom_bits)
    tag = _ADJ_NORMAL
    if kn == "nan" or kd == "nan" or (kn == "zero" and kd == "zero") or (kn == "inf" and kd == "inf"):
        tag = _ADJ_NAN
    elif kn == "zero" or kd == "inf":
        tag = _ADJ_ZERO
    elif kn == "inf" or kd == "zero":
        tag = _ADJ_INF
    # Encode signed shift (range -256..+256) in biased exp (bits 30:23) + low 9-bit signed copy in mantissa[8:0]
    delta = sh_n - sh_d  # always even
    # Store (delta // 2) biased by 127 in exponent AND full signed delta in mantissa[11:0]
    exp_field = max(0, min(255, (delta + 127)))
    mant_field = (tag << 20) | ((delta + 512) & 0xFFF)
    return sign | (exp_field << 23) | mant_field


def xt_mksadj_bits(src_bits: int) -> int:
    """MKSADJ.S fr, fs: construct sqrt exponent adjustment word."""
    sign = src_bits & 0x80000000
    sh, kind = _unbiased_even_shift(src_bits)
    tag = _ADJ_NORMAL
    if kind == "nan" or (sign and kind != "zero"):
        tag = _ADJ_NAN
    elif kind == "zero":
        tag = _ADJ_ZERO
    elif kind == "inf":
        tag = _ADJ_INF
    delta = sh // 2
    exp_field = max(0, min(255, delta + 127))
    mant_field = (tag << 20) | ((delta + 512) & 0xFFF)
    return (sign if kind == "zero" else 0) | (exp_field << 23) | mant_field


def _scale_f32_pow2(bits: int, delta: int, flip_sign: bool) -> int:
    val = u32_to_f32(bits)
    if flip_sign:
        val = -val
    if math.isnan(val) or math.isinf(val) or val == 0.0:
        return f32_to_u32(val)
    try:
        return f32_to_u32(math.ldexp(val, delta))
    except OverflowError:
        return 0xFF800000 if val < 0.0 else 0x7F800000


def xt_addexp_bits(fr_bits: int, fs_bits: int) -> int:
    """ADDEXP.S fr, fs: add exponent adjustment from fs (supports both normal float & mk*adj word)."""
    # Check if fs is an adjustment word with special tag or plain float (e.g. const 0.5 in sqrt!)
    # Notice plain float 0.5 = 0x3F000000 has mant == 0, while mk*adj always sets mant[11:0] = delta+512 != 0!
    mant = fs_bits & 0xFFFFF
    tag = (fs_bits >> 20) & 0x7
    if mant != 0 and tag in (_ADJ_NORMAL, _ADJ_ZERO, _ADJ_INF, _ADJ_NAN):
        # Adjustment word from mkdadj / mksadj
        if tag == _ADJ_NAN:
            return 0x7FC00000
        if tag == _ADJ_ZERO:
            return (fs_bits & 0x80000000)
        if tag == _ADJ_INF:
            return (fs_bits & 0x80000000) | 0x7F800000
        delta = (mant & 0xFFF) - 512
        return _scale_f32_pow2(fr_bits, delta, bool(fs_bits & 0x80000000))
    # Plain float exponent add (e.g., addexp.s v6, v5 where v5 = 0.5f -> delta = -1)
    delta = ((fs_bits >> 23) & 0xFF) - 127
    return _scale_f32_pow2(fr_bits, delta, False)


def xt_addexpm_bits(fr_bits: int, fs_bits: int) -> int:
    """ADDEXPM.S fr, fs: apply adjustment word (exponent + sign + special-case override) from mk*adj."""
    mant = fs_bits & 0xFFFFF
    tag = (fs_bits >> 20) & 0x7
    sign = fs_bits & 0x80000000
    if tag == _ADJ_NAN:
        return 0x7FC00000
    if tag == _ADJ_ZERO:
        return sign
    if tag == _ADJ_INF:
        return sign | 0x7F800000
    delta = (mant & 0xFFF) - 512 if mant != 0 else (((fs_bits >> 23) & 0xFF) - 127)
    return _scale_f32_pow2(fr_bits, delta, bool(sign))


def xt_divn_bits(fr_bits: int, fs_bits: int, ft_bits: int) -> int:
    """DIVN.S fr, fs, ft: final division/sqrt step fr = fma(fs, ft, fr), preserving special values."""
    fr = u32_to_f32(fr_bits)
    if math.isnan(fr) or math.isinf(fr) or fr == 0.0:
        return fr_bits
    fs = u32_to_f32(fs_bits)
    ft = u32_to_f32(ft_bits)
    if math.isnan(fs) or math.isnan(ft) or math.isinf(fs) or math.isinf(ft):
        return fr_bits
    return f32_to_u32(f32_fma(fs, ft, fr))


# ---------------------------------------------------------------------------
# Opcode registration
# ---------------------------------------------------------------------------

def register_fp_ops(table: dict[str, Handler]) -> None:
    """Populate dispatch table with scalar VFPU (.s / wfr / rfr) instructions."""

    def op_wfr(st, mem, insn, slot, tx):
        tx.set_f32_bits(reg_v(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_rfr(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_mov_s(st, mem, insn, slot, tx):
        tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_const_s(st, mem, insn, slot, tx):
        idx = parse_imm(slot.operands[1]) & 0xF
        tx.set_f32_bits(reg_v(slot.operands[0]), FP_CONST_TABLE[idx])

    def op_abs_s(st, mem, insn, slot, tx):
        tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])) & 0x7FFFFFFF)

    def op_neg_s(st, mem, insn, slot, tx):
        tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])) ^ 0x80000000)

    def op_add_s(st, mem, insn, slot, tx):
        tx.set_f32(reg_v(slot.operands[0]), st.get_f32(reg_v(slot.operands[1])) + st.get_f32(reg_v(slot.operands[2])))

    def op_sub_s(st, mem, insn, slot, tx):
        tx.set_f32(reg_v(slot.operands[0]), st.get_f32(reg_v(slot.operands[1])) - st.get_f32(reg_v(slot.operands[2])))

    def op_mul_s(st, mem, insn, slot, tx):
        tx.set_f32(reg_v(slot.operands[0]), st.get_f32(reg_v(slot.operands[1])) * st.get_f32(reg_v(slot.operands[2])))

    def op_madd_s(st, mem, insn, slot, tx):
        rd = reg_v(slot.operands[0])
        tx.set_f32(rd, f32_fma(st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2])), st.get_f32(rd)))

    def op_msub_s(st, mem, insn, slot, tx):
        rd = reg_v(slot.operands[0])
        tx.set_f32(rd, f32_fma(-st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2])), st.get_f32(rd)))

    def op_addsub_s(st, mem, insn, slot, tx):
        # addsub.s vd_sum, vd_diff, vs, vt -> vd_sum = vs + vt, vd_diff = vs - vt
        a = st.get_f32(reg_v(slot.operands[2]))
        b = st.get_f32(reg_v(slot.operands[3]))
        tx.set_f32(reg_v(slot.operands[0]), a + b)
        tx.set_f32(reg_v(slot.operands[1]), a - b)

    def op_min_s(st, mem, insn, slot, tx):
        a, b = st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2]))
        if math.isnan(a) or math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), 0x7FC00000)
        elif a == 0.0 and b == 0.0:
            # min(+0, -0) = -0
            ba, bb = st.get_f32_bits(reg_v(slot.operands[1])), st.get_f32_bits(reg_v(slot.operands[2]))
            tx.set_f32_bits(reg_v(slot.operands[0]), ba | bb)
        else:
            tx.set_f32(reg_v(slot.operands[0]), a if a < b else b)

    def op_max_s(st, mem, insn, slot, tx):
        a, b = st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2]))
        if math.isnan(a) or math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), 0x7FC00000)
        elif a == 0.0 and b == 0.0:
            ba, bb = st.get_f32_bits(reg_v(slot.operands[1])), st.get_f32_bits(reg_v(slot.operands[2]))
            tx.set_f32_bits(reg_v(slot.operands[0]), ba & bb)
        else:
            tx.set_f32(reg_v(slot.operands[0]), a if a > b else b)

    def op_minnum_s(st, mem, insn, slot, tx):
        a, b = st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2]))
        if math.isnan(a) and math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), 0x7FC00000)
        elif math.isnan(a):
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[2])))
        elif math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))
        elif a == 0.0 and b == 0.0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])) | st.get_f32_bits(reg_v(slot.operands[2])))
        else:
            tx.set_f32(reg_v(slot.operands[0]), a if a < b else b)

    def op_maxnum_s(st, mem, insn, slot, tx):
        a, b = st.get_f32(reg_v(slot.operands[1])), st.get_f32(reg_v(slot.operands[2]))
        if math.isnan(a) and math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), 0x7FC00000)
        elif math.isnan(a):
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[2])))
        elif math.isnan(b):
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))
        elif a == 0.0 and b == 0.0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])) & st.get_f32_bits(reg_v(slot.operands[2])))
        else:
            tx.set_f32(reg_v(slot.operands[0]), a if a > b else b)

    # Conversions (Note: in BBE32 VFPU, float.s/trunc.s operate directly on v-reg lane 0!)
    def op_float_s(st, mem, insn, slot, tx):
        rd, rs, sh = slot.operands
        val = s32(st.get_f32_bits(reg_v(rs))) if rs.startswith("v") else s32(st.get_a(reg_a(rs)))
        tx.set_f32(reg_v(rd), float(val) * (2.0 ** (-parse_imm(sh))))

    def op_ufloat_s(st, mem, insn, slot, tx):
        rd, rs, sh = slot.operands
        val = st.get_f32_bits(reg_v(rs)) if rs.startswith("v") else st.get_a(reg_a(rs))
        tx.set_f32(reg_v(rd), float(val) * (2.0 ** (-parse_imm(sh))))

    def op_trunc_s(st, mem, insn, slot, tx):
        rd, rs, sh = slot.operands
        iv = f32_trunc_to_i32(st.get_f32(reg_v(rs)), parse_imm(sh))
        if rd.startswith("v"):
            tx.set_f32_bits(reg_v(rd), iv & 0xFFFFFFFF)
        else:
            tx.set_a(reg_a(rd), iv & 0xFFFFFFFF)

    def op_utrunc_s(st, mem, insn, slot, tx):
        rd, rs, sh = slot.operands
        uv = f32_trunc_to_u32(st.get_f32(reg_v(rs)), parse_imm(sh))
        if rd.startswith("v"):
            tx.set_f32_bits(reg_v(rd), uv & 0xFFFFFFFF)
        else:
            tx.set_a(reg_a(rd), uv & 0xFFFFFFFF)

    def op_firound_s(st, mem, insn, slot, tx):
        tx.set_f32(reg_v(slot.operands[0]), f32_round_nearest_even(st.get_f32(reg_v(slot.operands[1]))))

    def op_fifloor_s(st, mem, insn, slot, tx):
        x = st.get_f32(reg_v(slot.operands[1]))
        tx.set_f32(reg_v(slot.operands[0]), x if (math.isnan(x) or math.isinf(x)) else round_f32(math.floor(x)))

    def op_ficeil_s(st, mem, insn, slot, tx):
        x = st.get_f32(reg_v(slot.operands[1]))
        tx.set_f32(reg_v(slot.operands[0]), x if (math.isnan(x) or math.isinf(x)) else round_f32(math.ceil(x)))

    # Conditional FP moves
    def op_movt_s(st, mem, insn, slot, tx):
        cond_op = slot.operands[2]
        bit = (st.vb[reg_vb(cond_op)] & 1) if cond_op.startswith("vb") else ((st.br >> int(cond_op[1:])) & 1)
        if bit:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_movf_s(st, mem, insn, slot, tx):
        cond_op = slot.operands[2]
        bit = (st.vb[reg_vb(cond_op)] & 1) if cond_op.startswith("vb") else ((st.br >> int(cond_op[1:])) & 1)
        if not bit:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_moveqz_s(st, mem, insn, slot, tx):
        if st.get_a(reg_a(slot.operands[2])) == 0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_movnez_s(st, mem, insn, slot, tx):
        if st.get_a(reg_a(slot.operands[2])) != 0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_movltz_s(st, mem, insn, slot, tx):
        if s32(st.get_a(reg_a(slot.operands[2]))) < 0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    def op_movgez_s(st, mem, insn, slot, tx):
        if s32(st.get_a(reg_a(slot.operands[2]))) >= 0:
            tx.set_f32_bits(reg_v(slot.operands[0]), st.get_f32_bits(reg_v(slot.operands[1])))

    # Scalar FP comparisons -> write vb[d] bit 0 (or br bit)
    def make_cmp_s(pred: Callable[[float, float], bool]) -> Handler:
        def fn(st, mem, insn, slot, tx):
            a = st.get_f32(reg_v(slot.operands[1]))
            b = st.get_f32(reg_v(slot.operands[2]))
            res = 1 if pred(a, b) else 0
            dst = slot.operands[0]
            if dst.startswith("vb"):
                tx.set_vb(reg_vb(dst), res)
            else:
                tx.set_br_bit(int(dst[1:]), res)
        return fn

    table["wfr"] = op_wfr
    table["rfr"] = op_rfr
    table["mov.s"] = op_mov_s
    table["const.s"] = op_const_s
    table["abs.s"] = op_abs_s
    table["neg.s"] = op_neg_s
    table["add.s"] = op_add_s
    table["sub.s"] = op_sub_s
    table["mul.s"] = op_mul_s
    table["madd.s"] = op_madd_s
    table["maddn.s"] = op_madd_s
    table["msub.s"] = op_msub_s
    table["msubn.s"] = op_msub_s
    table["addsub.s"] = op_addsub_s
    table["min.s"] = op_min_s
    table["max.s"] = op_max_s
    table["minnum.s"] = op_minnum_s
    table["maxnum.s"] = op_maxnum_s
    table["float.s"] = op_float_s
    table["ufloat.s"] = op_ufloat_s
    table["trunc.s"] = op_trunc_s
    table["utrunc.s"] = op_utrunc_s
    table["firound.s"] = op_firound_s
    table["fifloor.s"] = op_fifloor_s
    table["ficeil.s"] = op_ficeil_s
    table["movt.s"] = op_movt_s
    table["movf.s"] = op_movf_s
    table["moveqz.s"] = op_moveqz_s
    table["movnez.s"] = op_movnez_s
    table["movltz.s"] = op_movltz_s
    table["movgez.s"] = op_movgez_s

    table["oeq.s"] = make_cmp_s(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a == b)
    table["ole.s"] = make_cmp_s(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a <= b)
    table["olt.s"] = make_cmp_s(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a < b)
    table["un.s"] = make_cmp_s(lambda a, b: math.isnan(a) or math.isnan(b))
    table["ueq.s"] = make_cmp_s(lambda a, b: math.isnan(a) or math.isnan(b) or a == b)
    table["ule.s"] = make_cmp_s(lambda a, b: math.isnan(a) or math.isnan(b) or a <= b)
    table["uleq.s"] = table["ule.s"]
    table["ult.s"] = make_cmp_s(lambda a, b: math.isnan(a) or math.isnan(b) or a < b)
    table["ultq.s"] = table["ult.s"]
    table["uneq.s"] = make_cmp_s(lambda a, b: math.isnan(a) or math.isnan(b) or a != b)
    table["oneq.s"] = make_cmp_s(lambda a, b: not (math.isnan(a) or math.isnan(b)) and a != b)

    # Div / sqrt / rsqrt / recip helpers
    table["nexp01.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), xt_nexp01_bits(st.get_f32_bits(reg_v(slot.operands[1]))))
    table["div0.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), xt_div0_bits(st.get_f32_bits(reg_v(slot.operands[1]))))
    table["sqrt0.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), xt_sqrt0_bits(st.get_f32_bits(reg_v(slot.operands[1]))))
    table["recip0.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), xt_recip0_bits(st.get_f32_bits(reg_v(slot.operands[1]))))
    table["rsqrt0.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(reg_v(slot.operands[0]), xt_rsqrt0_bits(st.get_f32_bits(reg_v(slot.operands[1]))))
    table["mkdadj.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(
        reg_v(slot.operands[0]),
        xt_mkdadj_bits(st.get_f32_bits(reg_v(slot.operands[0])), st.get_f32_bits(reg_v(slot.operands[1]))),
    )
    table["mksadj.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(
        reg_v(slot.operands[0]),
        xt_mksadj_bits(st.get_f32_bits(reg_v(slot.operands[1]))),
    )
    table["addexp.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(
        reg_v(slot.operands[0]),
        xt_addexp_bits(st.get_f32_bits(reg_v(slot.operands[0])), st.get_f32_bits(reg_v(slot.operands[1]))),
    )
    table["addexpm.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(
        reg_v(slot.operands[0]),
        xt_addexpm_bits(st.get_f32_bits(reg_v(slot.operands[0])), st.get_f32_bits(reg_v(slot.operands[1]))),
    )
    table["divn.s"] = lambda st, mem, insn, slot, tx: tx.set_f32_bits(
        reg_v(slot.operands[0]),
        xt_divn_bits(
            st.get_f32_bits(reg_v(slot.operands[0])),
            st.get_f32_bits(reg_v(slot.operands[1])),
            st.get_f32_bits(reg_v(slot.operands[2])),
        ),
    )
