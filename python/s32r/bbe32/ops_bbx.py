# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""NXP S32R41 BBX radar-extension instructions (lvec 16x24b, wwv 16x56b, wl 512b, 24b FFT, ORAM, CRLU, stateA..D)."""

from __future__ import annotations

import struct
from typing import Callable

from .flix import BundleTx
from .ir import Instruction, SlotOp
from .memory import Memory
from .ops_bbe import _DSELNX16I_TABLE, _SELNX16I_TABLE, reg_s
from .ops_core import parse_imm, reg_a
from .ops_fp import reg_v, reg_vb
from .state import Bbe32State, s16, s24, s32, s56, sat16, sat24, sat56, u32

Handler = Callable[[Bbe32State, Memory, Instruction, SlotOp, BundleTx], None]


def reg_lvec(op: str) -> int:
    if not op.startswith("lvec"):
        raise ValueError(f"Expected lvec0..15, got {op!r}")
    return int(op[4:])


def reg_wwv(op: str) -> int:
    if not op.startswith("wwv"):
        raise ValueError(f"Expected wwv0..3, got {op!r}")
    return int(op[3:])


def reg_wl(op: str) -> int:
    if not op.startswith("wl"):
        raise ValueError(f"Expected wl0..3, got {op!r}")
    return int(op[2:])


def _read_lvec_mem(mem: Memory, addr: int) -> list[int]:
    """Load 16 x 32-bit words (64 B) into 16 x signed 24-bit lvec lanes (low 24 bits of each 32-bit slot)."""
    raw = mem.read_bytes(addr, 64)
    words = struct.unpack("<16i", raw)
    return [s24(w) for w in words]


def _write_lvec_mem(tx: BundleTx, addr: int, lanes: list[int]) -> None:
    """Store 16 x signed 24-bit lvec lanes as 16 x sign-extended 32-bit words (64 B)."""
    tx.write_mem(addr, struct.pack("<16i", *(s24(x) for x in lanes)))


def _rshift_round_sat24(val: int, sh: int) -> int:
    """Right-shift with round-half-up and signed 24-bit saturation.

    NOTE: Exact silicon midpoint tie-breaking (half-up vs convergent half-to-even vs
    symmetric half-away-from-zero) is not yet verified against real S32R41 hardware /
    Xtensa-ISS (~1 LSB boundary on midpoint ties).
    """
    if sh <= 0:
        return sat24(val)
    # Round-half-away / standard DSP fixed-point rounding (+ 2^(sh-1)) >> sh
    rounded = (val + (1 << (sh - 1))) >> sh
    return sat24(rounded)


def register_bbx_ops(table: dict[str, Handler]) -> None:
    """Populate dispatch table with NXP S32R41 BBX radar-extension instructions."""

    # =====================================================================
    # 1. CRLU & SPT Command / Response Queues
    # =====================================================================
    def op_scrlu(st, mem, insn, slot, tx):
        val = st.get_a(reg_a(slot.operands[0]))
        reg_id = st.get_a(reg_a(slot.operands[1]))
        tx.crlu_writes.append((reg_id, val))

    def op_lcrlu(st, mem, insn, slot, tx):
        reg_id = st.get_a(reg_a(slot.operands[1]))
        tx.set_a(reg_a(slot.operands[0]), st.crlu.get(reg_id, 0))

    def op_ldcq128nb(st, mem, insn, slot, tx):
        # bbx_ldcq128nb a_avail, lvec_d: non-blocking 128-bit SPT command queue pop
        ra = reg_a(slot.operands[0])
        rl = reg_lvec(slot.operands[1])
        if st.spt_cmd_queue:
            raw = st.spt_cmd_queue[0]
            words = list(struct.unpack("<4i", raw[:16].ljust(16, b"\x00")))
            lanes = [s24(w) for w in words] + [0] * 12
            # Store raw 32-bit words directly into low 4 slots for bbx_slv128_i
            tx.set_lvec(rl, words + [0] * 12)
            tx.set_a(ra, 1)
            tx.spt_cmd_pops += 1
        else:
            tx.set_a(ra, 0)

    def op_slv128_i(st, mem, insn, slot, tx):
        # bbx_slv128_i lvec_s, a_ptr, imm: store low 128 bits (4 x u32 words)
        lanes = st.lvec[reg_lvec(slot.operands[0])]
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, struct.pack("<4I", *(w & 0xFFFFFFFF for w in lanes[:4])))

    def op_strq32(st, mem, insn, slot, tx):
        # bbx_strq32 a_val: push 32-bit response word to SPT response queue
        tx.spt_resp_pushes.append(st.get_a(reg_a(slot.operands[0])))

    table["bbx_scrlu"] = op_scrlu
    table["bbx_lcrlu"] = op_lcrlu
    table["bbx_ldcq128nb"] = op_ldcq128nb
    table["bbx_slv128_i"] = op_slv128_i
    table["bbx_strq32"] = op_strq32

    # =====================================================================
    # 2. lvec (16 x 24-bit) <-> vec (16 x 16-bit) / AR / imm conversions & moves
    # =====================================================================
    def op_movll2n(st, mem, insn, slot, tx):
        lanes = st.lvec[reg_lvec(slot.operands[1])]
        tx.set_v_u16(reg_v(slot.operands[0]), [x & 0xFFFF for x in lanes])

    def op_movsl2n(st, mem, insn, slot, tx):
        lanes = st.lvec[reg_lvec(slot.operands[1])]
        tx.set_v_i16(reg_v(slot.operands[0]), [sat16(x) for x in lanes])

    def op_movn2l(st, mem, insn, slot, tx):
        # Sign-extend 16 x int16 vec lanes into 16 x int24 lvec lanes (verified via Rsdk_FftCplx!)
        lanes = st.get_v_i16(reg_v(slot.operands[1]))
        tx.set_lvec(reg_lvec(slot.operands[0]), [s24(x) for x in lanes])

    def op_movl2l(st, mem, insn, slot, tx):
        tx.set_lvec(reg_lvec(slot.operands[0]), list(st.lvec[reg_lvec(slot.operands[1])]))

    def op_movl2lt(st, mem, insn, slot, tx):
        # bbx_movl2lt lvec_d, lvec_s, vb: conditional lane copy where vb[i] == 1
        rd = reg_lvec(slot.operands[0])
        old = st.lvec[rd]
        src = st.lvec[reg_lvec(slot.operands[1])]
        vb = st.vb[reg_vb(slot.operands[2])]
        tx.set_lvec(rd, [src[i] if ((vb >> i) & 1) else old[i] for i in range(16)])

    def op_movi2l(st, mem, insn, slot, tx):
        val = s24(parse_imm(slot.operands[1]))
        tx.set_lvec(reg_lvec(slot.operands[0]), [val] * 16)

    def op_mova2l(st, mem, insn, slot, tx):
        val = s24(st.get_a(reg_a(slot.operands[1])))
        tx.set_lvec(reg_lvec(slot.operands[0]), [val] * 16)

    def op_mova2lt(st, mem, insn, slot, tx):
        # bbx_mova2lt lvec_d, a_s, vb: conditional broadcast of s24(a_s) where vb[i] == 1
        rd = reg_lvec(slot.operands[0])
        old = st.lvec[rd]
        val = s24(st.get_a(reg_a(slot.operands[1])))
        vb = st.vb[reg_vb(slot.operands[2])]
        tx.set_lvec(rd, [val if ((vb >> i) & 1) else old[i] for i in range(16)])

    def op_movl2a(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.lvec[reg_lvec(slot.operands[1])][0] & 0xFFFFFFFF)

    def op_mova2ww(st, mem, insn, slot, tx):
        val = s56(s32(st.get_a(reg_a(slot.operands[1]))))
        tx.set_wwv(reg_wwv(slot.operands[0]), [val] * 16)

    def op_movww2ww(st, mem, insn, slot, tx):
        tx.set_wwv(reg_wwv(slot.operands[0]), list(st.wwv[reg_wwv(slot.operands[1])]))

    table["bbx_movll2n"] = op_movll2n
    table["bbx_movsl2n"] = op_movsl2n
    table["bbx_movn2l"] = op_movn2l
    table["bbx_movl2l"] = op_movl2l
    table["bbx_movl2lt"] = op_movl2lt
    table["bbx_movi2l"] = op_movi2l
    table["bbx_mova2l"] = op_mova2l
    table["bbx_mova2lt"] = op_mova2lt
    table["bbx_movl2a"] = op_movl2a
    table["bbx_mova2ww"] = op_mova2ww
    table["bbx_movww2ww"] = op_movww2ww

    # =====================================================================
    # 3. lvec 64-byte load/store (aligned, post-inc, indexed, unaligned)
    # =====================================================================
    def op_lvnx24_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_lvec(reg_lvec(slot.operands[0]), _read_lvec_mem(mem, addr))

    def op_lvnx24_ip(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        tx.set_lvec(reg_lvec(slot.operands[0]), _read_lvec_mem(mem, addr))
        tx.set_a(ra, u32(addr + parse_imm(slot.operands[2])))

    def op_lvnx24_x(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + s32(st.get_a(reg_a(slot.operands[2]))))
        tx.set_lvec(reg_lvec(slot.operands[0]), _read_lvec_mem(mem, addr))

    def op_lvnx24_xp(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        off = s32(st.get_a(reg_a(slot.operands[2])))
        tx.set_lvec(reg_lvec(slot.operands[0]), _read_lvec_mem(mem, addr))
        tx.set_a(ra, u32(addr + off))

    def op_svnx24_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        _write_lvec_mem(tx, addr, st.lvec[reg_lvec(slot.operands[0])])

    def op_svnx24_ip(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        _write_lvec_mem(tx, addr, st.lvec[reg_lvec(slot.operands[0])])
        tx.set_a(ra, u32(addr + parse_imm(slot.operands[2])))

    def op_svnx24_x(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + s32(st.get_a(reg_a(slot.operands[2]))))
        _write_lvec_mem(tx, addr, st.lvec[reg_lvec(slot.operands[0])])

    def op_savnx24_xp(st, mem, insn, slot, tx):
        # Variable-length unaligned lvec store (up to 64 bytes)
        lanes = st.lvec[reg_lvec(slot.operands[0])]
        ra = reg_a(slot.operands[2])
        ptr = st.get_a(ra)
        nbytes = min(64, max(0, s32(st.get_a(reg_a(slot.operands[3])))))
        raw = struct.pack("<16i", *(s24(x) for x in lanes))
        if nbytes > 0:
            tx.write_mem(ptr, raw[:nbytes])
        tx.set_a(ra, u32(ptr + nbytes))

    def op_ssnx24_i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, struct.pack("<i", s24(st.lvec[reg_lvec(slot.operands[0])][0])))

    def op_spnx24_xp(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        addr = st.get_a(ra)
        lanes = st.lvec[reg_lvec(slot.operands[0])]
        tx.write_mem(addr, struct.pack("<2i", s24(lanes[0]), s24(lanes[1])))
        tx.set_a(ra, u32(addr + s32(st.get_a(reg_a(slot.operands[2])))))

    table["bbx_lvnx24_i"] = op_lvnx24_i
    table["bbx_lvnx24_ip"] = op_lvnx24_ip
    table["bbx_lvnx24_x"] = op_lvnx24_x
    table["bbx_lvnx24_xp"] = op_lvnx24_xp
    table["bbx_svnx24_i"] = op_svnx24_i
    table["bbx_svnx24_ip"] = op_svnx24_ip
    table["bbx_svnx24_x"] = op_svnx24_x
    table["bbx_savnx24_xp"] = op_savnx24_xp
    table["bbx_ssnx24_i"] = op_ssnx24_i
    table["bbx_spnx24_xp"] = op_spnx24_xp

    # =====================================================================
    # 4. BBX 24-bit ALU, Shift, Compare, Max, Shuffle, Select, Replicate
    # =====================================================================
    def op_sllsnx24(st, mem, insn, slot, tx):
        # bbx_sllsnx24 lvec_d, lvec_s, s_shift: saturating 24-bit left shift per lane
        src = st.lvec[reg_lvec(slot.operands[1])]
        shs = st.s[reg_s(slot.operands[2])]
        tx.set_lvec(reg_lvec(slot.operands[0]), [sat24(x << (sh & 31)) for x, sh in zip(src, shs)])

    def op_negnx24t(st, mem, insn, slot, tx):
        # bbx_negnx24t lvec_d, lvec_s, vb: negate lane i where vb[i]==1, else keep lvec_s[i]
        src = st.lvec[reg_lvec(slot.operands[1])]
        vb = st.vb[reg_vb(slot.operands[2])]
        tx.set_lvec(reg_lvec(slot.operands[0]), [sat24(-src[i]) if ((vb >> i) & 1) else src[i] for i in range(16)])

    def op_ltnx24(st, mem, insn, slot, tx):
        a = st.lvec[reg_lvec(slot.operands[1])]
        b = st.lvec[reg_lvec(slot.operands[2])]
        mask = 0
        for i in range(16):
            if a[i] < b[i]:
                mask |= 1 << i
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    def op_ltenx24(st, mem, insn, slot, tx):
        a = st.lvec[reg_lvec(slot.operands[1])]
        b = st.lvec[reg_lvec(slot.operands[2])]
        mask = 0
        for i in range(16):
            if a[i] <= b[i]:
                mask |= 1 << i
        tx.set_vb(reg_vb(slot.operands[0]), mask)

    def op_maxnx24(st, mem, insn, slot, tx):
        a = st.lvec[reg_lvec(slot.operands[1])]
        b = st.lvec[reg_lvec(slot.operands[2])]
        tx.set_lvec(reg_lvec(slot.operands[0]), [x if x >= y else y for x, y in zip(a, b)])

    def op_rmaxnx24(st, mem, insn, slot, tx):
        # Horizontal signed 24-bit max reduction broadcast to all 16 lanes (verified via Rsdk_GlbMaxThresh!)
        best = max(st.lvec[reg_lvec(slot.operands[1])])
        tx.set_lvec(reg_lvec(slot.operands[0]), [best] * 16)

    def op_swpnx24c(st, mem, insn, slot, tx):
        # Swap real and imaginary 24-bit lanes in each of the 8 complex pairs (verified via Rsdk_Mag2!)
        src = st.lvec[reg_lvec(slot.operands[1])]
        out = [0] * 16
        for k in range(8):
            out[2 * k] = src[2 * k + 1]
            out[2 * k + 1] = src[2 * k]
        tx.set_lvec(reg_lvec(slot.operands[0]), out)

    def op_shfnx24(st, mem, insn, slot, tx):
        # bbx_shfnx24 lvec_d, lvec_s, s_sel: 16-lane permutation via vsaN s0..s7
        src = st.lvec[reg_lvec(slot.operands[1])]
        sel = st.s[reg_s(slot.operands[2])]
        tx.set_lvec(reg_lvec(slot.operands[0]), [src[sel[i] & 15] for i in range(16)])

    def op_repnx24(st, mem, insn, slot, tx):
        val = st.lvec[reg_lvec(slot.operands[1])][parse_imm(slot.operands[2]) & 15]
        tx.set_lvec(reg_lvec(slot.operands[0]), [val] * 16)

    def op_repnx24t(st, mem, insn, slot, tx):
        rd = reg_lvec(slot.operands[0])
        old = st.lvec[rd]
        val = st.lvec[reg_lvec(slot.operands[1])][parse_imm(slot.operands[2]) & 15]
        vb = st.vb[reg_vb(slot.operands[3])]
        tx.set_lvec(rd, [val if ((vb >> i) & 1) else old[i] for i in range(16)])

    def op_repnx24c(st, mem, insn, slot, tx):
        src = st.lvec[reg_lvec(slot.operands[1])]
        k = parse_imm(slot.operands[2]) & 7
        re, im = src[2 * k], src[2 * k + 1]
        tx.set_lvec(reg_lvec(slot.operands[0]), [re if (i & 1) == 0 else im for i in range(16)])

    def op_selnx24(st, mem, insn, slot, tx):
        # bbx_selnx24 lvec_d, lvec_s, imm: extract lane `imm` into lane 0 (broadcast/place at lane 0; verified via cmd_handlers.c!)
        val = st.lvec[reg_lvec(slot.operands[1])][parse_imm(slot.operands[2]) & 15]
        tx.set_lvec(reg_lvec(slot.operands[0]), [val] * 16)

    def make_selnx24_sel(sel_attr: str) -> Handler:
        def fn(st, mem, insn, slot, tx):
            # bbx_selnx24s0/s1 lvec_d, lvec_hi, lvec_lo
            hi = st.lvec[reg_lvec(slot.operands[1])]
            lo = st.lvec[reg_lvec(slot.operands[2])]
            imm = getattr(st, sel_attr)
            pat = _SELNX16I_TABLE.get(imm)
            if pat is None:
                raise NotImplementedError(f"{slot.mnemonic} pattern {sel_attr}={imm} not mapped ({slot.raw_text})")
            comb = lo + hi
            tx.set_lvec(reg_lvec(slot.operands[0]), [comb[idx] for idx in pat])
        return fn

    def make_dselnx24_sel(sel_attr: str) -> Handler:
        def fn(st, mem, insn, slot, tx):
            # bbx_dselnx24s0/s1 lvec_hi_out, lvec_lo_out, lvec_hi_in, lvec_lo_in
            hi_in = st.lvec[reg_lvec(slot.operands[2])]
            lo_in = st.lvec[reg_lvec(slot.operands[3])]
            imm = getattr(st, sel_attr)
            pats = _DSELNX16I_TABLE.get(imm)
            if pats is None:
                raise NotImplementedError(f"{slot.mnemonic} pattern {sel_attr}={imm} not mapped ({slot.raw_text})")
            hi_pat, lo_pat = pats
            comb = lo_in + hi_in
            tx.set_lvec(reg_lvec(slot.operands[0]), [comb[idx] for idx in hi_pat])
            tx.set_lvec(reg_lvec(slot.operands[1]), [comb[idx] for idx in lo_pat])
        return fn

    table["bbx_sllsnx24"] = op_sllsnx24
    table["bbx_negnx24t"] = op_negnx24t
    table["bbx_ltnx24"] = op_ltnx24
    table["bbx_ltenx24"] = op_ltenx24
    table["bbx_maxnx24"] = op_maxnx24
    table["bbx_rmaxnx24"] = op_rmaxnx24
    table["bbx_swpnx24c"] = op_swpnx24c
    table["bbx_shfnx24"] = op_shfnx24
    table["bbx_repnx24"] = op_repnx24
    table["bbx_repnx24t"] = op_repnx24t
    table["bbx_repnx24c"] = op_repnx24c
    table["bbx_selnx24"] = op_selnx24
    table["bbx_selnx24s0"] = make_selnx24_sel("bbx_selects0")
    table["bbx_selnx24s1"] = make_selnx24_sel("bbx_selects1")
    table["bbx_dselnx24s0"] = make_dselnx24_sel("bbx_selects0")
    table["bbx_dselnx24s1"] = make_dselnx24_sel("bbx_selects1")

    # =====================================================================
    # 5. BBX 24-bit Radix-4 FFT Butterfly & Q0.23 Complex Twiddle Multiply
    # =====================================================================
    def op_fftmulnx24cpackq(st, mem, insn, slot, tx):
        # bbx_fftmulnx24cpackq lvec_d, lvec_a, lvec_w: 8-lane Q0.23 complex mul with rounding & 24b sat
        a = st.lvec[reg_lvec(slot.operands[1])]
        w = st.lvec[reg_lvec(slot.operands[2])]
        out = [0] * 16
        for k in range(8):
            ar, ai = a[2 * k], a[2 * k + 1]
            wr, wi = w[2 * k], w[2 * k + 1]
            pr = ar * wr - ai * wi
            pi = ar * wi + ai * wr
            out[2 * k] = _rshift_round_sat24(pr, 23)
            out[2 * k + 1] = _rshift_round_sat24(pi, 23)
        tx.set_lvec(reg_lvec(slot.operands[0]), out)

    def make_fftadd4(sa_attr: str, sb_attr: str, sh_bitpos: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            # bbx_fftadd4sabnx24 / scdnx24 lvec_d, x0, x1, mode(0..3), imm5
            # Verified via Rsdk_FftCplx + Rsdk_SplitFftCplxto2Cplx:
            #   mode 0: x0 + x1 + x2 + x3
            #   mode 1: x0 + j*x1 - x2 - j*x3
            #   mode 2: x0 - x1 + x2 - x3
            #   mode 3: x0 - j*x1 - x2 + j*x3
            x0 = st.lvec[reg_lvec(slot.operands[1])]
            x1 = st.lvec[reg_lvec(slot.operands[2])]
            x2 = getattr(st, sa_attr)
            x3 = getattr(st, sb_attr)
            mode = parse_imm(slot.operands[3]) & 3
            extra_sh = parse_imm(slot.operands[4]) & 31
            sh = ((st.bbx_ur_fft_states >> sh_bitpos) & 3) + extra_sh
            out = [0] * 16
            for k in range(8):
                r0, i0 = x0[2 * k], x0[2 * k + 1]
                r1, i1 = x1[2 * k], x1[2 * k + 1]
                r2, i2 = x2[2 * k], x2[2 * k + 1]
                r3, i3 = x3[2 * k], x3[2 * k + 1]
                if mode == 0:
                    re = r0 + r1 + r2 + r3
                    im = i0 + i1 + i2 + i3
                elif mode == 1:
                    re = r0 - i1 - r2 + i3
                    im = i0 + r1 - i2 - r3
                elif mode == 2:
                    re = r0 - r1 + r2 - r3
                    im = i0 - i1 + i2 - i3
                else:  # mode == 3
                    re = r0 + i1 - r2 - i3
                    im = i0 - r1 - i2 + r3
                out[2 * k] = _rshift_round_sat24(re, sh)
                out[2 * k + 1] = _rshift_round_sat24(im, sh)
            tx.set_lvec(reg_lvec(slot.operands[0]), out)
        return fn

    table["bbx_fftmulnx24cpackq"] = op_fftmulnx24cpackq
    table["bbx_fftadd4sabnx24"] = make_fftadd4("bbx_state_a", "bbx_state_b", 8)
    table["bbx_fftadd4scdnx24"] = make_fftadd4("bbx_state_c", "bbx_state_d", 10)

    # =====================================================================
    # 6. BBX walign (wl0..3) & wwv (16 x 56-bit)
    # =====================================================================
    def op_lwalign_i(st, mem, insn, slot, tx):
        rwl = reg_wl(slot.operands[0])
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_wl(rwl, mem.read_bytes(addr & ~63, 64), addr & 63)

    def op_swalign_i(st, mem, insn, slot, tx):
        rwl = reg_wl(slot.operands[0])
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr & ~63, bytes(st.wl[rwl]))

    def op_movlww2wl(st, mem, insn, slot, tx):
        lanes = st.wwv[reg_wwv(slot.operands[1])][:8]
        tx.set_wl(reg_wl(slot.operands[0]), struct.pack("<8q", *lanes), 0)

    def op_movhww2wl(st, mem, insn, slot, tx):
        lanes = st.wwv[reg_wwv(slot.operands[1])][8:16]
        tx.set_wl(reg_wl(slot.operands[0]), struct.pack("<8q", *lanes), 0)

    def op_mov2xwl2ww(st, mem, insn, slot, tx):
        hi = list(struct.unpack("<8q", st.wl[reg_wl(slot.operands[1])]))
        lo = list(struct.unpack("<8q", st.wl[reg_wl(slot.operands[2])]))
        tx.set_wwv(reg_wwv(slot.operands[0]), [s56(x) for x in (lo + hi)])

    def op_mulanx24(st, mem, insn, slot, tx):
        rw = reg_wwv(slot.operands[0])
        acc = st.wwv[rw]
        a = st.lvec[reg_lvec(slot.operands[1])]
        b = st.lvec[reg_lvec(slot.operands[2])]
        tx.set_wwv(rw, [s56(c + x * y) for c, x, y in zip(acc, a, b)])

    def op_mulnx24c(st, mem, insn, slot, tx):
        a = st.lvec[reg_lvec(slot.operands[1])]
        b = st.lvec[reg_lvec(slot.operands[2])]
        out = [0] * 16
        for k in range(8):
            ar, ai = a[2 * k], a[2 * k + 1]
            br, bi = b[2 * k], b[2 * k + 1]
            out[2 * k] = s56(ar * br - ai * bi)
            out[2 * k + 1] = s56(ar * bi + ai * br)
        tx.set_wwv(reg_wwv(slot.operands[0]), out)

    def op_packvnx56(st, mem, insn, slot, tx):
        # bbx_packvnx56 lvec_d, wwv_s, s_shift: arithmetic right-shift 56b lanes by s[i] and saturate to 24b
        src = st.wwv[reg_wwv(slot.operands[1])]
        shs = st.s[reg_s(slot.operands[2])]
        tx.set_lvec(reg_lvec(slot.operands[0]), [sat24(x >> (sh & 63)) for x, sh in zip(src, shs)])

    table["bbx_lwalign_i"] = op_lwalign_i
    table["bbx_swalign_i"] = op_swalign_i
    table["bbx_movlww2wl"] = op_movlww2wl
    table["bbx_movhww2wl"] = op_movhww2wl
    table["bbx_mov2xwl2ww"] = op_mov2xwl2ww
    table["bbx_mulanx24"] = op_mulanx24
    table["bbx_mulnx24c"] = op_mulnx24c
    table["bbx_packvnx56"] = op_packvnx56

    # =====================================================================
    # 7. BBX ORAM Bank Accesses (RLU0/RLU1/WLU0) & SPT W-Register Accesses
    # =====================================================================
    def op_initopbr(st, mem, insn, slot, tx):
        # bbx_initopbr a_junk, a_breg (breg = op_br0 | (op_br1 << 8) | (op_bw0 << 16); verified via RsdkBbe32OsCfar!)
        breg = st.get_a(reg_a(slot.operands[1]))
        tx.set_attr("bbx_opbr0", breg & 0xFF)
        tx.set_attr("bbx_opbr1", (breg >> 8) & 0xFF)
        tx.set_attr("bbx_opbw0", (breg >> 16) & 0xFF)
        tx.set_a(reg_a(slot.operands[0]), 0)

    def make_lob_nx16(bank_attr: str) -> Handler:
        def fn(st, mem, insn, slot, tx):
            bank = getattr(st, bank_attr)
            col = s32(st.get_a(reg_a(slot.operands[1]))) + parse_imm(slot.operands[2])
            raw = bytes(st.oram.get((bank, col), bytearray(32)))[:32].ljust(32, b"\x00")
            tx.set_v_bytes(reg_v(slot.operands[0]), raw)
        return fn

    def op_sob0nx16_i(st, mem, insn, slot, tx):
        bank = st.bbx_opbw0
        col = s32(st.get_a(reg_a(slot.operands[1]))) + parse_imm(slot.operands[3])
        vb = st.vb[reg_vb(slot.operands[2])]
        src = st.v[reg_v(slot.operands[0])]
        cur = bytearray(st.oram.get((bank, col), bytearray(32)))[:32].ljust(32, b"\x00")
        cur = bytearray(cur)
        for lane in range(16):
            if (vb >> lane) & 1:
                cur[2 * lane : 2 * lane + 2] = src[2 * lane : 2 * lane + 2]
        tx.oram_writes.append((bank, col, bytes(cur)))

    def op_lob0nx24_ip(st, mem, insn, slot, tx):
        ra = reg_a(slot.operands[1])
        col = s32(st.get_a(ra))
        raw = bytes(st.oram.get((st.bbx_opbr0, col), bytearray(64)))[:64].ljust(64, b"\x00")
        tx.set_lvec(reg_lvec(slot.operands[0]), [s24(w) for w in struct.unpack("<16i", raw)])
        tx.set_a(ra, u32(col + parse_imm(slot.operands[2])))

    def op_llu0nx24_i(st, mem, insn, slot, tx):
        # bbx_llu0nx24_i lvec_d, a_widx, imm: load SPT W-register (16x24b)
        idx = s32(st.get_a(reg_a(slot.operands[1]))) + parse_imm(slot.operands[2])
        tx.set_lvec(reg_lvec(slot.operands[0]), list(st.spt_wregs.get(idx, [0] * 16)))

    def op_slu0nx24_i(st, mem, insn, slot, tx):
        idx = s32(st.get_a(reg_a(slot.operands[1]))) + parse_imm(slot.operands[3])
        vb = st.vb[reg_vb(slot.operands[2])]
        src = st.lvec[reg_lvec(slot.operands[0])]
        cur = list(st.spt_wregs.get(idx, [0] * 16))
        merged = [src[i] if ((vb >> i) & 1) else cur[i] for i in range(16)]
        tx.wreg_writes.append((idx, merged))

    def op_slu0nx16_i(st, mem, insn, slot, tx):
        idx = s32(st.get_a(reg_a(slot.operands[1]))) + parse_imm(slot.operands[3])
        vb = st.vb[reg_vb(slot.operands[2])]
        src = st.get_v_i16(reg_v(slot.operands[0]))
        cur = list(st.spt_wregs.get(idx, [0] * 16))
        merged = [src[i] if ((vb >> i) & 1) else cur[i] for i in range(16)]
        tx.wreg_writes.append((idx, merged))

    def op_slu0nx24_ip(st, mem, insn, slot, tx):
        # Operand order may be (a_base, lvec_s, vb, imm) or (lvec_s, a_base, vb, imm)
        if slot.operands[0].startswith("a"):
            ra = reg_a(slot.operands[0])
            rl = reg_lvec(slot.operands[1])
        else:
            rl = reg_lvec(slot.operands[0])
            ra = reg_a(slot.operands[1])
        idx = s32(st.get_a(ra))
        vb = st.vb[reg_vb(slot.operands[2])]
        src = st.lvec[rl]
        cur = list(st.spt_wregs.get(idx, [0] * 16))
        merged = [src[i] if ((vb >> i) & 1) else cur[i] for i in range(16)]
        tx.wreg_writes.append((idx, merged))
        tx.set_a(ra, u32(idx + parse_imm(slot.operands[3])))

    table["bbx_initopbr"] = op_initopbr
    table["bbx_lob0nx16_i"] = make_lob_nx16("bbx_opbr0")
    table["bbx_lob1nx16_i"] = make_lob_nx16("bbx_opbr1")
    table["bbx_sob0nx16_i"] = op_sob0nx16_i
    table["bbx_lob0nx24_ip"] = op_lob0nx24_ip
    table["bbx_llu0nx24_i"] = op_llu0nx24_i
    table["bbx_slu0nx16_i"] = op_slu0nx16_i
    table["bbx_slu0nx24_i"] = op_slu0nx24_i
    table["bbx_slu0nx24_ip"] = op_slu0nx24_ip

    # =====================================================================
    # 8. BBX stateA..D, state0 & selects0/1
    # =====================================================================
    for ch in ("a", "b", "c", "d"):
        attr = f"bbx_state_{ch}"

        def make_ld_i(a_name: str) -> Handler:
            def fn(st, mem, insn, slot, tx):
                addr = u32(st.get_a(reg_a(slot.operands[0])) + parse_imm(slot.operands[1]))
                tx.set_attr(a_name, _read_lvec_mem(mem, addr))
            return fn

        def make_ld_xp(a_name: str) -> Handler:
            def fn(st, mem, insn, slot, tx):
                ra = reg_a(slot.operands[0])
                addr = st.get_a(ra)
                tx.set_attr(a_name, _read_lvec_mem(mem, addr))
                tx.set_a(ra, u32(addr + s32(st.get_a(reg_a(slot.operands[1])))))
            return fn

        def make_l2s(a_name: str) -> Handler:
            def fn(st, mem, insn, slot, tx):
                tx.set_attr(a_name, list(st.lvec[reg_lvec(slot.operands[0])]))
            return fn

        def make_s2l(a_name: str) -> Handler:
            def fn(st, mem, insn, slot, tx):
                tx.set_lvec(reg_lvec(slot.operands[0]), list(getattr(st, a_name)))
            return fn

        table[f"bbx_load{ch}_i"] = make_ld_i(attr)
        table[f"bbx_load{ch}_xp"] = make_ld_xp(attr)
        table[f"bbx_movl2s{ch}"] = make_l2s(attr)
        table[f"bbx_movs{ch}2l"] = make_s2l(attr)

    table["bbx_lds0"] = lambda st, mem, insn, slot, tx: tx.set_attr(
        "bbx_state0", bytearray(mem.read_bytes(u32(st.get_a(reg_a(slot.operands[0])) + parse_imm(slot.operands[1])), 16))
    )
    table["bbx_sts0"] = lambda st, mem, insn, slot, tx: tx.write_mem(
        u32(st.get_a(reg_a(slot.operands[0])) + parse_imm(slot.operands[1])), bytes(st.bbx_state0)
    )
    table["bbx_movi2s0"] = lambda st, mem, insn, slot, tx: tx.set_attr("bbx_selects0", parse_imm(slot.operands[0]) & 0x3F)
    table["bbx_movi2s1"] = lambda st, mem, insn, slot, tx: tx.set_attr("bbx_selects1", parse_imm(slot.operands[0]) & 0x3F)
