# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Pure-Python lossless NXP SPT 3.x (`.pspt`) disassembler & CLI.

Disassembles 128-bit little-endian SPT 3.5 microcode into canonical,
re-assemblable `.pspt` text (mirroring `core/spt35/spt35_pspt.c` and
round-tripping 0-bit exact through `s32r.spt35_asm.assemble_pspt()`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping

_SHFT_NAMES = (".nosft", ".shift1", ".shift2", ".shift3", ".shift4", ".shift8")
_WIN_TYPE_NAMES = (".no_win", ".cmplx_win", ".real_win_im_tram", ".real_win_real_tram")
_OVS_NAMES = (
    ".noovs", ".ovs2", ".ovs4", ".ovs8", ".ovs16",
    ".ovs32", ".ovs64", ".ovs128", ".ovs256", ".ovs512",
)
_MCA_MOD_NAMES = (
    ".mod0", ".mod2", ".mod4", ".mod8", ".mod16",
    ".mod32", ".mod64", ".mod128", ".mod256", ".mod512",
)
_ADPTV_OFST_NAMES = (
    ".bits_0_5", ".bits_6_11", ".bits_12_17", ".bits_18_23",
    ".bits_24_29", ".bits_30_35", ".bits_36_41", ".bits_42_47",
)
_FFT_RPT_NAMES = ("", ".fft8", ".fft16", ".fft32")
_DT2_NAMES = (".real", ".cmplx", ".log2")
_PRE_NAMES = (".no_preproc", ".abs_abs_proc", ".abs_mag_proc")
_COPY_TYPE_NAMES = (
    "simple", "threshold_ge", "threshold_lt", "trans",
    "real_pack", "imag_pack", "unpack", "partial_real",
    "partial_imag", "partial_r2i", "partial_i2r", "clear",
    "shift", "trans_fwd_8x8", "trans_bck_8x8", "trans_fwd_8x4",
    "trans_bck_4x8", "threshold_gt", "threshold_ge_step",
    "threshold_gt_step", "threshold_lt_step", "scat_gath",
)
_PDMA_PACK_NAMES: dict[int, str] = {
    0: ".16cmplx", 1: ".24cmplx", 2: ".24real", 3: ".16real",
    4: ".48bin", 5: ".16swap", 6: ".16clubbing",
    16: ".CP4D", 17: ".CP4Q", 18: ".CP4Q_FMTA", 19: ".CP4Q_FMTB",
    20: ".CP8D_FMTA", 21: ".CP8D_FMTB", 22: ".CP8D_FMTC",
    23: ".CP16_FMTA", 24: ".CP16_FMTB", 25: ".CP16_FMTC",
    26: ".CP16_FMTD", 27: ".CP32_FMTB",
    34: ".abs_8_untagged", 35: ".idx_8_untagged", 36: ".idx_sum8_untagged",
    37: ".abs_8_tagged", 38: ".idx_8_tagged", 39: ".idx_sum8_tagged",
    40: ".abs_16_untagged", 41: ".idx_16_untagged", 42: ".idx_sum16_untagged",
    43: ".abs_16_tagged", 44: ".idx_16_tagged", 45: ".idx_sum16_tagged",
    46: ".abs_24_untagged", 47: ".idx_24_untagged", 48: ".idx_sum24_untagged",
    49: ".abs_24_tagged", 50: ".idx_24_tagged", 51: ".idx_sum24_tagged",
    52: ".abs_32_untagged", 53: ".idx_32_untagged", 54: ".idx_sum32_untagged",
}


def format_spt_addr(addr: int, *, symbolize: bool = True) -> str:
    """Format a 16-bit SPT internal address as `WR_n`, `TR_b_c_s`, `OR_b_c_s`, or hex."""
    a = addr & 0xFFFF
    if symbolize:
        if a <= 47:
            return f"WR_{a}"
        if 0x4000 <= a <= 0x5FFF:
            off = a - 0x4000
            return f"TR_{off >> 12}_{(off >> 3) & 0x1FF}_{off & 7}"
        if a >= 0x8000:
            off = a - 0x8000
            return f"OR_{off >> 12}_{(off >> 3) & 0x1FF}_{off & 7}"
    return f"0x{a:04x}"


def _fmt_wr6(wr: int, symbolize: bool) -> str:
    w = wr & 0x3F
    if symbolize and w <= 47:
        return f"WR_{w}"
    return f"0x{w:x}"


def _bits(word: int, hi: int, lo: int) -> int:
    return (word >> lo) & ((1 << (hi - lo + 1)) - 1)


def _mask(hi: int, lo: int) -> int:
    return ((1 << (hi - lo + 1)) - 1) << lo


def _format_insn_raw(
    word: int,
    pc: int,
    *,
    symbolize: bool = True,
    jump_label: str | None = None,
) -> tuple[str, bool]:
    """Decode one 128-bit SPT 3.x instruction.

    Returns `(pspt_text, has_unknown_bits)`. When `has_unknown_bits` is True,
    the instruction is either an unknown opcode or carries non-zero reserved
    bits outside the formatted `.pspt` syntax.
    """
    op = _bits(word, 127, 122)
    used = _mask(127, 122)
    bad = False
    fa = lambda a: format_spt_addr(a, symbolize=symbolize)  # noqa: E731
    fw = lambda r: _fmt_wr6(r, symbolize)  # noqa: E731

    if op == 0x04:  # stop
        text = "stop"

    elif op == 0x06:  # next
        text = "next"

    elif op == 0x01:  # set
        mode = _bits(word, 121, 121)
        ima = _bits(word, 109, 109)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        imm = _bits(word, 47, 0)
        used |= _mask(121, 121)
        if mode == 0:
            used |= _mask(79, 64) | _mask(47, 0)
            text = f"set #0x{imm:x}, {fa(dst)}"
        elif ima:
            used |= _mask(109, 109) | _mask(95, 80)
            text = f"set.ind {fa(src)}"
        else:
            used |= _mask(95, 64)
            text = f"set {fa(src)}, {fa(dst)}"

    elif op == 0x02:  # get
        ima = _bits(word, 109, 109)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        used |= _mask(109, 109) | _mask(95, 80)
        if ima:
            text = f"get.ind {fa(src)}"
        else:
            used |= _mask(79, 64)
            text = f"get {fa(src)}, {fa(dst)}"

    elif op in (0x03, 0x0B):  # add / sub
        mn = "add" if op == 0x03 else "sub"
        mode = _bits(word, 121, 121)
        sh = _bits(word, 120, 120)
        mod = _bits(word, 100, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        src2 = _bits(word, 63, 48)
        imm = _bits(word, 47, 0)
        used |= _mask(121, 120) | _mask(100, 64)
        sh_tok = ".shift" if sh else ".noshift"
        if mode == 0:
            used |= _mask(47, 0)
            text = f"{mn} {sh_tok} .mod{mod} {fa(src)}, #0x{imm:x}, {fa(dst)}"
        else:
            used |= _mask(63, 48)
            text = f"{mn} {sh_tok} .mod{mod} {fa(src)}, {fa(src2)}, {fa(dst)}"

    elif op == 0x0C:  # cmp
        mode = _bits(word, 121, 121)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        src2 = _bits(word, 63, 48)
        imm = _bits(word, 47, 0)
        used |= _mask(121, 121) | _mask(95, 64)
        if mode == 0:
            used |= _mask(47, 0)
            text = f"cmp {fa(src)}, #0x{imm:x}, {fa(dst)}"
        else:
            used |= _mask(63, 48)
            text = f"cmp {fa(src)}, {fa(src2)}, {fa(dst)}"

    elif op == 0x0E:  # sel
        mode = _bits(word, 121, 121)
        wr = _bits(word, 85, 80)
        dst = _bits(word, 79, 64)
        s2 = _bits(word, 63, 48)
        s3 = _bits(word, 47, 32)
        s1 = _bits(word, 31, 16)
        used |= _mask(121, 121) | _mask(85, 80) | _mask(79, 64) | _mask(47, 16)
        if mode:
            im = _bits(word, 120, 120)
            used |= _mask(120, 120) | _mask(63, 48)
            text = f"sel {'.im' if im else '.re'} {fw(wr)}, {fa(s1)}, {fa(s2)}, {fa(s3)}, {fa(dst)}"
        else:
            bit = _bits(word, 120, 117)
            used |= _mask(120, 117)
            if s2 != 0:
                used |= _mask(63, 48)
                text = f"sel .bit{bit} {fw(wr)}, {fa(s1)}, {fa(s2)}, {fa(s3)}, {fa(dst)}"
            else:
                text = f"sel .bit{bit} {fw(wr)}, {fa(s1)}, {fa(s3)}, {fa(dst)}"

    elif op == 0x0D:  # jump
        cond = _bits(word, 121, 121)
        sel = _bits(word, 120, 117)
        wr = _bits(word, 85, 80)
        rel = _bits(word, 63, 32)
        tgt = (pc + rel) & 0xFFFFFFFF
        used |= _mask(121, 121) | _mask(63, 32)
        tgt_str = jump_label if jump_label is not None else f"0x{tgt:08x}"
        if cond:
            used |= _mask(120, 117) | _mask(85, 80)
            text = f"jump .bit{sel}, {fw(wr)}, {tgt_str}"
        else:
            text = f"jump {tgt_str}"

    elif op == 0x05:  # loop
        mode = _bits(word, 121, 121)
        used |= _mask(121, 121)
        if mode:
            wr = _bits(word, 85, 80)
            used |= _mask(85, 80)
            text = f"loop.reg {fw(wr)}"
        else:
            cnt = _bits(word, 111, 96)
            used |= _mask(111, 96)
            text = f"loop #{cnt}"

    elif op == 0x0F:  # repeat
        cnt = _bits(word, 108, 96)
        i0 = _bits(word, 63, 48)
        i1 = _bits(word, 47, 32)
        i2 = _bits(word, 31, 16)
        i3 = _bits(word, 15, 0)
        used |= _mask(108, 96) | _mask(63, 0)
        text = f"repeat {cnt}, {i0}, {i1}, {i2}, {i3}"

    elif op == 0x09:  # evt
        evts = (".cs", ".cpu", ".ext", ".int")
        lvl = _bits(word, 121, 121)
        tp = _bits(word, 120, 119)
        ev = _bits(word, 98, 96)
        used |= _mask(121, 119) | _mask(98, 96)
        text = f"evt{evts[tp]} {'.high' if lvl else '.low'} {ev}"

    elif op == 0x08:  # wait
        evts = (".cs", ".cpu", ".ext", ".int")
        tp = _bits(word, 120, 119)
        ev = _bits(word, 102, 96)
        used |= _mask(120, 119) | _mask(102, 96)
        text = f"wait{evts[tp]} {ev}"

    elif op == 0x07:  # sync
        st = ("", ".pdma", ".thread", ".dsp")
        tp = _bits(word, 121, 120)
        sid = _bits(word, 4, 0)
        used |= _mask(121, 120) | _mask(4, 0)
        if tp == 0 and sid == 0:
            text = "sync"
        elif tp == 3 and sid == 0:
            text = "sync.dsp"
        else:
            text = f"sync{st[tp]} {sid}"

    elif op == 0x0A:  # watchdog
        trs = (".l0", ".l1", ".pos", ".neg")
        ops = (".start", ".stop", ".reset", ".event")
        evs = (".ev0", ".ev1", ".ev2", ".ev3", ".rcs", ".rfs")
        tr = _bits(word, 121, 120)
        wop = _bits(word, 117, 116)
        wev = _bits(word, 114, 112)
        cnt = _bits(word, 23, 0)
        used |= _mask(121, 120) | _mask(117, 116) | _mask(114, 112) | _mask(23, 0)
        if wev >= 6:
            bad = True
            text = f"watchdog {trs[tr]} {ops[wop]} .ev{wev} 0x{cnt:x}"
        else:
            text = f"watchdog {trs[tr]} {ops[wop]} {evs[wev]} 0x{cnt:x}"

    elif op == 0x10:  # thread
        tid = _bits(word, 3, 0)
        used |= _mask(3, 0)
        text = f"thread {tid}"

    elif op == 0x2E:  # dsp
        blk = _bits(word, 121, 121)
        hi_cmd = _bits(word, 120, 63)
        used |= _mask(121, 0)
        if blk == 0 and hi_cmd == 0:
            text = f"dsp #0x{_bits(word, 62, 0):x}"
        else:
            w3 = _bits(word, 120, 96)
            w2 = _bits(word, 95, 64)
            w1 = _bits(word, 63, 32)
            w0 = _bits(word, 31, 0)
            bflag = " .block" if blk else ""
            text = f"dsp{bflag}, 0x{w3:x}, 0x{w2:x}, 0x{w1:x}, 0x{w0:x}"

    elif op in (0x22, 0x2B):  # rdx4 / irdx4
        mn = "rdx4" if op == 0x22 else "irdx4"
        cmplx = _bits(word, 121, 121)
        wt = _bits(word, 120, 119)
        rnd = _bits(word, 118, 116)
        adptv = _bits(word, 114, 114)
        dn23 = _bits(word, 113, 113)
        qext = _bits(word, 112, 112)
        rpt = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        coef = _bits(word, 63, 48)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        mm = _bits(word, 9, 8)
        shsrc = _bits(word, 7, 7)
        sh = _bits(word, 6, 4)
        ovs = _bits(word, 3, 0)

        used |= _mask(121, 116) | _mask(114, 80) | _mask(63, 32) | _mask(9, 0)
        if not ind:
            used |= _mask(79, 64)
        if mm == 3 or sh >= 6 or ovs >= 10:
            bad = True

        mms = (".immed", ".const", ".caddr", ".mm3")
        head = [
            f"{mn}{'.ind' if ind else ''}",
            ".cmplx" if cmplx else ".real",
            _WIN_TYPE_NAMES[wt],
            mms[mm],
        ]
        if rpt:
            head.append(_FFT_RPT_NAMES[rpt])
        head.append(".qext" if qext else ".noqext")
        head.append(_OVS_NAMES[ovs] if ovs < 10 else ".ovs_bad")
        head.append(f".round{rnd}")
        if shsrc:
            head.append(".shift_wr")
        head.append(_SHFT_NAMES[sh] if sh < 6 else ".sh_bad")
        if adptv:
            head.append(".adptv")
        if dn23:
            head.append(".23down")

        if mm == 0:
            cc_re = _bits(word, 31, 16)
            used |= _mask(31, 16)
            ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di), f"0x{coef:04x}"]
            if cc_re != 0:
                ops_list.append(f"0x{cc_re:04x}")
        else:
            mmod = _bits(word, 31, 28)
            aofst = _bits(word, 27, 25)
            minc = _bits(word, 24, 16)
            awr = _bits(word, 15, 10)
            used |= _mask(31, 10)
            if mmod >= 10:
                bad = True
            if adptv or shsrc or aofst != 0:
                head.append(_ADPTV_OFST_NAMES[aofst])
            ops_list = (
                [str(vec), fa(src)]
                + ([] if ind else [fa(dst)])
                + [str(si), str(di), fa(coef), _MCA_MOD_NAMES[mmod] if mmod < 10 else ".mod_bad", str(minc)]
            )
            if adptv or shsrc or awr != 0:
                ops_list.append(fw(awr))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op in (0x23, 0x2C):  # rdx2 / irdx2
        mn = "rdx2" if op == 0x23 else "irdx2"
        cmplx = _bits(word, 121, 121)
        rnd = _bits(word, 118, 116)
        split = _bits(word, 115, 115)
        adptv = _bits(word, 114, 114)
        dn23 = _bits(word, 113, 113)
        qext = _bits(word, 112, 112)
        rpt = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        coef = _bits(word, 63, 48)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        aofst = _bits(word, 27, 25)
        awr = _bits(word, 15, 10)
        shsrc = _bits(word, 7, 7)
        sh = _bits(word, 6, 4)
        ovs = _bits(word, 3, 0)

        used |= (
            _mask(121, 121) | _mask(118, 80) | _mask(63, 32)
            | _mask(27, 25) | _mask(15, 10) | _mask(7, 0)
        )
        if not ind:
            used |= _mask(79, 64)
        if sh >= 6 or ovs >= 10:
            bad = True

        head = [f"{mn}{'.ind' if ind else ''}", ".cmplx" if cmplx else ".real"]
        if op == 0x23 or split:
            head.append(".opsplit" if split else ".nosplit")
        head.append(".qext" if qext else ".noqext")
        head.append(_OVS_NAMES[ovs] if ovs < 10 else ".ovs_bad")
        head.append(f".round{rnd}")
        if rpt:
            head.append(_FFT_RPT_NAMES[rpt])
        if shsrc:
            head.append(".shift_wr")
        head.append(_SHFT_NAMES[sh] if sh < 6 else ".sh_bad")
        if adptv:
            head.append(".adptv")
        if dn23:
            head.append(".23down")
        if adptv or shsrc or aofst != 0:
            head.append(_ADPTV_OFST_NAMES[aofst])
        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di), fa(coef)]
        if adptv or shsrc or awr != 0:
            ops_list.append(fw(awr))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x21:  # win
        cmplx = _bits(word, 121, 121)
        wt = _bits(word, 120, 119)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        coef = _bits(word, 63, 48)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        mm = _bits(word, 9, 8)
        shsrc = _bits(word, 7, 7)
        sh = _bits(word, 6, 4)

        used |= _mask(121, 119) | _mask(109, 80) | _mask(63, 32) | _mask(9, 4)
        if not ind:
            used |= _mask(79, 64)
        if mm == 3 or sh >= 6:
            bad = True

        mms = (".immed", ".const", ".caddr", ".mm3")
        head = [f"win{'.ind' if ind else ''}", ".cmplx" if cmplx else ".real", _WIN_TYPE_NAMES[wt], mms[mm]]
        if shsrc:
            head.append(".shift_wr")
        head.append(_SHFT_NAMES[sh] if sh < 6 else ".sh_bad")

        if mm == 0:
            cc_re = _bits(word, 31, 16)
            used |= _mask(31, 16)
            ops_list = (
                [str(vec), fa(src)]
                + ([] if ind else [fa(dst)])
                + [str(si), str(di), f"0x{coef:04x}", f"0x{cc_re:04x}"]
            )
        else:
            mmod = _bits(word, 31, 28)
            aofst = _bits(word, 27, 25)
            minc = _bits(word, 24, 16)
            swr = _bits(word, 15, 10)
            used |= _mask(31, 10)
            if mmod >= 10:
                bad = True
            if shsrc or aofst != 0:
                head.append(_ADPTV_OFST_NAMES[aofst])
            ops_list = (
                [str(vec), fa(src)]
                + ([] if ind else [fa(dst)])
                + [str(si), str(di), fa(coef), _MCA_MOD_NAMES[mmod] if mmod < 10 else ".mod_bad", str(minc)]
            )
            if shsrc or swr != 0:
                ops_list.append(fw(swr))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x25:  # copy
        dt2 = _bits(word, 121, 120)
        pre = _bits(word, 119, 118)
        rst_acc = _bits(word, 117, 117)
        ct = _bits(word, 116, 112)
        rst_keep = _bits(word, 111, 111)
        mask_md = _bits(word, 110, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        cp_mask = _bits(word, 31, 0)

        used |= _mask(121, 96)
        if dt2 >= 3 or pre >= 3 or ct >= 22:
            bad = True

        ct_name = _COPY_TYPE_NAMES[ct] if ct < 22 else "bad"
        head = [f"copy.{ct_name}{'.ind' if (ct != 11 and ind) else ''}"]
        if dt2 != 0 and dt2 < 3:
            head.append(_DT2_NAMES[dt2])
        if pre != 0 and pre < 3:
            head.append(_PRE_NAMES[pre])
        if rst_acc:
            head.append(".rst_wr")

        if ct == 11:
            if ind:
                bad = True
            if rst_keep:
                head.append(".reset_values")
            if mask_md:
                head.append(".mask")
            used |= _mask(79, 64) | _mask(39, 32) | _mask(31, 0)
            if src == 0 and si == 0:
                ops_list = [str(vec), fa(dst), str(di), f"0x{cp_mask:x}"]
            elif si == 0:
                used |= _mask(95, 80)
                ops_list = [str(vec), fa(src), fa(dst), str(di), f"0x{cp_mask:x}"]
            else:
                used |= _mask(95, 80) | _mask(47, 40)
                ops_list = [str(vec), fa(src), fa(dst), str(si), str(di), f"0x{cp_mask:x}"]
        else:
            if rst_keep:
                head.append(".reset_values")
            elif 7 <= ct <= 10:
                head.append(".keep_orig")
            if mask_md:
                head.append(".mask")
            used |= _mask(95, 80) | _mask(47, 32)
            if not ind:
                used |= _mask(79, 64)
            ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di)]

            if ct in (3, 13, 14, 15, 16):
                bs = _bits(word, 63, 56)
                bd = _bits(word, 54, 48)
                used |= _mask(63, 56) | _mask(54, 48)
                ops_list.extend([str(bs), str(bd)])
                if mask_md or cp_mask != 0:
                    used |= _mask(31, 0)
                    ops_list.append(f"0x{cp_mask:x}")
            elif ct in (1, 2, 17, 18, 19, 20):
                lo16 = cp_mask & 0xFFFF
                hi16 = (cp_mask >> 16) & 0xFFFF
                used |= _mask(31, 0)
                ops_list.append(fa(lo16))
                if ct >= 18 or hi16 != 0:
                    ops_list.append(f"0x{hi16:x}")
            elif ct == 21:
                tw = _bits(word, 63, 48)
                used |= _mask(63, 48)
                ops_list.append(fa(tw))
                if mask_md or cp_mask != 0:
                    used |= _mask(31, 0)
                    ops_list.append(f"0x{cp_mask:x}")
            elif mask_md or cp_mask != 0:
                used |= _mask(31, 0)
                ops_list.append(f"0x{cp_mask:x}")
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x26:  # vmt
        s1n = (".no_sq2s1", ".abs_sq2s1", ".mag_sq2s1", ".conj_sq2s1")
        s2n = (
            "no_sq2s2", "shift_sq2s2", "wr_off_sq2s2", "imm_off_sq2s2",
            "vec_sq2s2", "vec_shift_sq2s2", "atan2_sq2s2", "vec_sub_sq2s2",
        )
        ipn = (".in_24real", ".in_24im", ".in_48")
        rst = _bits(word, 121, 121)
        cmplx = _bits(word, 120, 120)
        sq1 = _bits(word, 119, 119)
        s1 = _bits(word, 118, 117)
        s2 = _bits(word, 116, 114)
        s3 = _bits(word, 113, 113)
        op_pk = _bits(word, 112, 112)
        ip = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        wra = _bits(word, 63, 48)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        imdt = _bits(word, 31, 16)
        extra = _bits(word, 15, 0)

        used |= _mask(121, 80) | _mask(47, 32)
        if not ind:
            used |= _mask(79, 64)
        if ip >= 3:
            bad = True

        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di)]
        if sq1 and not (rst or s1 or s2 or s3 or wra or imdt or extra):
            head = [
                f"vmt.sq1{'.ind' if ind else ''}",
                ".cmplx" if cmplx else ".real",
                ipn[ip] if ip < 3 else ".in_bad",
                ".op_on" if op_pk else ".op_off",
            ]
        else:
            head = [
                f"vmt.{s2n[s2]}{'.ind' if ind else ''}",
                ".cmplx" if cmplx else ".real",
                ".rst_sum" if rst else ".no_rst",
                ipn[ip] if ip < 3 else ".in_bad",
                ".op_on" if op_pk else ".op_off",
            ]
            if sq1:
                head.append(".sq1")
            head.append(s1n[s1])
            if s2 != 0:
                used |= _mask(15, 0)
                if s2 == 3:
                    used |= _mask(31, 16)
                    head.append(f"#0x{extra:x}")
                    if imdt != 0:
                        head.append(f"#0x{imdt:x}")
                elif s2 == 6:
                    head.append(str(extra))
                else:
                    head.append(fa(extra))
            head.append(".sum_sq2s3" if s3 else ".no_sq2s3")
            if s3 or wra != 0:
                used |= _mask(63, 48)
                ops_list.append(fa(wra))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op in (0x29, 0x2A):  # fir / scp
        is_fir = op == 0x29
        mn = "fir" if is_fir else "scp"
        cmplx = _bits(word, 121, 121)
        cm = _bits(word, 120, 119)
        init = _bits(word, 116, 116)
        taps = _bits(word, 115, 112)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        coef = _bits(word, 63, 48)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        aofst = _bits(word, 27, 25)
        swr = _bits(word, 15, 10)
        shsrc = _bits(word, 7, 7)
        sh = _bits(word, 6, 4)

        used |= (
            _mask(121, 119) | _mask(115, 112) | _mask(109, 80)
            | _mask(63, 32) | _mask(27, 25) | _mask(15, 10) | _mask(7, 4)
        )
        if is_fir:
            used |= _mask(116, 116)
        if not ind:
            used |= _mask(79, 64)
        if sh >= 6:
            bad = True

        cm_tbl = (".coef_cmplx", ".cmplx_win", ".real_win_im_tram", ".real_win_real_tram") if is_fir else (
            ".coef_cmplx", ".cmplx_win", ".coef_im", ".coef_re"
        )
        head = [f"{mn}{'.ind' if ind else ''}", ".cmplx" if cmplx else ".real", cm_tbl[cm]]
        if is_fir and init:
            head.append(".const_init")
        if shsrc:
            head.append(".shift_wr")
        head.append(_SHFT_NAMES[sh] if sh < 6 else ".sh_bad")
        if shsrc or aofst != 0:
            head.append(_ADPTV_OFST_NAMES[aofst])
        taps_disp = 16 if taps == 0 else taps
        head.append(str(taps_disp))
        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di), fa(coef)]
        if shsrc or swr != 0:
            ops_list.append(fw(swr))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x24:  # hist
        hmn = (".read_store", ".read", ".acc", ".store")
        bsn = (".16_24bins", ".32bins", ".64bins")
        pkn = (".no_pack_real", ".no_pack_im", ".pack")
        dt2 = _bits(word, 121, 120)
        pre = _bits(word, 119, 118)
        hm = _bits(word, 117, 116)
        bs = _bits(word, 115, 114)
        pk = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        thr = _bits(word, 15, 10)
        dsz = _bits(word, 0, 0)

        used |= _mask(121, 114) | _mask(111, 80) | _mask(47, 32) | _mask(15, 10) | _mask(0, 0)
        if not ind:
            used |= _mask(79, 64)
        if dt2 >= 3 or pre >= 3 or bs >= 3 or pk >= 3:
            bad = True

        head = [
            f"hist{'.ind' if ind else ''}",
            _DT2_NAMES[dt2] if dt2 < 3 else ".dt_bad",
            _PRE_NAMES[pre] if pre < 3 else ".pre_bad",
            hmn[hm],
            bsn[bs] if bs < 3 else ".bs_bad",
            pkn[pk] if pk < 3 else ".pk_bad",
            ".24bits" if dsz else ".16bits",
        ]
        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di), str(thr)]
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x27:  # maxs
        mmn = ("gm", "lm", "lmth", "th")
        ipn = (".in_24real", ".in_24im", ".in_48packed")
        omn = (".bfld", ".tag", ".idx")
        bfn = (".8bits", ".16bits", ".24bits")
        mxn = ("", ".maxsn_16", ".maxsn_8", ".maxsn_4")
        dt2 = _bits(word, 121, 120)
        pre = _bits(word, 119, 118)
        tag = _bits(word, 116, 116)
        mode = _bits(word, 115, 114)
        cyc = _bits(word, 113, 113)
        ip = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        prld = _bits(word, 23, 23)
        ge = _bits(word, 22, 22)
        om = _bits(word, 21, 20)
        bf = _bits(word, 19, 18)
        mx = _bits(word, 17, 16)
        thr = _bits(word, 15, 0)

        used |= _mask(121, 118) | _mask(116, 113) | _mask(111, 80) | _mask(47, 32) | _mask(23, 0)
        if not ind:
            used |= _mask(79, 64)
        if dt2 >= 3 or pre >= 3 or ip >= 3 or om >= 3 or bf >= 3:
            bad = True

        head = [f"maxs.{mmn[mode]}{'.ind' if ind else ''}"]
        if mx:
            head.append(mxn[mx])
        head.append(_DT2_NAMES[dt2] if dt2 < 3 else ".dt_bad")
        head.append(_PRE_NAMES[pre] if pre < 3 else ".pre_bad")
        if tag:
            head.append(".tag_in")
        if cyc:
            head.append(".cyc_ext")
        head.append(ipn[ip] if ip < 3 else ".ip_bad")
        if prld:
            head.append(".preload")
        if ge:
            head.append(".ge_thld")
        if om != 0 or mode != 0:
            head.append(omn[om] if om < 3 else ".om_bad")
        if bf != 0:
            head.append(bfn[bf] if bf < 3 else ".bf_bad")

        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di)]
        if mode in (2, 3) or prld or thr != 0:
            ops_list.append(fa(thr))
        text = " ".join(head) + ", " + ", ".join(ops_list)

    elif op == 0x28:  # pdma
        ind = _bits(word, 121, 121)
        se = _bits(word, 120, 120)
        pk = _bits(word, 119, 114)
        direction = _bits(word, 113, 113)
        sync = _bits(word, 112, 112)
        vec = _bits(word, 111, 96)
        sys_a = _bits(word, 95, 64)
        orad = _bits(word, 63, 48)
        os = _bits(word, 47, 36)
        oc = _bits(word, 35, 24)
        ss = _bits(word, 23, 12)
        sc = _bits(word, 11, 0)
        used |= _mask(121, 0)
        pkn = _PDMA_PACK_NAMES.get(pk, f".pack{pk}")
        text = (
            f"pdma{'.ind' if ind else ''} {'.signext' if se else '.zeropad'} {pkn} "
            f"{'.opram2sysram' if direction else '.sysram2opram'} {'.sync' if sync else '.async'}, "
            f"{vec}, 0x{sys_a:08x}, {fa(orad)}, {os}, {oc}, {ss}, {sc}"
        )

    elif op == 0x2D:  # sort
        ssn = (".ss4", ".ss8", ".ss16")
        ipn = (".in_24real", ".in_24im", ".in_48packed")
        dt2 = _bits(word, 121, 120)
        pre = _bits(word, 119, 118)
        tidx = _bits(word, 115, 112)
        ip = _bits(word, 111, 110)
        ind = _bits(word, 109, 109)
        vec = _bits(word, 108, 96)
        src = _bits(word, 95, 80)
        dst = _bits(word, 79, 64)
        si = _bits(word, 47, 40)
        di = _bits(word, 39, 32)
        rank = _bits(word, 21, 18)
        ss = _bits(word, 17, 16)

        used |= _mask(121, 118) | _mask(115, 80) | _mask(47, 32) | _mask(21, 16)
        if not ind:
            used |= _mask(79, 64)
        if dt2 >= 3 or pre >= 3 or ip >= 3 or ss >= 3:
            bad = True

        head = [
            f"sort{'.ind' if ind else ''}",
            _DT2_NAMES[dt2] if dt2 < 3 else ".dt_bad",
            _PRE_NAMES[pre] if pre < 3 else ".pre_bad",
            ssn[ss] if ss < 3 else ".ss_bad",
            ipn[ip] if ip < 3 else ".ip_bad",
        ]
        if rank != 0:
            head.append(f".rank{rank}")
        if tidx != 0:
            head.append(str(tidx))
        ops_list = [str(vec), fa(src)] + ([] if ind else [fa(dst)]) + [str(si), str(di)]
        text = " ".join(head) + ", " + ", ".join(ops_list)

    else:
        bad = True
        hi = (word >> 64) & 0xFFFFFFFFFFFFFFFF
        lo = word & 0xFFFFFFFFFFFFFFFF
        text = f".word128 0x{hi:016x}, 0x{lo:016x}"

    has_unk = bad or ((word & ~used) != 0)
    return text, has_unk


def disasm_pspt_insn(
    insn: int | bytes | bytearray | memoryview,
    pc: int = 0,
    *,
    symbolize: bool = True,
    labels: Mapping[int, str] | None = None,
    strict: bool = True,
) -> str:
    """Disassemble a single 128-bit SPT 3.x instruction to `.pspt` syntax."""
    if isinstance(insn, (bytes, bytearray, memoryview)):
        raw = bytes(insn)
        if len(raw) != 16:
            raise ValueError(f"Expected 16 bytes for one SPT instruction, got {len(raw)}")
        word = int.from_bytes(raw, "little")
    else:
        word = int(insn) & ((1 << 128) - 1)

    jlabel = None
    if labels and _bits(word, 127, 122) == 0x0D:
        tgt = (pc + _bits(word, 63, 32)) & 0xFFFFFFFF
        jlabel = labels.get(tgt)

    text, has_unk = _format_insn_raw(word, pc, symbolize=symbolize, jump_label=jlabel)
    if strict and has_unk:
        hi = (word >> 64) & 0xFFFFFFFFFFFFFFFF
        lo = word & 0xFFFFFFFFFFFFFFFF
        return f".word128 0x{hi:016x}, 0x{lo:016x}"
    return text


def disasm_pspt(
    code: bytes | bytearray | memoryview,
    *,
    base_va: int = 0,
    symbolize: bool = True,
    comments: bool = False,
    header: bool = True,
    split_stops: bool = False,
    strict: bool = True,
    label_prefix: str = "L_",
    entry_label: str | None = None,
) -> str:
    """Disassemble a 128-bit SPT 3.x microcode buffer into re-assemblable `.pspt` source."""
    raw = bytes(code)
    if len(raw) % 16 != 0:
        raise ValueError(f"SPT microcode length must be a multiple of 16 bytes, got {len(raw)}")
    n_insns = len(raw) // 16
    end_va = base_va + n_insns * 16

    words = [int.from_bytes(raw[i * 16 : (i + 1) * 16], "little") for i in range(n_insns)]

    # Pass 1: synthesize labels for all in-range 16-byte-aligned JUMP targets
    labels: dict[int, str] = {}
    for idx, word in enumerate(words):
        if _bits(word, 127, 122) == 0x0D:
            va = (base_va + idx * 16) & 0xFFFFFFFF
            tgt = (va + _bits(word, 63, 32)) & 0xFFFFFFFF
            if base_va <= tgt < end_va and ((tgt - base_va) & 15) == 0:
                labels.setdefault(tgt, f"{label_prefix}{tgt:08x}")

    lines: list[str] = []
    if header:
        lines.append('.include "oram.inc"')
        lines.append('.include "tram.inc"')
        lines.append('.include "wr.inc"')
        lines.append("")
    if entry_label:
        lines.append(f"{entry_label}:")

    # Pass 2: emit instructions
    for idx, word in enumerate(words):
        va = (base_va + idx * 16) & 0xFFFFFFFF
        if va in labels:
            lines.append(f"{labels[va]}:")

        jlabel = None
        if _bits(word, 127, 122) == 0x0D:
            tgt = (va + _bits(word, 63, 32)) & 0xFFFFFFFF
            jlabel = labels.get(tgt)

        text, has_unk = _format_insn_raw(word, va, symbolize=symbolize, jump_label=jlabel)
        hi = (word >> 64) & 0xFFFFFFFFFFFFFFFF
        lo = word & 0xFFFFFFFFFFFFFFFF
        if strict and has_unk:
            line = f"    .word128 0x{hi:016x}, 0x{lo:016x}"
            if comments:
                line += f" ; 0x{va:08x}: {text}"
        elif comments:
            line = f"    {text:<68s} ; 0x{va:08x}: {hi:016x} {lo:016x}"
        else:
            line = f"    {text}"
        lines.append(line)

        if split_stops and _bits(word, 127, 122) == 0x04 and idx + 1 < n_insns:
            lines.append("")

    return "\n".join(lines) + ("\n" if lines else "")


def disasm_pspt_file(
    path: Path | str,
    *,
    base_va: int = 0,
    symbolize: bool = True,
    comments: bool = False,
    header: bool = True,
    split_stops: bool = False,
    strict: bool = True,
    label_prefix: str = "L_",
    entry_label: str | None = None,
) -> str:
    """Read a binary SPT 3.x microcode file and return re-assemblable `.pspt` text."""
    return disasm_pspt(
        Path(path).read_bytes(),
        base_va=base_va,
        symbolize=symbolize,
        comments=comments,
        header=header,
        split_stops=split_stops,
        strict=strict,
        label_prefix=label_prefix,
        entry_label=entry_label,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="spt35_disasm",
        description="Lossless NXP SPT 3.x (.pspt) disassembler.",
    )
    ap.add_argument("input", type=Path, help="Raw 128-bit SPT microcode binary (.bin)")
    ap.add_argument("base_va", nargs="?", default="0", help="Base virtual address (default: 0)")
    ap.add_argument("--no-sym", action="store_true", help="Print raw hex instead of OR_/TR_/WR_")
    ap.add_argument("--comments", action="store_true", help="Append `; 0xVA: HI LO` annotations")
    ap.add_argument("--no-header", action="store_true", help="Omit `.include` header lines")
    ap.add_argument("--split-stop", action="store_true", help="Insert blank line after `stop`")
    ap.add_argument("--entry-label", default=None, help="Optional entry label name")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output `.pspt` file path")
    ns = ap.parse_args(argv)

    text = disasm_pspt_file(
        ns.input,
        base_va=int(ns.base_va, 0),
        symbolize=not ns.no_sym,
        comments=ns.comments,
        header=not ns.no_header,
        split_stops=ns.split_stop,
        entry_label=ns.entry_label,
    )
    if ns.output is not None:
        ns.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
