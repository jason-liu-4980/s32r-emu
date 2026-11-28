/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP SPT 3.x 128-bit instruction decoder & human-readable formatter.
 * Bitfield positions follow NXP `spt3.0-GM.adl` (BSD-3-Clause).
 */

#include "spt35_decode.h"

#include <stdio.h>
#include <string.h>

static uint64_t rd_le64(const uint8_t *p) {
    return (uint64_t)p[0]
         | ((uint64_t)p[1] << 8)
         | ((uint64_t)p[2] << 16)
         | ((uint64_t)p[3] << 24)
         | ((uint64_t)p[4] << 32)
         | ((uint64_t)p[5] << 40)
         | ((uint64_t)p[6] << 48)
         | ((uint64_t)p[7] << 56);
}

const char *spt35_opcode_name(uint8_t opcode) {
    switch (opcode) {
    case SPT35_OP_SET:      return "set";
    case SPT35_OP_GET:      return "get";
    case SPT35_OP_ADD:      return "add";
    case SPT35_OP_STOP:     return "stop";
    case SPT35_OP_LOOP:     return "loop";
    case SPT35_OP_NEXT:     return "next";
    case SPT35_OP_SYNC:     return "sync";
    case SPT35_OP_WAIT:     return "wait";
    case SPT35_OP_EVT:      return "evt";
    case SPT35_OP_WATCHDOG: return "watchdog";
    case SPT35_OP_SUB:      return "sub";
    case SPT35_OP_CMP:      return "cmp";
    case SPT35_OP_JUMP:     return "jump";
    case SPT35_OP_SEL:      return "sel";
    case SPT35_OP_REPEAT:   return "repeat";
    case SPT35_OP_THREAD:   return "thread";
    case SPT35_OP_SORT:
    case SPT35_OP_SORT2D:   return "sort";
    case SPT35_OP_WIN:      return "win";
    case SPT35_OP_RDX4:     return "rdx4";
    case SPT35_OP_RDX2:     return "rdx2";
    case SPT35_OP_HIST:     return "hist";
    case SPT35_OP_COPY:     return "copy";
    case SPT35_OP_VMT:      return "vmt";
    case SPT35_OP_MAXS:     return "maxs";
    case SPT35_OP_PDMA:     return "pdma";
    case SPT35_OP_FIR:      return "fir";
    case SPT35_OP_SCP:      return "scp";
    case SPT35_OP_IRDX4:    return "irdx4";
    case SPT35_OP_IRDX2:    return "irdx2";
    case SPT35_OP_DSP:      return "dsp";
    default:                return NULL;
    }
}

int spt35_decode_bytes(const uint8_t bytes[16], spt35_insn *out) {
    if (!bytes || !out)
        return 0;
    out->lo = rd_le64(bytes);
    out->hi = rd_le64(bytes + 8);
    out->opcode = (uint8_t)((out->hi >> 58) & 0x3Fu);
    out->valid = (spt35_opcode_name(out->opcode) != NULL) ? 1u : 0u;
    return out->valid;
}

static const char *copy_type_name(unsigned ct) {
    static const char *const names[22] = {
        "simple", "threshold_ge", "threshold_lt", "transpose",
        "real_pack", "imag_pack", "unpack", "partial_real",
        "partial_imag", "partial_r2i", "partial_i2r", "clear",
        "shift", "trans_fwd_8x8", "trans_bck_8x8", "trans_fwd_8x4",
        "trans_bck_4x8", "threshold_gt", "threshold_ge_step",
        "threshold_gt_step", "threshold_lt_step", "scat_gath"
    };
    return ct < 22u ? names[ct] : "unknown";
}

static const char *pdma_pack_name(unsigned pk) {
    switch (pk) {
    case 0:  return "16cmplx";
    case 1:  return "24cmplx";
    case 2:  return "24real";
    case 3:  return "16real";
    case 4:  return "48bin";
    case 5:  return "16swap";
    case 6:  return "16clubbing";
    case 16: return "CP4D";
    case 17: return "CP4Q";
    case 18: return "CP4Q_FMTA";
    case 19: return "CP4Q_FMTB";
    case 20: return "CP8D_FMTA";
    case 21: return "CP8D_FMTB";
    case 22: return "CP8D_FMTC";
    case 23: return "CP16_FMTA";
    case 24: return "CP16_FMTB";
    case 25: return "CP16_FMTC";
    case 26: return "CP16_FMTD";
    case 27: return "CP32_FMTB";
    default: return "pack_ext";
    }
}

int spt35_format_insn(uint32_t va, const spt35_insn *in, char *buf, size_t len) {
    if (!in || !buf || len == 0)
        return 0;
    const char *mn = spt35_opcode_name(in->opcode);
    if (!mn) {
        return snprintf(buf, len, ".word128 0x%016llx%016llx",
                        (unsigned long long)in->hi, (unsigned long long)in->lo);
    }

    switch (in->opcode) {
    case SPT35_OP_STOP:
    case SPT35_OP_NEXT:
        return snprintf(buf, len, "%s", mn);

    case SPT35_OP_SET: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned ima  = (unsigned)spt35_bits(in, 109, 109);
        unsigned src  = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst  = (unsigned)spt35_bits(in, 79, 64);
        uint64_t imm  = spt35_bits(in, 47, 0);
        if (mode == 0)
            return snprintf(buf, len, "set #0x%llx, 0x%04x", (unsigned long long)imm, dst);
        if (ima)
            return snprintf(buf, len, "set.ind WR_%u", src & 0x3Fu);
        return snprintf(buf, len, "set 0x%04x, 0x%04x", src, dst);
    }

    case SPT35_OP_GET: {
        unsigned ima = (unsigned)spt35_bits(in, 109, 109);
        unsigned src = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst = (unsigned)spt35_bits(in, 79, 64);
        if (ima)
            return snprintf(buf, len, "get.ind WR_%u", src & 0x3Fu);
        return snprintf(buf, len, "get 0x%04x, 0x%04x", src, dst);
    }

    case SPT35_OP_ADD:
    case SPT35_OP_SUB: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned sh   = (unsigned)spt35_bits(in, 120, 120);
        unsigned mod  = (unsigned)spt35_bits(in, 100, 96);
        unsigned src  = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst  = (unsigned)spt35_bits(in, 79, 64);
        unsigned src2 = (unsigned)spt35_bits(in, 63, 48);
        uint64_t imm  = spt35_bits(in, 47, 0);
        if (mode == 0)
            return snprintf(buf, len, "%s %s .mod%u 0x%04x, #0x%llx, 0x%04x",
                            mn, sh ? ".shift" : ".noshift", mod,
                            src, (unsigned long long)imm, dst);
        return snprintf(buf, len, "%s %s .mod%u 0x%04x, 0x%04x, 0x%04x",
                        mn, sh ? ".shift" : ".noshift", mod, src, src2, dst);
    }

    case SPT35_OP_CMP: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned src  = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst  = (unsigned)spt35_bits(in, 79, 64);
        unsigned src2 = (unsigned)spt35_bits(in, 63, 48);
        uint64_t imm  = spt35_bits(in, 47, 0);
        if (mode == 0)
            return snprintf(buf, len, "cmp 0x%04x, #0x%llx, 0x%04x",
                            src, (unsigned long long)imm, dst);
        return snprintf(buf, len, "cmp 0x%04x, 0x%04x, 0x%04x", src, src2, dst);
    }

    case SPT35_OP_JUMP: {
        unsigned cond = (unsigned)spt35_bits(in, 121, 121);
        unsigned sel  = (unsigned)spt35_bits(in, 120, 117);
        unsigned wr   = (unsigned)spt35_bits(in, 85, 80);
        int32_t  rel  = (int32_t)spt35_bits(in, 63, 32);
        uint32_t tgt  = va + (uint32_t)rel;
        if (cond)
            return snprintf(buf, len, "jump .bit%u, WR_%u, 0x%08x", sel, wr, tgt);
        return snprintf(buf, len, "jump 0x%08x", tgt);
    }

    case SPT35_OP_LOOP: {
        unsigned mode = (unsigned)spt35_bits(in, 121, 121);
        unsigned cnt  = (unsigned)spt35_bits(in, 111, 96);
        unsigned wr   = (unsigned)spt35_bits(in, 85, 80);
        if (mode)
            return snprintf(buf, len, "loop WR_%u", wr);
        return snprintf(buf, len, "loop #%u", cnt);
    }

    case SPT35_OP_REPEAT: {
        unsigned cnt = (unsigned)spt35_bits(in, 108, 96);
        unsigned i0  = (unsigned)spt35_bits(in, 63, 48);
        unsigned i1  = (unsigned)spt35_bits(in, 47, 32);
        unsigned i2  = (unsigned)spt35_bits(in, 31, 16);
        unsigned i3  = (unsigned)spt35_bits(in, 15, 0);
        return snprintf(buf, len, "repeat %u, %u, %u, %u, %u", cnt, i0, i1, i2, i3);
    }

    case SPT35_OP_EVT: {
        static const char *const evts[4] = { ".cs", ".cpu", ".ext", ".int" };
        unsigned lvl = (unsigned)spt35_bits(in, 121, 121);
        unsigned tp  = (unsigned)spt35_bits(in, 120, 119);
        unsigned ev  = (unsigned)spt35_bits(in, 114, 112);
        unsigned ev_lo = (unsigned)spt35_bits(in, 98, 96);
        return snprintf(buf, len, "evt%s %s %u", evts[tp], lvl ? ".high" : ".low", ev ? ev : ev_lo);
    }

    case SPT35_OP_WAIT: {
        static const char *const evts[4] = { ".cs", ".cpu", ".ext", ".int" };
        unsigned tp = (unsigned)spt35_bits(in, 120, 119);
        unsigned ev = (unsigned)spt35_bits(in, 102, 96);
        return snprintf(buf, len, "wait%s 0x%x", evts[tp], ev);
    }

    case SPT35_OP_SYNC: {
        static const char *const st[4] = { "", ".pdma", ".thread", ".dsp" };
        unsigned tp = (unsigned)spt35_bits(in, 121, 120);
        unsigned id = (unsigned)spt35_bits(in, 4, 0);
        return snprintf(buf, len, "sync%s %u", st[tp], id);
    }

    case SPT35_OP_DSP:
        return snprintf(buf, len, "dsp #0x%llx", (unsigned long long)spt35_bits(in, 62, 0));

    case SPT35_OP_THREAD:
        return snprintf(buf, len, "thread %u", (unsigned)spt35_bits(in, 3, 0));

    case SPT35_OP_SEL:
        return snprintf(buf, len, "sel WR_%u, 0x%04x, 0x%04x, 0x%04x, 0x%04x",
                        (unsigned)spt35_bits(in, 85, 80),
                        (unsigned)spt35_bits(in, 95, 80),
                        (unsigned)spt35_bits(in, 31, 16),
                        (unsigned)spt35_bits(in, 47, 32),
                        (unsigned)spt35_bits(in, 79, 64));

    case SPT35_OP_RDX4:
    case SPT35_OP_IRDX4: {
        unsigned cmplx = (unsigned)spt35_bits(in, 121, 121);
        unsigned wt    = (unsigned)spt35_bits(in, 120, 119);
        unsigned rnd   = (unsigned)spt35_bits(in, 118, 116);
        unsigned adptv = (unsigned)spt35_bits(in, 114, 114);
        unsigned qext  = (unsigned)spt35_bits(in, 112, 112);
        unsigned vec   = (unsigned)spt35_bits(in, 108, 96);
        unsigned src   = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst   = (unsigned)spt35_bits(in, 79, 64);
        unsigned coef  = (unsigned)spt35_bits(in, 63, 48);
        unsigned sh    = (unsigned)spt35_bits(in, 6, 4);
        return snprintf(buf, len, "%s %s .win%u .round%u %s %s .sh%u, %u, 0x%04x, 0x%04x, 0x%04x",
                        mn, cmplx ? ".cmplx" : ".real", wt, rnd,
                        qext ? ".qext" : ".noqext", adptv ? ".adptv" : ".noadptv",
                        sh, vec, src, dst, coef);
    }

    case SPT35_OP_RDX2:
    case SPT35_OP_IRDX2: {
        unsigned cmplx = (unsigned)spt35_bits(in, 121, 121);
        unsigned rnd   = (unsigned)spt35_bits(in, 118, 116);
        unsigned split = (unsigned)spt35_bits(in, 115, 115);
        unsigned adptv = (unsigned)spt35_bits(in, 114, 114);
        unsigned qext  = (unsigned)spt35_bits(in, 112, 112);
        unsigned vec   = (unsigned)spt35_bits(in, 108, 96);
        unsigned src   = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst   = (unsigned)spt35_bits(in, 79, 64);
        unsigned coef  = (unsigned)spt35_bits(in, 63, 48);
        return snprintf(buf, len, "%s %s .round%u %s %s %s, %u, 0x%04x, 0x%04x, 0x%04x",
                        mn, cmplx ? ".cmplx" : ".real", rnd,
                        split ? ".opsplit" : ".nosplit",
                        qext ? ".qext" : ".noqext", adptv ? ".adptv" : ".noadptv",
                        vec, src, dst, coef);
    }

    case SPT35_OP_WIN:
        return snprintf(buf, len, "win %s .wt%u .mm%u .sh%u, %u, 0x%04x, 0x%04x, 0x%04x",
                        spt35_bits(in, 121, 121) ? ".cmplx" : ".real",
                        (unsigned)spt35_bits(in, 120, 119),
                        (unsigned)spt35_bits(in, 9, 8),
                        (unsigned)spt35_bits(in, 6, 4),
                        (unsigned)spt35_bits(in, 108, 96),
                        (unsigned)spt35_bits(in, 95, 80),
                        (unsigned)spt35_bits(in, 79, 64),
                        (unsigned)spt35_bits(in, 63, 48));

    case SPT35_OP_COPY: {
        unsigned ct  = (unsigned)spt35_bits(in, 116, 112);
        unsigned vec = (unsigned)spt35_bits(in, 108, 96);
        unsigned src = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst = (unsigned)spt35_bits(in, 79, 64);
        unsigned si  = (unsigned)spt35_bits(in, 47, 40);
        unsigned di  = (unsigned)spt35_bits(in, 39, 32);
        return snprintf(buf, len, "copy.%s %u, 0x%04x, 0x%04x, %u, %u",
                        copy_type_name(ct), vec, src, dst, si, di);
    }

    case SPT35_OP_VMT: {
        static const char *const s1n[4] = { "no_sq2s1", "abs", "mag", "conj" };
        static const char *const s2n[8] = { "no_sq2s2", "shift", "wr_off", "imm_off", "vec", "vec_shift", "atan2", "vec_sub" };
        unsigned sq1 = (unsigned)spt35_bits(in, 119, 119);
        unsigned s1  = (unsigned)spt35_bits(in, 118, 117);
        unsigned s2  = (unsigned)spt35_bits(in, 116, 114);
        unsigned s3  = (unsigned)spt35_bits(in, 113, 113);
        unsigned vec = (unsigned)spt35_bits(in, 108, 96);
        unsigned src = (unsigned)spt35_bits(in, 95, 80);
        unsigned dst = (unsigned)spt35_bits(in, 79, 64);
        if (sq1)
            return snprintf(buf, len, "vmt.sq1 %s %s, %u, 0x%04x, 0x%04x",
                            spt35_bits(in, 120, 120) ? ".cmplx" : ".real",
                            spt35_bits(in, 112, 112) ? ".op_on" : ".op_off",
                            vec, src, dst);
        return snprintf(buf, len, "vmt %s .%s .%s %s, %u, 0x%04x, 0x%04x",
                        spt35_bits(in, 120, 120) ? ".cmplx" : ".real",
                        s1n[s1], s2n[s2], s3 ? ".sum" : ".no_sum",
                        vec, src, dst);
    }

    case SPT35_OP_SCP:
    case SPT35_OP_FIR: {
        unsigned taps = (unsigned)spt35_bits(in, 115, 112);
        if (taps == 0u) taps = 16u;
        return snprintf(buf, len, "%s %s .taps%u, %u, 0x%04x, 0x%04x, 0x%04x",
                        mn, spt35_bits(in, 121, 121) ? ".cmplx" : ".real",
                        taps,
                        (unsigned)spt35_bits(in, 108, 96),
                        (unsigned)spt35_bits(in, 95, 80),
                        (unsigned)spt35_bits(in, 79, 64),
                        (unsigned)spt35_bits(in, 63, 48));
    }

    case SPT35_OP_HIST: {
        static const char *const hm[4] = { ".read_store", ".read", ".acc", ".store" };
        static const char *const bs[4] = { ".16_24bins", ".32bins", ".64bins", ".rsv" };
        return snprintf(buf, len, "hist %s %s, %u, 0x%04x, 0x%04x",
                        hm[spt35_bits(in, 117, 116)], bs[spt35_bits(in, 115, 114)],
                        (unsigned)spt35_bits(in, 108, 96),
                        (unsigned)spt35_bits(in, 95, 80),
                        (unsigned)spt35_bits(in, 79, 64));
    }

    case SPT35_OP_MAXS: {
        static const char *const mm[4] = { "gm", "lm", "lmth", "th" };
        return snprintf(buf, len, "maxs.%s %s %s, %u, 0x%04x, 0x%04x, thr=0x%04x",
                        mm[spt35_bits(in, 115, 114)],
                        spt35_bits(in, 116, 116) ? ".tag_in" : ".no_tag_in",
                        spt35_bits(in, 21, 20) == 1 ? ".tag" : (spt35_bits(in, 21, 20) == 2 ? ".idx" : ".bfld"),
                        (unsigned)spt35_bits(in, 108, 96),
                        (unsigned)spt35_bits(in, 95, 80),
                        (unsigned)spt35_bits(in, 79, 64),
                        (unsigned)spt35_bits(in, 15, 0));
    }

    case SPT35_OP_PDMA: {
        unsigned ind  = (unsigned)spt35_bits(in, 121, 121);
        unsigned pk   = (unsigned)spt35_bits(in, 119, 114);
        unsigned dir  = (unsigned)spt35_bits(in, 113, 113);
        unsigned vec  = (unsigned)spt35_bits(in, 111, 96);
        uint32_t sys  = (uint32_t)spt35_bits(in, 95, 64);
        unsigned orad = (unsigned)spt35_bits(in, 63, 48);
        return snprintf(buf, len, "pdma%s .%s %s, %u, 0x%08x, 0x%04x",
                        ind ? ".ind" : "", pdma_pack_name(pk),
                        dir ? ".opram2sysram" : ".sysram2opram",
                        vec, sys, orad);
    }

    default:
        return snprintf(buf, len, "%s 0x%016llx%016llx", mn,
                        (unsigned long long)in->hi, (unsigned long long)in->lo);
    }
}
