/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Lossless, re-assemblable NXP SPT 3.x (`.pspt`) instruction formatter.
 * Bitfields follow NXP `spt3.0-GM.adl` plus S32R41 SPT 3.5 extensions.
 * Every formatted bit is tracked via a conservation mask so any unknown opcode
 * or non-zero reserved bit is reported via `*has_unknown_bits`.
 */

#include "spt35_decode.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    char  *dst;
    size_t cap;
    size_t pos;
} pspt_buf;

static void bfmt(pspt_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *out = (b->pos < b->cap) ? (b->dst + b->pos) : NULL;
    size_t rem = (b->pos < b->cap) ? (b->cap - b->pos) : 0u;
    int n = vsnprintf(out, rem, fmt, ap);
    va_end(ap);
    if (n > 0)
        b->pos += (size_t)n;
}

static inline void mark_bits(uint64_t *mhi, uint64_t *mlo,
                             unsigned hi_bit, unsigned lo_bit) {
    unsigned width = hi_bit - lo_bit + 1u;
    uint64_t mask = (width == 64u) ? ~0ULL : ((1ULL << width) - 1ULL);
    if (lo_bit >= 64u) {
        *mhi |= mask << (lo_bit - 64u);
    } else if (hi_bit < 64u) {
        *mlo |= mask << lo_bit;
    } else {
        *mlo |= (~0ULL << lo_bit);
        unsigned hi_w = hi_bit - 63u;
        uint64_t hmask = (hi_w == 64u) ? ~0ULL : ((1ULL << hi_w) - 1ULL);
        *mhi |= hmask;
    }
}

int spt35_format_addr(uint16_t addr, int symbolize, char *buf, size_t len) {
    if (!buf || len == 0u)
        return 0;
    if (symbolize) {
        if (addr <= 47u)
            return snprintf(buf, len, "WR_%u", (unsigned)addr);
        if (addr >= 0x4000u && addr <= 0x5FFFu) {
            unsigned off = (unsigned)(addr - 0x4000u);
            return snprintf(buf, len, "TR_%u_%u_%u",
                            off >> 12, (off >> 3) & 0x1FFu, off & 7u);
        }
        if (addr >= 0x8000u) {
            unsigned off = (unsigned)(addr - 0x8000u);
            return snprintf(buf, len, "OR_%u_%u_%u",
                            off >> 12, (off >> 3) & 0x1FFu, off & 7u);
        }
    }
    return snprintf(buf, len, "0x%04x", (unsigned)addr);
}

static void fmt_wr6(unsigned wr, int sym, char *buf, size_t len) {
    if (sym && wr <= 47u)
        snprintf(buf, len, "WR_%u", wr);
    else
        snprintf(buf, len, "0x%x", wr);
}

static const char *const SHFT_NAMES[6] = {
    ".nosft", ".shift1", ".shift2", ".shift3", ".shift4", ".shift8"
};

static const char *const WIN_TYPE_NAMES[4] = {
    ".no_win", ".cmplx_win", ".real_win_im_tram", ".real_win_real_tram"
};

static const char *const OVS_NAMES[10] = {
    ".noovs", ".ovs2", ".ovs4", ".ovs8", ".ovs16",
    ".ovs32", ".ovs64", ".ovs128", ".ovs256", ".ovs512"
};

static const char *const MCA_MOD_NAMES[10] = {
    ".mod0", ".mod2", ".mod4", ".mod8", ".mod16",
    ".mod32", ".mod64", ".mod128", ".mod256", ".mod512"
};

static const char *const ADPTV_OFST_NAMES[8] = {
    ".bits_0_5", ".bits_6_11", ".bits_12_17", ".bits_18_23",
    ".bits_24_29", ".bits_30_35", ".bits_36_41", ".bits_42_47"
};

static const char *const FFT_RPT_NAMES[4] = {
    "", ".fft8", ".fft16", ".fft32"
};

static const char *const DT2_NAMES[3] = {
    ".real", ".cmplx", ".log2"
};

static const char *const PRE_NAMES[3] = {
    ".no_preproc", ".abs_abs_proc", ".abs_mag_proc"
};

static const char *const COPY_TYPE_NAMES[22] = {
    "simple", "threshold_ge", "threshold_lt", "trans",
    "real_pack", "imag_pack", "unpack", "partial_real",
    "partial_imag", "partial_r2i", "partial_i2r", "clear",
    "shift", "trans_fwd_8x8", "trans_bck_8x8", "trans_fwd_8x4",
    "trans_bck_4x8", "threshold_gt", "threshold_ge_step",
    "threshold_gt_step", "threshold_lt_step", "scat_gath"
};

static const char *pdma_pack_pspt(unsigned pk) {
    switch (pk) {
    case 0:  return ".16cmplx";
    case 1:  return ".24cmplx";
    case 2:  return ".24real";
    case 3:  return ".16real";
    case 4:  return ".48bin";
    case 5:  return ".16swap";
    case 6:  return ".16clubbing";
    case 16: return ".CP4D";
    case 17: return ".CP4Q";
    case 18: return ".CP4Q_FMTA";
    case 19: return ".CP4Q_FMTB";
    case 20: return ".CP8D_FMTA";
    case 21: return ".CP8D_FMTB";
    case 22: return ".CP8D_FMTC";
    case 23: return ".CP16_FMTA";
    case 24: return ".CP16_FMTB";
    case 25: return ".CP16_FMTC";
    case 26: return ".CP16_FMTD";
    case 27: return ".CP32_FMTB";
    case 34: return ".abs_8_untagged";
    case 35: return ".idx_8_untagged";
    case 36: return ".idx_sum8_untagged";
    case 37: return ".abs_8_tagged";
    case 38: return ".idx_8_tagged";
    case 39: return ".idx_sum8_tagged";
    case 40: return ".abs_16_untagged";
    case 41: return ".idx_16_untagged";
    case 42: return ".idx_sum16_untagged";
    case 43: return ".abs_16_tagged";
    case 44: return ".idx_16_tagged";
    case 45: return ".idx_sum16_tagged";
    case 46: return ".abs_24_untagged";
    case 47: return ".idx_24_untagged";
    case 48: return ".idx_sum24_untagged";
    case 49: return ".abs_24_tagged";
    case 50: return ".idx_24_tagged";
    case 51: return ".idx_sum24_tagged";
    case 52: return ".abs_32_untagged";
    case 53: return ".idx_32_untagged";
    case 54: return ".idx_sum32_untagged";
    default: return NULL;
    }
}

int spt35_format_pspt(uint32_t va, const spt35_insn *in,
                      const spt35_pspt_opts *opts,
                      char *buf, size_t len,
                      int *has_unknown_bits) {
    if (!in || !buf || len == 0u)
        return 0;

    int sym = opts ? opts->symbolize_addrs : 1;
    const char *jlabel = opts ? opts->jump_label : NULL;

    pspt_buf b = { buf, len, 0u };
    buf[0] = '\0';

    uint64_t mhi = 0ULL, mlo = 0ULL;
    int bad = 0;
    char a0[32], a1[32], a2[32], a3[32], a4[32];

    mark_bits(&mhi, &mlo, 127u, 122u);

    switch (in->opcode) {
    case SPT35_OP_STOP:
        bfmt(&b, "stop");
        break;

    case SPT35_OP_NEXT:
        bfmt(&b, "next");
        break;

    case SPT35_OP_SET: {
        unsigned mode = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned ima  = (unsigned)spt35_bits(in, 109u, 109u);
        uint16_t src  = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        uint64_t imm  = spt35_bits(in, 47u, 0u);
        mark_bits(&mhi, &mlo, 121u, 121u);
        if (mode == 0u) {
            mark_bits(&mhi, &mlo, 79u, 64u);
            mark_bits(&mhi, &mlo, 47u, 0u);
            spt35_format_addr(dst, sym, a0, sizeof(a0));
            bfmt(&b, "set #0x%llx, %s", (unsigned long long)imm, a0);
        } else if (ima) {
            mark_bits(&mhi, &mlo, 109u, 109u);
            mark_bits(&mhi, &mlo, 95u, 80u);
            spt35_format_addr(src, sym, a0, sizeof(a0));
            bfmt(&b, "set.ind %s", a0);
        } else {
            mark_bits(&mhi, &mlo, 95u, 64u);
            spt35_format_addr(src, sym, a0, sizeof(a0));
            spt35_format_addr(dst, sym, a1, sizeof(a1));
            bfmt(&b, "set %s, %s", a0, a1);
        }
        break;
    }

    case SPT35_OP_GET: {
        unsigned ima = (unsigned)spt35_bits(in, 109u, 109u);
        uint16_t src = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst = (uint16_t)spt35_bits(in, 79u, 64u);
        mark_bits(&mhi, &mlo, 109u, 109u);
        mark_bits(&mhi, &mlo, 95u, 80u);
        spt35_format_addr(src, sym, a0, sizeof(a0));
        if (ima) {
            bfmt(&b, "get.ind %s", a0);
        } else {
            mark_bits(&mhi, &mlo, 79u, 64u);
            spt35_format_addr(dst, sym, a1, sizeof(a1));
            bfmt(&b, "get %s, %s", a0, a1);
        }
        break;
    }

    case SPT35_OP_ADD:
    case SPT35_OP_SUB: {
        const char *mn = (in->opcode == SPT35_OP_ADD) ? "add" : "sub";
        unsigned mode = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned sh   = (unsigned)spt35_bits(in, 120u, 120u);
        unsigned mod  = (unsigned)spt35_bits(in, 100u, 96u);
        uint16_t src  = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t src2 = (uint16_t)spt35_bits(in, 63u, 48u);
        uint64_t imm  = spt35_bits(in, 47u, 0u);
        mark_bits(&mhi, &mlo, 121u, 120u);
        mark_bits(&mhi, &mlo, 100u, 64u);
        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));
        if (mode == 0u) {
            mark_bits(&mhi, &mlo, 47u, 0u);
            bfmt(&b, "%s %s .mod%u %s, #0x%llx, %s",
                 mn, sh ? ".shift" : ".noshift", mod,
                 a0, (unsigned long long)imm, a1);
        } else {
            mark_bits(&mhi, &mlo, 63u, 48u);
            spt35_format_addr(src2, sym, a2, sizeof(a2));
            bfmt(&b, "%s %s .mod%u %s, %s, %s",
                 mn, sh ? ".shift" : ".noshift", mod, a0, a2, a1);
        }
        break;
    }

    case SPT35_OP_CMP: {
        unsigned mode = (unsigned)spt35_bits(in, 121u, 121u);
        uint16_t src  = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t src2 = (uint16_t)spt35_bits(in, 63u, 48u);
        uint64_t imm  = spt35_bits(in, 47u, 0u);
        mark_bits(&mhi, &mlo, 121u, 121u);
        mark_bits(&mhi, &mlo, 95u, 64u);
        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));
        if (mode == 0u) {
            mark_bits(&mhi, &mlo, 47u, 0u);
            bfmt(&b, "cmp %s, #0x%llx, %s", a0, (unsigned long long)imm, a1);
        } else {
            mark_bits(&mhi, &mlo, 63u, 48u);
            spt35_format_addr(src2, sym, a2, sizeof(a2));
            bfmt(&b, "cmp %s, %s, %s", a0, a2, a1);
        }
        break;
    }

    case SPT35_OP_SEL: {
        unsigned mode = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned wr   = (unsigned)spt35_bits(in, 85u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t s2   = (uint16_t)spt35_bits(in, 63u, 48u);
        uint16_t s3   = (uint16_t)spt35_bits(in, 47u, 32u);
        uint16_t s1   = (uint16_t)spt35_bits(in, 31u, 16u);
        mark_bits(&mhi, &mlo, 121u, 121u);
        mark_bits(&mhi, &mlo, 85u, 80u);
        mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 47u, 16u);
        fmt_wr6(wr, sym, a0, sizeof(a0));
        spt35_format_addr(s1,  sym, a1, sizeof(a1));
        spt35_format_addr(s2,  sym, a2, sizeof(a2));
        spt35_format_addr(s3,  sym, a3, sizeof(a3));
        spt35_format_addr(dst, sym, a4, sizeof(a4));
        if (mode) {
            unsigned im = (unsigned)spt35_bits(in, 120u, 120u);
            mark_bits(&mhi, &mlo, 120u, 120u);
            mark_bits(&mhi, &mlo, 63u, 48u);
            bfmt(&b, "sel %s %s, %s, %s, %s, %s",
                 im ? ".im" : ".re", a0, a1, a2, a3, a4);
        } else {
            unsigned bit = (unsigned)spt35_bits(in, 120u, 117u);
            mark_bits(&mhi, &mlo, 120u, 117u);
            if (s2 != 0u) {
                mark_bits(&mhi, &mlo, 63u, 48u);
                bfmt(&b, "sel .bit%u %s, %s, %s, %s, %s", bit, a0, a1, a2, a3, a4);
            } else {
                bfmt(&b, "sel .bit%u %s, %s, %s, %s", bit, a0, a1, a3, a4);
            }
        }
        break;
    }

    case SPT35_OP_JUMP: {
        unsigned cond = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned sel  = (unsigned)spt35_bits(in, 120u, 117u);
        unsigned wr   = (unsigned)spt35_bits(in, 85u, 80u);
        uint32_t rel  = (uint32_t)spt35_bits(in, 63u, 32u);
        uint32_t tgt  = va + rel;
        mark_bits(&mhi, &mlo, 121u, 121u);
        mark_bits(&mhi, &mlo, 63u, 32u);
        if (jlabel)
            snprintf(a1, sizeof(a1), "%s", jlabel);
        else
            snprintf(a1, sizeof(a1), "0x%08x", tgt);
        if (cond) {
            mark_bits(&mhi, &mlo, 120u, 117u);
            mark_bits(&mhi, &mlo, 85u, 80u);
            fmt_wr6(wr, sym, a0, sizeof(a0));
            bfmt(&b, "jump .bit%u, %s, %s", sel, a0, a1);
        } else {
            bfmt(&b, "jump %s", a1);
        }
        break;
    }

    case SPT35_OP_LOOP: {
        unsigned mode = (unsigned)spt35_bits(in, 121u, 121u);
        mark_bits(&mhi, &mlo, 121u, 121u);
        if (mode) {
            unsigned wr = (unsigned)spt35_bits(in, 85u, 80u);
            mark_bits(&mhi, &mlo, 85u, 80u);
            fmt_wr6(wr, sym, a0, sizeof(a0));
            bfmt(&b, "loop.reg %s", a0);
        } else {
            unsigned cnt = (unsigned)spt35_bits(in, 111u, 96u);
            mark_bits(&mhi, &mlo, 111u, 96u);
            bfmt(&b, "loop #%u", cnt);
        }
        break;
    }

    case SPT35_OP_REPEAT: {
        unsigned cnt = (unsigned)spt35_bits(in, 108u, 96u);
        unsigned i0  = (unsigned)spt35_bits(in, 63u, 48u);
        unsigned i1  = (unsigned)spt35_bits(in, 47u, 32u);
        unsigned i2  = (unsigned)spt35_bits(in, 31u, 16u);
        unsigned i3  = (unsigned)spt35_bits(in, 15u, 0u);
        mark_bits(&mhi, &mlo, 108u, 96u);
        mark_bits(&mhi, &mlo, 63u, 0u);
        bfmt(&b, "repeat %u, %u, %u, %u, %u", cnt, i0, i1, i2, i3);
        break;
    }

    case SPT35_OP_EVT: {
        static const char *const evts[4] = { ".cs", ".cpu", ".ext", ".int" };
        unsigned lvl = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned tp  = (unsigned)spt35_bits(in, 120u, 119u);
        unsigned ev  = (unsigned)spt35_bits(in, 98u, 96u);
        mark_bits(&mhi, &mlo, 121u, 119u);
        mark_bits(&mhi, &mlo, 98u, 96u);
        bfmt(&b, "evt%s %s %u", evts[tp], lvl ? ".high" : ".low", ev);
        break;
    }

    case SPT35_OP_WAIT: {
        static const char *const evts[4] = { ".cs", ".cpu", ".ext", ".int" };
        unsigned tp = (unsigned)spt35_bits(in, 120u, 119u);
        unsigned ev = (unsigned)spt35_bits(in, 102u, 96u);
        mark_bits(&mhi, &mlo, 120u, 119u);
        mark_bits(&mhi, &mlo, 102u, 96u);
        bfmt(&b, "wait%s %u", evts[tp], ev);
        break;
    }

    case SPT35_OP_SYNC: {
        static const char *const st[4] = { "", ".pdma", ".thread", ".dsp" };
        unsigned tp = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned id = (unsigned)spt35_bits(in, 4u, 0u);
        mark_bits(&mhi, &mlo, 121u, 120u);
        mark_bits(&mhi, &mlo, 4u, 0u);
        if (tp == 0u && id == 0u)
            bfmt(&b, "sync");
        else if (tp == 3u && id == 0u)
            bfmt(&b, "sync.dsp");
        else
            bfmt(&b, "sync%s %u", st[tp], id);
        break;
    }

    case SPT35_OP_WATCHDOG: {
        static const char *const trs[4] = { ".l0", ".l1", ".pos", ".neg" };
        static const char *const ops[4] = { ".start", ".stop", ".reset", ".event" };
        static const char *const evs[6] = { ".ev0", ".ev1", ".ev2", ".ev3", ".rcs", ".rfs" };
        unsigned tr  = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned op  = (unsigned)spt35_bits(in, 117u, 116u);
        unsigned ev  = (unsigned)spt35_bits(in, 114u, 112u);
        uint32_t cnt = (uint32_t)spt35_bits(in, 23u, 0u);
        mark_bits(&mhi, &mlo, 121u, 120u);
        mark_bits(&mhi, &mlo, 117u, 116u);
        mark_bits(&mhi, &mlo, 114u, 112u);
        mark_bits(&mhi, &mlo, 23u, 0u);
        if (ev >= 6u) {
            bad = 1;
            bfmt(&b, "watchdog %s %s .ev%u 0x%x", trs[tr], ops[op], ev, cnt);
        } else {
            bfmt(&b, "watchdog %s %s %s 0x%x", trs[tr], ops[op], evs[ev], cnt);
        }
        break;
    }

    case SPT35_OP_THREAD: {
        unsigned id = (unsigned)spt35_bits(in, 3u, 0u);
        mark_bits(&mhi, &mlo, 3u, 0u);
        bfmt(&b, "thread %u", id);
        break;
    }

    case SPT35_OP_DSP: {
        unsigned blk = (unsigned)spt35_bits(in, 121u, 121u);
        uint64_t hi_cmd = spt35_bits(in, 120u, 63u);
        mark_bits(&mhi, &mlo, 121u, 0u);
        if (blk == 0u && hi_cmd == 0ULL) {
            uint64_t cmd63 = spt35_bits(in, 62u, 0u);
            bfmt(&b, "dsp #0x%llx", (unsigned long long)cmd63);
        } else {
            uint32_t w3 = (uint32_t)spt35_bits(in, 120u, 96u);
            uint32_t w2 = (uint32_t)spt35_bits(in, 95u, 64u);
            uint32_t w1 = (uint32_t)spt35_bits(in, 63u, 32u);
            uint32_t w0 = (uint32_t)spt35_bits(in, 31u, 0u);
            bfmt(&b, "dsp%s, 0x%x, 0x%x, 0x%x, 0x%x",
                 blk ? " .block" : "", w3, w2, w1, w0);
        }
        break;
    }

    case SPT35_OP_RDX4:
    case SPT35_OP_IRDX4: {
        const char *mn = (in->opcode == SPT35_OP_RDX4) ? "rdx4" : "irdx4";
        unsigned cmplx = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned wt    = (unsigned)spt35_bits(in, 120u, 119u);
        unsigned rnd   = (unsigned)spt35_bits(in, 118u, 116u);
        unsigned adptv = (unsigned)spt35_bits(in, 114u, 114u);
        unsigned dn23  = (unsigned)spt35_bits(in, 113u, 113u);
        unsigned qext  = (unsigned)spt35_bits(in, 112u, 112u);
        unsigned rpt   = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t coef  = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned mm    = (unsigned)spt35_bits(in, 9u, 8u);
        unsigned shsrc = (unsigned)spt35_bits(in, 7u, 7u);
        unsigned sh    = (unsigned)spt35_bits(in, 6u, 4u);
        unsigned ovs   = (unsigned)spt35_bits(in, 3u, 0u);

        mark_bits(&mhi, &mlo, 121u, 116u);
        mark_bits(&mhi, &mlo, 114u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 63u, 32u);
        mark_bits(&mhi, &mlo, 9u, 0u);
        if (mm == 3u || sh >= 6u || ovs >= 10u) bad = 1;

        static const char *const mms[4] = { ".immed", ".const", ".caddr", ".mm3" };
        bfmt(&b, "%s%s %s %s %s", mn, ind ? ".ind" : "",
             cmplx ? ".cmplx" : ".real", WIN_TYPE_NAMES[wt], mms[mm]);
        if (rpt) bfmt(&b, " %s", FFT_RPT_NAMES[rpt]);
        bfmt(&b, " %s %s .round%u",
             qext ? ".qext" : ".noqext",
             ovs < 10u ? OVS_NAMES[ovs] : ".ovs_bad", rnd);
        if (shsrc) bfmt(&b, " .shift_wr");
        bfmt(&b, " %s", sh < 6u ? SHFT_NAMES[sh] : ".sh_bad");
        if (adptv) bfmt(&b, " .adptv");
        if (dn23)  bfmt(&b, " .23down");

        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));

        if (mm == 0u) {
            uint16_t cc_re = (uint16_t)spt35_bits(in, 31u, 16u);
            mark_bits(&mhi, &mlo, 31u, 16u);
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u, 0x%04x", vec, a0, si, di, (unsigned)coef);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u, 0x%04x", vec, a0, a1, si, di, (unsigned)coef);
            if (cc_re != 0u)
                bfmt(&b, ", 0x%04x", (unsigned)cc_re);
        } else {
            unsigned mmod  = (unsigned)spt35_bits(in, 31u, 28u);
            unsigned aofst = (unsigned)spt35_bits(in, 27u, 25u);
            unsigned minc  = (unsigned)spt35_bits(in, 24u, 16u);
            unsigned awr   = (unsigned)spt35_bits(in, 15u, 10u);
            mark_bits(&mhi, &mlo, 31u, 10u);
            if (mmod >= 10u) bad = 1;
            if (adptv || shsrc || aofst != 0u)
                bfmt(&b, " %s", ADPTV_OFST_NAMES[aofst]);
            spt35_format_addr(coef, sym, a2, sizeof(a2));
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u, %s, %s, %u",
                     vec, a0, si, di, a2,
                     mmod < 10u ? MCA_MOD_NAMES[mmod] : ".mod_bad", minc);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u, %s, %s, %u",
                     vec, a0, a1, si, di, a2,
                     mmod < 10u ? MCA_MOD_NAMES[mmod] : ".mod_bad", minc);
            if (adptv || shsrc || awr != 0u) {
                fmt_wr6(awr, sym, a3, sizeof(a3));
                bfmt(&b, ", %s", a3);
            }
        }
        break;
    }

    case SPT35_OP_RDX2:
    case SPT35_OP_IRDX2: {
        const char *mn = (in->opcode == SPT35_OP_RDX2) ? "rdx2" : "irdx2";
        unsigned cmplx = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned rnd   = (unsigned)spt35_bits(in, 118u, 116u);
        unsigned split = (unsigned)spt35_bits(in, 115u, 115u);
        unsigned adptv = (unsigned)spt35_bits(in, 114u, 114u);
        unsigned dn23  = (unsigned)spt35_bits(in, 113u, 113u);
        unsigned qext  = (unsigned)spt35_bits(in, 112u, 112u);
        unsigned rpt   = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t coef  = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned aofst = (unsigned)spt35_bits(in, 27u, 25u);
        unsigned awr   = (unsigned)spt35_bits(in, 15u, 10u);
        unsigned shsrc = (unsigned)spt35_bits(in, 7u, 7u);
        unsigned sh    = (unsigned)spt35_bits(in, 6u, 4u);
        unsigned ovs   = (unsigned)spt35_bits(in, 3u, 0u);

        mark_bits(&mhi, &mlo, 121u, 121u);
        mark_bits(&mhi, &mlo, 118u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 63u, 32u);
        mark_bits(&mhi, &mlo, 27u, 25u);
        mark_bits(&mhi, &mlo, 15u, 10u);
        mark_bits(&mhi, &mlo, 7u, 0u);
        if (sh >= 6u || ovs >= 10u) bad = 1;

        bfmt(&b, "%s%s %s", mn, ind ? ".ind" : "", cmplx ? ".cmplx" : ".real");
        if (in->opcode == SPT35_OP_RDX2 || split)
            bfmt(&b, " %s", split ? ".opsplit" : ".nosplit");
        bfmt(&b, " %s %s .round%u",
             qext ? ".qext" : ".noqext",
             ovs < 10u ? OVS_NAMES[ovs] : ".ovs_bad", rnd);
        if (rpt) bfmt(&b, " %s", FFT_RPT_NAMES[rpt]);
        if (shsrc) bfmt(&b, " .shift_wr");
        bfmt(&b, " %s", sh < 6u ? SHFT_NAMES[sh] : ".sh_bad");
        if (adptv) bfmt(&b, " .adptv");
        if (dn23)  bfmt(&b, " .23down");
        if (adptv || shsrc || aofst != 0u)
            bfmt(&b, " %s", ADPTV_OFST_NAMES[aofst]);

        spt35_format_addr(src,  sym, a0, sizeof(a0));
        spt35_format_addr(dst,  sym, a1, sizeof(a1));
        spt35_format_addr(coef, sym, a2, sizeof(a2));
        if (ind)
            bfmt(&b, ", %u, %s, %u, %u, %s", vec, a0, si, di, a2);
        else
            bfmt(&b, ", %u, %s, %s, %u, %u, %s", vec, a0, a1, si, di, a2);
        if (adptv || shsrc || awr != 0u) {
            fmt_wr6(awr, sym, a3, sizeof(a3));
            bfmt(&b, ", %s", a3);
        }
        break;
    }

    case SPT35_OP_WIN: {
        unsigned cmplx = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned wt    = (unsigned)spt35_bits(in, 120u, 119u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t coef  = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned mm    = (unsigned)spt35_bits(in, 9u, 8u);
        unsigned shsrc = (unsigned)spt35_bits(in, 7u, 7u);
        unsigned sh    = (unsigned)spt35_bits(in, 6u, 4u);

        mark_bits(&mhi, &mlo, 121u, 119u);
        mark_bits(&mhi, &mlo, 109u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 63u, 32u);
        mark_bits(&mhi, &mlo, 9u, 4u);
        if (mm == 3u || sh >= 6u) bad = 1;

        static const char *const mms[4] = { ".immed", ".const", ".caddr", ".mm3" };
        bfmt(&b, "win%s %s %s %s", ind ? ".ind" : "",
             cmplx ? ".cmplx" : ".real", WIN_TYPE_NAMES[wt], mms[mm]);
        if (shsrc) bfmt(&b, " .shift_wr");
        bfmt(&b, " %s", sh < 6u ? SHFT_NAMES[sh] : ".sh_bad");

        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));

        if (mm == 0u) {
            uint16_t cc_re = (uint16_t)spt35_bits(in, 31u, 16u);
            mark_bits(&mhi, &mlo, 31u, 16u);
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u, 0x%04x, 0x%04x",
                     vec, a0, si, di, (unsigned)coef, (unsigned)cc_re);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u, 0x%04x, 0x%04x",
                     vec, a0, a1, si, di, (unsigned)coef, (unsigned)cc_re);
        } else {
            unsigned mmod  = (unsigned)spt35_bits(in, 31u, 28u);
            unsigned aofst = (unsigned)spt35_bits(in, 27u, 25u);
            unsigned minc  = (unsigned)spt35_bits(in, 24u, 16u);
            unsigned swr   = (unsigned)spt35_bits(in, 15u, 10u);
            mark_bits(&mhi, &mlo, 31u, 10u);
            if (mmod >= 10u) bad = 1;
            if (shsrc || aofst != 0u)
                bfmt(&b, " %s", ADPTV_OFST_NAMES[aofst]);
            spt35_format_addr(coef, sym, a2, sizeof(a2));
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u, %s, %s, %u",
                     vec, a0, si, di, a2,
                     mmod < 10u ? MCA_MOD_NAMES[mmod] : ".mod_bad", minc);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u, %s, %s, %u",
                     vec, a0, a1, si, di, a2,
                     mmod < 10u ? MCA_MOD_NAMES[mmod] : ".mod_bad", minc);
            if (shsrc || swr != 0u) {
                fmt_wr6(swr, sym, a3, sizeof(a3));
                bfmt(&b, ", %s", a3);
            }
        }
        break;
    }

    case SPT35_OP_COPY: {
        unsigned dt2      = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned pre      = (unsigned)spt35_bits(in, 119u, 118u);
        unsigned rst_acc  = (unsigned)spt35_bits(in, 117u, 117u);
        unsigned ct       = (unsigned)spt35_bits(in, 116u, 112u);
        unsigned rst_keep = (unsigned)spt35_bits(in, 111u, 111u);
        unsigned mask_md  = (unsigned)spt35_bits(in, 110u, 110u);
        unsigned ind      = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec      = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src      = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst      = (uint16_t)spt35_bits(in, 79u, 64u);
        unsigned si       = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di       = (unsigned)spt35_bits(in, 39u, 32u);
        uint32_t cp_mask  = (uint32_t)spt35_bits(in, 31u, 0u);

        mark_bits(&mhi, &mlo, 121u, 109u);
        mark_bits(&mhi, &mlo, 108u, 96u);
        if (dt2 >= 3u || pre >= 3u || ct >= 22u) bad = 1;

        bfmt(&b, "copy.%s%s",
             ct < 22u ? COPY_TYPE_NAMES[ct] : "bad",
             (ct != 11u && ind) ? ".ind" : "");
        if (dt2 != 0u && dt2 < 3u) bfmt(&b, " %s", DT2_NAMES[dt2]);
        if (pre != 0u && pre < 3u) bfmt(&b, " %s", PRE_NAMES[pre]);
        if (rst_acc) bfmt(&b, " .rst_wr");
        if (ct == 11u) {
            if (ind) bad = 1;
            if (rst_keep) bfmt(&b, " .reset_values");
            if (mask_md)  bfmt(&b, " .mask");
            mark_bits(&mhi, &mlo, 79u, 64u);
            mark_bits(&mhi, &mlo, 39u, 32u);
            mark_bits(&mhi, &mlo, 31u, 0u);
            spt35_format_addr(dst, sym, a1, sizeof(a1));
            if (src == 0u && si == 0u) {
                bfmt(&b, ", %u, %s, %u, 0x%x", vec, a1, di, cp_mask);
            } else if (si == 0u) {
                mark_bits(&mhi, &mlo, 95u, 80u);
                spt35_format_addr(src, sym, a0, sizeof(a0));
                bfmt(&b, ", %u, %s, %s, %u, 0x%x", vec, a0, a1, di, cp_mask);
            } else {
                mark_bits(&mhi, &mlo, 95u, 80u);
                mark_bits(&mhi, &mlo, 47u, 40u);
                spt35_format_addr(src, sym, a0, sizeof(a0));
                bfmt(&b, ", %u, %s, %s, %u, %u, 0x%x", vec, a0, a1, si, di, cp_mask);
            }
        } else {
            if (rst_keep)
                bfmt(&b, " .reset_values");
            else if (ct >= 7u && ct <= 10u)
                bfmt(&b, " .keep_orig");
            if (mask_md) bfmt(&b, " .mask");

            mark_bits(&mhi, &mlo, 95u, 80u);
            if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
            mark_bits(&mhi, &mlo, 47u, 32u);

            spt35_format_addr(src, sym, a0, sizeof(a0));
            spt35_format_addr(dst, sym, a1, sizeof(a1));
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u", vec, a0, si, di);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u", vec, a0, a1, si, di);

            if (ct == 3u || (ct >= 13u && ct <= 16u)) {
                unsigned bs = (unsigned)spt35_bits(in, 63u, 56u);
                unsigned bd = (unsigned)spt35_bits(in, 54u, 48u);
                mark_bits(&mhi, &mlo, 63u, 56u);
                mark_bits(&mhi, &mlo, 54u, 48u);
                bfmt(&b, ", %u, %u", bs, bd);
                if (mask_md || cp_mask != 0u) {
                    mark_bits(&mhi, &mlo, 31u, 0u);
                    bfmt(&b, ", 0x%x", cp_mask);
                }
            } else if (ct == 1u || ct == 2u || (ct >= 17u && ct <= 20u)) {
                uint16_t lo16 = (uint16_t)(cp_mask & 0xFFFFu);
                uint16_t hi16 = (uint16_t)((cp_mask >> 16) & 0xFFFFu);
                mark_bits(&mhi, &mlo, 31u, 0u);
                spt35_format_addr(lo16, sym, a2, sizeof(a2));
                if (ct >= 18u || hi16 != 0u)
                    bfmt(&b, ", %s, 0x%x", a2, (unsigned)hi16);
                else
                    bfmt(&b, ", %s", a2);
            } else if (ct == 21u) {
                uint16_t tw = (uint16_t)spt35_bits(in, 63u, 48u);
                mark_bits(&mhi, &mlo, 63u, 48u);
                spt35_format_addr(tw, sym, a2, sizeof(a2));
                bfmt(&b, ", %s", a2);
                if (mask_md || cp_mask != 0u) {
                    mark_bits(&mhi, &mlo, 31u, 0u);
                    bfmt(&b, ", 0x%x", cp_mask);
                }
            } else if (mask_md || cp_mask != 0u) {
                mark_bits(&mhi, &mlo, 31u, 0u);
                bfmt(&b, ", 0x%x", cp_mask);
            }
        }
        break;
    }

    case SPT35_OP_VMT: {
        static const char *const s1n[4] = {
            ".no_sq2s1", ".abs_sq2s1", ".mag_sq2s1", ".conj_sq2s1"
        };
        static const char *const s2n[8] = {
            "no_sq2s2", "shift_sq2s2", "wr_off_sq2s2", "imm_off_sq2s2",
            "vec_sq2s2", "vec_shift_sq2s2", "atan2_sq2s2", "vec_sub_sq2s2"
        };
        static const char *const ipn[3] = { ".in_24real", ".in_24im", ".in_48" };
        unsigned rst   = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned cmplx = (unsigned)spt35_bits(in, 120u, 120u);
        unsigned sq1   = (unsigned)spt35_bits(in, 119u, 119u);
        unsigned s1    = (unsigned)spt35_bits(in, 118u, 117u);
        unsigned s2    = (unsigned)spt35_bits(in, 116u, 114u);
        unsigned s3    = (unsigned)spt35_bits(in, 113u, 113u);
        unsigned op    = (unsigned)spt35_bits(in, 112u, 112u);
        unsigned ip    = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t wra   = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        uint16_t imdt  = (uint16_t)spt35_bits(in, 31u, 16u);
        uint16_t extra = (uint16_t)spt35_bits(in, 15u, 0u);

        mark_bits(&mhi, &mlo, 121u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 47u, 32u);
        if (ip >= 3u) bad = 1;

        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));

        if (sq1 && !rst && !s1 && !s2 && !s3 && !wra && !imdt && !extra) {
            bfmt(&b, "vmt.sq1%s %s %s %s", ind ? ".ind" : "",
                 cmplx ? ".cmplx" : ".real",
                 ip < 3u ? ipn[ip] : ".in_bad",
                 op ? ".op_on" : ".op_off");
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u", vec, a0, si, di);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u", vec, a0, a1, si, di);
        } else {
            bfmt(&b, "vmt.%s%s %s %s %s %s%s %s",
                 s2n[s2], ind ? ".ind" : "",
                 cmplx ? ".cmplx" : ".real",
                 rst ? ".rst_sum" : ".no_rst",
                 ip < 3u ? ipn[ip] : ".in_bad",
                 op ? ".op_on" : ".op_off",
                 sq1 ? " .sq1" : "",
                 s1n[s1]);
            if (s2 != 0u) {
                mark_bits(&mhi, &mlo, 15u, 0u);
                if (s2 == 3u) {
                    mark_bits(&mhi, &mlo, 31u, 16u);
                    bfmt(&b, " #0x%x", (unsigned)extra);
                    if (imdt != 0u)
                        bfmt(&b, " #0x%x", (unsigned)imdt);
                } else if (s2 == 6u) {
                    bfmt(&b, " %u", (unsigned)extra);
                } else {
                    spt35_format_addr(extra, sym, a2, sizeof(a2));
                    bfmt(&b, " %s", a2);
                }
            }
            bfmt(&b, " %s", s3 ? ".sum_sq2s3" : ".no_sq2s3");
            if (ind)
                bfmt(&b, ", %u, %s, %u, %u", vec, a0, si, di);
            else
                bfmt(&b, ", %u, %s, %s, %u, %u", vec, a0, a1, si, di);
            if (s3 || wra != 0u) {
                mark_bits(&mhi, &mlo, 63u, 48u);
                spt35_format_addr(wra, sym, a3, sizeof(a3));
                bfmt(&b, ", %s", a3);
            }
        }
        break;
    }

    case SPT35_OP_FIR:
    case SPT35_OP_SCP: {
        int is_fir = (in->opcode == SPT35_OP_FIR);
        const char *mn = is_fir ? "fir" : "scp";
        unsigned cmplx = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned cm    = (unsigned)spt35_bits(in, 120u, 119u);
        unsigned init  = (unsigned)spt35_bits(in, 116u, 116u);
        unsigned taps  = (unsigned)spt35_bits(in, 115u, 112u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        uint16_t coef  = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned aofst = (unsigned)spt35_bits(in, 27u, 25u);
        unsigned swr   = (unsigned)spt35_bits(in, 15u, 10u);
        unsigned shsrc = (unsigned)spt35_bits(in, 7u, 7u);
        unsigned sh    = (unsigned)spt35_bits(in, 6u, 4u);

        mark_bits(&mhi, &mlo, 121u, 119u);
        if (is_fir) mark_bits(&mhi, &mlo, 116u, 116u);
        mark_bits(&mhi, &mlo, 115u, 112u);
        mark_bits(&mhi, &mlo, 109u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 63u, 32u);
        mark_bits(&mhi, &mlo, 27u, 25u);
        mark_bits(&mhi, &mlo, 15u, 10u);
        mark_bits(&mhi, &mlo, 7u, 4u);
        if (sh >= 6u) bad = 1;

        static const char *const scp_cm[4] = { ".coef_cmplx", ".cmplx_win", ".coef_im", ".coef_re" };
        static const char *const fir_cm[4] = { ".coef_cmplx", ".cmplx_win", ".real_win_im_tram", ".real_win_real_tram" };
        bfmt(&b, "%s%s %s %s", mn, ind ? ".ind" : "",
             cmplx ? ".cmplx" : ".real",
             is_fir ? fir_cm[cm] : scp_cm[cm]);
        if (is_fir && init) bfmt(&b, " .const_init");
        if (shsrc) bfmt(&b, " .shift_wr");
        bfmt(&b, " %s", sh < 6u ? SHFT_NAMES[sh] : ".sh_bad");
        if (shsrc || aofst != 0u) bfmt(&b, " %s", ADPTV_OFST_NAMES[aofst]);

        spt35_format_addr(src,  sym, a0, sizeof(a0));
        spt35_format_addr(dst,  sym, a1, sizeof(a1));
        spt35_format_addr(coef, sym, a2, sizeof(a2));
        unsigned taps_disp = (taps == 0u) ? 16u : taps;
        if (ind)
            bfmt(&b, " %u, %u, %s, %u, %u, %s", taps_disp, vec, a0, si, di, a2);
        else
            bfmt(&b, " %u, %u, %s, %s, %u, %u, %s", taps_disp, vec, a0, a1, si, di, a2);
        if (shsrc || swr != 0u) {
            fmt_wr6(swr, sym, a3, sizeof(a3));
            bfmt(&b, ", %s", a3);
        }
        break;
    }

    case SPT35_OP_HIST: {
        static const char *const hmn[4] = { ".read_store", ".read", ".acc", ".store" };
        static const char *const bsn[3] = { ".16_24bins", ".32bins", ".64bins" };
        static const char *const pkn[3] = { ".no_pack_real", ".no_pack_im", ".pack" };
        unsigned dt2  = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned pre  = (unsigned)spt35_bits(in, 119u, 118u);
        unsigned hm   = (unsigned)spt35_bits(in, 117u, 116u);
        unsigned bs   = (unsigned)spt35_bits(in, 115u, 114u);
        unsigned pk   = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind  = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec  = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src  = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        unsigned si   = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di   = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned thr  = (unsigned)spt35_bits(in, 15u, 10u);
        unsigned dsz  = (unsigned)spt35_bits(in, 0u, 0u);

        mark_bits(&mhi, &mlo, 121u, 114u);
        mark_bits(&mhi, &mlo, 111u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 47u, 32u);
        mark_bits(&mhi, &mlo, 15u, 10u);
        mark_bits(&mhi, &mlo, 0u, 0u);
        if (dt2 >= 3u || pre >= 3u || bs >= 3u || pk >= 3u) bad = 1;

        bfmt(&b, "hist%s %s %s %s %s %s %s", ind ? ".ind" : "",
             dt2 < 3u ? DT2_NAMES[dt2] : ".dt_bad",
             pre < 3u ? PRE_NAMES[pre] : ".pre_bad",
             hmn[hm],
             bs < 3u ? bsn[bs] : ".bs_bad",
             pk < 3u ? pkn[pk] : ".pk_bad",
             dsz ? ".24bits" : ".16bits");
        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));
        if (ind)
            bfmt(&b, ", %u, %s, %u, %u, %u", vec, a0, si, di, thr);
        else
            bfmt(&b, ", %u, %s, %s, %u, %u, %u", vec, a0, a1, si, di, thr);
        break;
    }

    case SPT35_OP_MAXS: {
        static const char *const mmn[4]  = { "gm", "lm", "lmth", "th" };
        static const char *const ipn[3]  = { ".in_24real", ".in_24im", ".in_48packed" };
        static const char *const omn[3]  = { ".bfld", ".tag", ".idx" };
        static const char *const bfn[3]  = { ".8bits", ".16bits", ".24bits" };
        static const char *const mxn[4]  = { "", ".maxsn_16", ".maxsn_8", ".maxsn_4" };
        unsigned dt2   = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned pre   = (unsigned)spt35_bits(in, 119u, 118u);
        unsigned tag   = (unsigned)spt35_bits(in, 116u, 116u);
        unsigned mode  = (unsigned)spt35_bits(in, 115u, 114u);
        unsigned cyc   = (unsigned)spt35_bits(in, 113u, 113u);
        unsigned ip    = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind   = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec   = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src   = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst   = (uint16_t)spt35_bits(in, 79u, 64u);
        unsigned si    = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di    = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned prld  = (unsigned)spt35_bits(in, 23u, 23u);
        unsigned ge    = (unsigned)spt35_bits(in, 22u, 22u);
        unsigned om    = (unsigned)spt35_bits(in, 21u, 20u);
        unsigned bf    = (unsigned)spt35_bits(in, 19u, 18u);
        unsigned mx    = (unsigned)spt35_bits(in, 17u, 16u);
        uint16_t thr   = (uint16_t)spt35_bits(in, 15u, 0u);

        mark_bits(&mhi, &mlo, 121u, 118u);
        mark_bits(&mhi, &mlo, 116u, 113u);
        mark_bits(&mhi, &mlo, 111u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 47u, 32u);
        mark_bits(&mhi, &mlo, 23u, 0u);
        if (dt2 >= 3u || pre >= 3u || ip >= 3u || om >= 3u || bf >= 3u) bad = 1;

        bfmt(&b, "maxs.%s%s", mmn[mode], ind ? ".ind" : "");
        if (mx) bfmt(&b, " %s", mxn[mx]);
        bfmt(&b, " %s %s",
             dt2 < 3u ? DT2_NAMES[dt2] : ".dt_bad",
             pre < 3u ? PRE_NAMES[pre] : ".pre_bad");
        if (tag)  bfmt(&b, " .tag_in");
        if (cyc)  bfmt(&b, " .cyc_ext");
        bfmt(&b, " %s", ip < 3u ? ipn[ip] : ".ip_bad");
        if (prld) bfmt(&b, " .preload");
        if (ge)   bfmt(&b, " .ge_thld");
        if (om != 0u || mode != 0u)
            bfmt(&b, " %s", om < 3u ? omn[om] : ".om_bad");
        if (bf != 0u)
            bfmt(&b, " %s", bf < 3u ? bfn[bf] : ".bf_bad");

        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));
        if (ind)
            bfmt(&b, ", %u, %s, %u, %u", vec, a0, si, di);
        else
            bfmt(&b, ", %u, %s, %s, %u, %u", vec, a0, a1, si, di);
        if (mode == 2u || mode == 3u || prld || thr != 0u) {
            spt35_format_addr(thr, sym, a2, sizeof(a2));
            bfmt(&b, ", %s", a2);
        }
        break;
    }

    case SPT35_OP_PDMA: {
        unsigned ind  = (unsigned)spt35_bits(in, 121u, 121u);
        unsigned se   = (unsigned)spt35_bits(in, 120u, 120u);
        unsigned pk   = (unsigned)spt35_bits(in, 119u, 114u);
        unsigned dir  = (unsigned)spt35_bits(in, 113u, 113u);
        unsigned sync = (unsigned)spt35_bits(in, 112u, 112u);
        unsigned vec  = (unsigned)spt35_bits(in, 111u, 96u);
        uint32_t sys  = (uint32_t)spt35_bits(in, 95u, 64u);
        uint16_t orad = (uint16_t)spt35_bits(in, 63u, 48u);
        unsigned os   = (unsigned)spt35_bits(in, 47u, 36u);
        unsigned oc   = (unsigned)spt35_bits(in, 35u, 24u);
        unsigned ss   = (unsigned)spt35_bits(in, 23u, 12u);
        unsigned sc   = (unsigned)spt35_bits(in, 11u, 0u);
        mark_bits(&mhi, &mlo, 121u, 0u);

        const char *pkn = pdma_pack_pspt(pk);
        if (pkn)
            snprintf(a0, sizeof(a0), "%s", pkn);
        else
            snprintf(a0, sizeof(a0), ".pack%u", pk);
        spt35_format_addr(orad, sym, a1, sizeof(a1));
        bfmt(&b, "pdma%s %s %s %s %s, %u, 0x%08x, %s, %u, %u, %u, %u",
             ind ? ".ind" : "",
             se ? ".signext" : ".zeropad",
             a0,
             dir ? ".opram2sysram" : ".sysram2opram",
             sync ? ".sync" : ".async",
             vec, sys, a1, os, oc, ss, sc);
        break;
    }

    case SPT35_OP_SORT2D: {
        static const char *const ssn[3] = { ".ss4", ".ss8", ".ss16" };
        static const char *const ipn[3] = { ".in_24real", ".in_24im", ".in_48packed" };
        unsigned dt2  = (unsigned)spt35_bits(in, 121u, 120u);
        unsigned pre  = (unsigned)spt35_bits(in, 119u, 118u);
        unsigned tidx = (unsigned)spt35_bits(in, 115u, 112u);
        unsigned ip   = (unsigned)spt35_bits(in, 111u, 110u);
        unsigned ind  = (unsigned)spt35_bits(in, 109u, 109u);
        unsigned vec  = (unsigned)spt35_bits(in, 108u, 96u);
        uint16_t src  = (uint16_t)spt35_bits(in, 95u, 80u);
        uint16_t dst  = (uint16_t)spt35_bits(in, 79u, 64u);
        unsigned si   = (unsigned)spt35_bits(in, 47u, 40u);
        unsigned di   = (unsigned)spt35_bits(in, 39u, 32u);
        unsigned rank = (unsigned)spt35_bits(in, 21u, 18u);
        unsigned ss   = (unsigned)spt35_bits(in, 17u, 16u);

        mark_bits(&mhi, &mlo, 121u, 118u);
        mark_bits(&mhi, &mlo, 115u, 80u);
        if (!ind) mark_bits(&mhi, &mlo, 79u, 64u);
        mark_bits(&mhi, &mlo, 47u, 32u);
        mark_bits(&mhi, &mlo, 21u, 16u);
        if (dt2 >= 3u || pre >= 3u || ip >= 3u || ss >= 3u) bad = 1;

        bfmt(&b, "sort%s %s %s %s %s", ind ? ".ind" : "",
             dt2 < 3u ? DT2_NAMES[dt2] : ".dt_bad",
             pre < 3u ? PRE_NAMES[pre] : ".pre_bad",
             ss < 3u ? ssn[ss] : ".ss_bad",
             ip < 3u ? ipn[ip] : ".ip_bad");
        if (rank != 0u) bfmt(&b, " .rank%u", rank);
        if (tidx != 0u) bfmt(&b, " %u", tidx);
        spt35_format_addr(src, sym, a0, sizeof(a0));
        spt35_format_addr(dst, sym, a1, sizeof(a1));
        if (ind)
            bfmt(&b, ", %u, %s, %u, %u", vec, a0, si, di);
        else
            bfmt(&b, ", %u, %s, %s, %u, %u", vec, a0, a1, si, di);
        break;
    }

    default:
        bad = 1;
        bfmt(&b, ".word128 0x%016llx, 0x%016llx",
             (unsigned long long)in->hi, (unsigned long long)in->lo);
        break;
    }

    int unk = bad || ((in->hi & ~mhi) != 0ULL) || ((in->lo & ~mlo) != 0ULL);
    if (has_unknown_bits)
        *has_unknown_bits = unk;
    return (int)b.pos;
}
