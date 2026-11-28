/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP SPT 3.5 memory subsystem, ORAM/TRAM addressing, COPY (22 sub-modes),
 * and PDMA engine (16/24-bit real/cmplx, 16swap, CP4D/CP4Q/CP4Q_FMTB/CP16_FMTB).
 *
 * PRECISION NOTE:
 *   Uncompressed PDMA formats (.16real/.16cmplx/.16swap/.24real/.48real) are
 *   0-bit SHA-256 verified against the 5 official NXP S32R41 golden .dat files.
 *   Block-floating compression codecs (.cp4d/.cp4q/.cp4q_fmtb/.cp8d/.cp16) are
 *   functionally verified on the 1024x128 CP4D range/Doppler pipeline, but exact
 *   1-LSB exponent-threshold / bit-packing edge cases have not yet been 0-bit
 *   verified against silicon/MEX golden dumps.
 */

#include "spt35_priv.h"

#include <stdlib.h>
#include <string.h>

/* ---- SysRAM / Bus helpers ---- */

static void notify_watches(spt35_core *c, uint32_t addr, size_t len) {
    if (c->nwatches == 0 || len == 0)
        return;
    uint64_t a0 = addr;
    uint64_t a1 = a0 + (uint64_t)len - 1ULL;
    for (int i = 0; i < c->nwatches; i++) {
        if (a1 >= c->watches[i].lo && a0 <= c->watches[i].hi) {
            c->watches[i].fn(c, c->watches[i].opaque, addr, len);
        }
    }
}

int spt35_sys_read(spt35_core *c, uint32_t addr, uint8_t *dst, size_t len) {
    if (len == 0)
        return 0;
    for (int i = 0; i < c->nram; i++) {
        uint64_t base = c->ram[i].base;
        uint64_t end  = base + c->ram[i].size;
        if ((uint64_t)addr >= base && (uint64_t)addr + len <= end) {
            memcpy(dst, c->ram[i].host + (addr - c->ram[i].base), len);
            return 0;
        }
    }
    if (c->has_bus && c->bus.read) {
        return c->bus.read(c->bus.opaque, addr, dst, len);
    }
    return -1;
}

int spt35_sys_write(spt35_core *c, uint32_t addr, const uint8_t *src, size_t len) {
    if (len == 0)
        return 0;
    for (int i = 0; i < c->nram; i++) {
        uint64_t base = c->ram[i].base;
        uint64_t end  = base + c->ram[i].size;
        if ((uint64_t)addr >= base && (uint64_t)addr + len <= end) {
            memcpy(c->ram[i].host + (addr - c->ram[i].base), src, len);
            notify_watches(c, addr, len);
            return 0;
        }
    }
    if (c->has_bus && c->bus.write) {
        int rc = c->bus.write(c->bus.opaque, addr, src, len);
        if (rc == 0)
            notify_watches(c, addr, len);
        return rc;
    }
    return -1;
}

/* ---- FMTB sideband exponent map (open-addressed hash table, <= 50% load) ---- */

static int fmtb_rehash(spt35_core *c, size_t ncap) {
    spt35_fmtb_ent *ntab = (spt35_fmtb_ent *)calloc(ncap, sizeof(spt35_fmtb_ent));
    if (!ntab)
        return -1;
    size_t nmask = ncap - 1u;
    if (c->fmtb_tab) {
        for (size_t i = 0; i < c->fmtb_cap; i++) {
            if (c->fmtb_tab[i].used) {
                size_t nh = ((size_t)c->fmtb_tab[i].addr * 2654435761u) & nmask;
                while (ntab[nh].used)
                    nh = (nh + 1u) & nmask;
                ntab[nh] = c->fmtb_tab[i];
            }
        }
        free(c->fmtb_tab);
    }
    c->fmtb_tab = ntab;
    c->fmtb_cap = ncap;
    return 0;
}

void spt35_fmtb_reserve(spt35_core *c, size_t min_entries) {
    if (!c)
        return;
    size_t need = min_entries * 2u;
    if (need < (size_t)SPT35_FMTB_HASH_SZ)
        need = (size_t)SPT35_FMTB_HASH_SZ;
    if (c->fmtb_tab && c->fmtb_cap >= need)
        return;
    size_t ncap = c->fmtb_cap ? c->fmtb_cap : (size_t)SPT35_FMTB_HASH_SZ;
    while (ncap < need && ncap <= (SIZE_MAX >> 1))
        ncap <<= 1;
    (void)fmtb_rehash(c, ncap);
}

static void fmtb_set(spt35_core *c, uint32_t addr, uint8_t exp) {
    if (!c)
        return;
    if (!c->fmtb_tab) {
        if (fmtb_rehash(c, (size_t)SPT35_FMTB_HASH_SZ) != 0)
            return;
    } else if ((c->fmtb_len + 1u) * 2u > c->fmtb_cap) {
        if (fmtb_rehash(c, c->fmtb_cap * 2u) != 0)
            return;
    }
    size_t mask = c->fmtb_cap - 1u;
    size_t h = ((size_t)addr * 2654435761u) & mask;
    for (size_t probe = 0; probe < c->fmtb_cap; probe++) {
        size_t idx = (h + probe) & mask;
        if (!c->fmtb_tab[idx].used) {
            c->fmtb_tab[idx].used = 1;
            c->fmtb_tab[idx].addr = addr;
            c->fmtb_tab[idx].exp  = exp;
            c->fmtb_len++;
            return;
        }
        if (c->fmtb_tab[idx].addr == addr) {
            c->fmtb_tab[idx].exp = exp;
            return;
        }
    }
}

static uint8_t fmtb_get(const spt35_core *c, uint32_t addr) {
    if (!c || !c->fmtb_tab)
        return 0u;
    size_t mask = c->fmtb_cap - 1u;
    size_t h = ((size_t)addr * 2654435761u) & mask;
    for (size_t probe = 0; probe < c->fmtb_cap; probe++) {
        size_t idx = (h + probe) & mask;
        if (!c->fmtb_tab[idx].used)
            return 0u;
        if (c->fmtb_tab[idx].addr == addr)
            return c->fmtb_tab[idx].exp;
    }
    return 0u;
}

uint8_t spt35_get_fmtb_exp(const spt35_core *c, uint32_t addr) {
    return fmtb_get(c, addr);
}

void spt35_get_fmtb_exps(const spt35_core *c, uint32_t base_addr,
                         size_t n_beats, uint32_t stride_bytes, uint8_t *out) {
    if (!out || n_beats == 0u)
        return;
    if (!c || !c->fmtb_tab) {
        memset(out, 0, n_beats);
        return;
    }
    for (size_t i = 0; i < n_beats; i++) {
        uint32_t addr = base_addr + (uint32_t)(i * (size_t)stride_bytes);
        out[i] = fmtb_get(c, addr);
    }
}

void spt35_set_fmtb_exp(spt35_core *c, uint32_t addr, uint8_t exp) {
    fmtb_set(c, addr, exp);
}

void spt35_set_fmtb_exps(spt35_core *c, uint32_t base_addr,
                         size_t n_beats, uint32_t stride_bytes, const uint8_t *exps) {
    if (!c || !exps || n_beats == 0u)
        return;
    spt35_fmtb_reserve(c, c->fmtb_len + n_beats);
    for (size_t i = 0; i < n_beats; i++) {
        uint32_t addr = base_addr + (uint32_t)(i * (size_t)stride_bytes);
        fmtb_set(c, addr, exps[i]);
    }
}

void spt35_clear_fmtb_exp(spt35_core *c) {
    if (!c)
        return;
    if (c->fmtb_tab && c->fmtb_cap > 0u)
        memset(c->fmtb_tab, 0, c->fmtb_cap * sizeof(spt35_fmtb_ent));
    c->fmtb_len = 0u;
}

/* ---- ORAM / TRAM / WR / SPR cell access ---- */

int spt35_bank_ptrs(spt35_core *c, uint32_t addr, int32_t **re, int32_t **im,
                    uint32_t *off, uint32_t *cap) {
    addr &= 0xFFFFu;
    if (addr >= 0x8000u) {
        *re  = c->oram_re;
        *im  = c->oram_im;
        *off = addr - 0x8000u;
        *cap = SPT35_ORAM_CELLS;
        return 0;
    }
    if (addr >= 0x4000u && addr < 0x6000u) {
        *re  = c->tram_re;
        *im  = c->tram_im;
        *off = addr - 0x4000u;
        *cap = SPT35_TRAM_CELLS;
        return 0;
    }
    return -1;
}

uint32_t spt35_vec_addr(uint32_t off, uint32_t elem, uint32_t col_inc) {
    return off + (elem >> 3) * (col_inc << 3) + (elem & 7u);
}

uint64_t spt35_cell_read48(const spt35_core *c, uint32_t addr) {
    addr &= 0xFFFFu;
    if (addr >= 0x8000u) {
        uint32_t i = (addr - 0x8000u) & (SPT35_ORAM_CELLS - 1u);
        uint64_t re = (uint64_t)((uint32_t)c->oram_re[i] & 0xFFFFFFu);
        uint64_t im = (uint64_t)((uint32_t)c->oram_im[i] & 0xFFFFFFu);
        return (im << 24) | re;
    }
    if (addr >= 0x4000u && addr < 0x6000u) {
        uint32_t i = (addr - 0x4000u) & (SPT35_TRAM_CELLS - 1u);
        uint64_t re = (uint64_t)((uint32_t)c->tram_re[i] & 0xFFFFFFu);
        uint64_t im = (uint64_t)((uint32_t)c->tram_im[i] & 0xFFFFFFu);
        return (im << 24) | re;
    }
    if (addr < 64u)
        return c->wr[addr] & 0xFFFFFFFFFFFFULL;
    if (addr == 0x1012u)
        return (uint64_t)(c->spr_rej & 0xFFFFFFu);
    if (addr == 0x1014u)
        return (uint64_t)(c->spr_maxs_cnt & 0xFFFFFFu);
    return 0ULL;
}

void spt35_cell_write48(spt35_core *c, uint32_t addr, uint64_t val48) {
    val48 &= 0xFFFFFFFFFFFFULL;
    int32_t re = (int32_t)spt35_sext(val48 & 0xFFFFFFULL, 24u);
    int32_t im = (int32_t)spt35_sext((val48 >> 24) & 0xFFFFFFULL, 24u);
    addr &= 0xFFFFu;
    if (addr >= 0x8000u) {
        uint32_t i = (addr - 0x8000u) & (SPT35_ORAM_CELLS - 1u);
        c->oram_re[i] = re;
        c->oram_im[i] = im;
    } else if (addr >= 0x4000u && addr < 0x6000u) {
        uint32_t i = (addr - 0x4000u) & (SPT35_TRAM_CELLS - 1u);
        c->tram_re[i] = re;
        c->tram_im[i] = im;
    } else if (addr < 64u) {
        c->wr[addr] = val48;
    } else if (addr == 0x1012u) {
        c->spr_rej = (uint32_t)(val48 & 0xFFFFFFULL);
    } else if (addr == 0x1014u) {
        c->spr_maxs_cnt = (uint32_t)(val48 & 0xFFFFFFULL);
    }
}

/* ---- Byte-order helpers for SysRAM beats ---- */

static inline uint16_t rd16_mode(const uint8_t *p, int be) {
    return be ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
              : (uint16_t)(((uint16_t)p[1] << 8) | p[0]);
}

static inline void wr16_mode(uint8_t *p, uint16_t v, int be) {
    if (be) {
        p[0] = (uint8_t)(v >> 8);
        p[1] = (uint8_t)(v & 0xFFu);
    } else {
        p[0] = (uint8_t)(v & 0xFFu);
        p[1] = (uint8_t)(v >> 8);
    }
}

static inline uint32_t rd32_mode(const uint8_t *p, int be) {
    if (be) {
        return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16)
             | ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
    }
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void wr32_mode(uint8_t *p, uint32_t v, int be) {
    if (be) {
        p[0] = (uint8_t)(v >> 24);
        p[1] = (uint8_t)(v >> 16);
        p[2] = (uint8_t)(v >> 8);
        p[3] = (uint8_t)(v & 0xFFu);
    } else {
        p[0] = (uint8_t)(v & 0xFFu);
        p[1] = (uint8_t)(v >> 8);
        p[2] = (uint8_t)(v >> 16);
        p[3] = (uint8_t)(v >> 24);
    }
}

/* ---- COPY (opcode 0x25, all 22 subtypes) ---- */

int spt35_exec_copy(spt35_core *c, const spt35_insn *in,
                    int32_t src_adj, int32_t dst_adj, int32_t tw_adj) {
    unsigned ctype     = (unsigned)spt35_bits(in, 116, 112);
    unsigned rst_acc   = (unsigned)spt35_bits(in, 117, 117);
    unsigned pre       = (unsigned)spt35_bits(in, 119, 118);
    unsigned rst_keep  = (unsigned)spt35_bits(in, 111, 111);
    unsigned ima       = (unsigned)spt35_bits(in, 109, 109);
    uint32_t n         = (uint32_t)spt35_bits(in, 108, 96);
    uint32_t src_addr  = (uint32_t)spt35_bits(in, 95, 80);
    uint32_t dst_addr  = (uint32_t)spt35_bits(in, 79, 64);
    uint32_t si        = (uint32_t)spt35_bits(in, 47, 40);
    uint32_t di        = (uint32_t)spt35_bits(in, 39, 32);
    uint32_t blk_si    = (uint32_t)spt35_bits(in, 63, 56);
    uint32_t blk_di    = (uint32_t)spt35_bits(in, 54, 48);
    uint32_t cp_mask   = (uint32_t)spt35_bits(in, 31, 0);

    if (ima) {
        uint64_t iv = c->wr[src_addr & 0x3Fu];
        src_addr = (uint32_t)((iv >> 24) & 0xFFFFu);
        dst_addr = (uint32_t)(iv & 0xFFFFu);
    }
    if (n == 0u) n = 8192u; /* RSDK MAX_VEC_SIZE = 0 encodes 8192 operands */
    src_addr = (uint32_t)((int32_t)src_addr + src_adj) & 0xFFFFu;
    dst_addr = (uint32_t)((int32_t)dst_addr + dst_adj) & 0xFFFFu;

    int32_t *d_re = NULL, *d_im = NULL;
    uint32_t d_off = 0, d_cap = 0;
    if (spt35_bank_ptrs(c, dst_addr, &d_re, &d_im, &d_off, &d_cap) != 0)
        return -1;

    /* 11 = copy.clear */
    if (ctype == 11u) {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            /* cp_mask bits control lane clearing; 0xFFFF clears both lanes,
             * 0xFF00 clears upper slices/im depending on mask_mode */
            if (cp_mask == 0u || (cp_mask & 0xFFFFu) == 0xFFFFu) {
                d_re[idx] = 0;
                d_im[idx] = 0;
            } else {
                unsigned slice = idx & 7u;
                if (cp_mask & (1u << (slice * 2u)))      d_re[idx] = 0;
                if (cp_mask & (1u << (slice * 2u + 1u))) d_im[idx] = 0;
            }
        }
        return 0;
    }

    int32_t *s_re = NULL, *s_im = NULL;
    uint32_t s_off = 0, s_cap = 0;
    if (spt35_bank_ptrs(c, src_addr, &s_re, &s_im, &s_off, &s_cap) != 0)
        return -1;

    /* Snapshot source to safely handle overlapping src/dst (scat_gath builds its own snapshot) */
    int32_t *tmp_r = (int32_t *)malloc((size_t)(n ? n : 1u) * sizeof(int32_t));
    int32_t *tmp_i = (int32_t *)malloc((size_t)(n ? n : 1u) * sizeof(int32_t));
    if (!tmp_r || !tmp_i) {
        free(tmp_r); free(tmp_i);
        return -1;
    }
    if (ctype != 21u) {
        int is_trans8 = (ctype == 3u || ctype == 13u || ctype == 14u);
        uint32_t eff_blk_si = (is_trans8 && blk_si != 0u) ? blk_si : (8u * si);
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx;
            if (is_trans8) {
                uint32_t t = i >> 6;
                uint32_t in_t = i & 63u;
                uint32_t r = in_t >> 3;
                uint32_t sl = in_t & 7u;
                uint32_t base_col = (s_off >> 3) + t * eff_blk_si + r * si;
                idx = ((base_col << 3) | ((s_off + sl) & 7u)) & (s_cap - 1u);
            } else {
                idx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
            }
            int32_t vr = s_re[idx], vi = s_im[idx];
            if (pre == 1u) { /* abs_abs */
                vr = vr < 0 ? -vr : vr;
                vi = vi < 0 ? -vi : vi;
            } else if (pre == 2u) { /* abs_mag */
                vr = spt35_vmt_mag(vr, vi);
                vi = 0;
            }
            tmp_r[i] = vr;
            tmp_i[i] = vi;
        }
    }

    switch (ctype) {
    case 0u: /* simple */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_re[idx] = tmp_r[i];
            d_im[idx] = tmp_i[i];
        }
        break;

    case 1u:  /* threshold_ge */
    case 2u:  /* threshold_lt */
    case 17u: /* threshold_gt */
    case 18u: /* threshold_ge_step */
    case 19u: /* threshold_gt_step */
    case 20u: /* threshold_lt_step */ {
        int32_t thr  = (int32_t)spt35_sext(spt35_cell_read48(c, cp_mask & 0xFFFFu) & 0xFFFFFFULL, 24u);
        int32_t step = (int32_t)((cp_mask >> 16) & 0xFFFFu);
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < n; i++) {
            int32_t v = tmp_r[i];
            int hit = 0;
            if (ctype == 1u || ctype == 18u)      hit = (v >= thr);
            else if (ctype == 2u || ctype == 20u) hit = (v <  thr);
            else                                  hit = (v >  thr);

            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            if (ctype >= 18u) {
                d_re[idx] = hit ? step : 0;
                d_im[idx] = 0;
            } else {
                d_re[idx] = hit ? v : 0;
                d_im[idx] = hit ? tmp_i[i] : 0;
            }
            /* SPR 0x1012 uniformly counts rejected (!hit) elements across all
             * copy.threshold_* variants (lt, gt, ge, and *_step). */
            if (!hit) cnt++;
        }
        c->spr_rej = rst_acc ? cnt : (c->spr_rej + cnt);
        break;
    }

    case 3u:  /* transpose 8x8 */
    case 13u: /* trans_fwd_8x8 */
    case 14u: /* trans_bck_8x8 */ {
        uint32_t ntiles = n / 64u;
        uint32_t eff_blk_di = (blk_di != 0u) ? blk_di : (8u * di);
        for (uint32_t t = 0; t < ntiles; t++) {
            for (uint32_t r = 0; r < 8u; r++) {
                for (uint32_t col = 0; col < 8u; col++) {
                    uint32_t si_k = t * 64u + r * 8u + col;
                    uint32_t dst_col = (d_off >> 3) + t * eff_blk_di + col * di;
                    uint32_t idx  = ((dst_col << 3) | ((d_off + r) & 7u)) & (d_cap - 1u);
                    d_re[idx] = tmp_r[si_k];
                    d_im[idx] = tmp_i[si_k];
                }
            }
        }
        break;
    }

    case 15u: /* trans_fwd_8x4: 4 cols x 8 slices -> 8 bins x 4 interleaved ch */ {
        uint32_t ntiles = n / 32u;
        for (uint32_t t = 0; t < ntiles; t++) {
            for (uint32_t ch = 0; ch < 4u; ch++) {
                for (uint32_t s = 0; s < 8u; s++) {
                    uint32_t si_k = t * 32u + ch * 8u + s;
                    uint32_t di_k = t * 32u + s * 4u + ch;
                    uint32_t idx  = spt35_vec_addr(d_off, di_k, di) & (d_cap - 1u);
                    d_re[idx] = tmp_r[si_k];
                    d_im[idx] = tmp_i[si_k];
                }
            }
        }
        break;
    }

    case 16u: /* trans_bck_4x8: 8 bins x 4 interleaved ch -> 4 cols x 8 slices */ {
        uint32_t ntiles = n / 32u;
        for (uint32_t t = 0; t < ntiles; t++) {
            for (uint32_t s = 0; s < 8u; s++) {
                for (uint32_t ch = 0; ch < 4u; ch++) {
                    uint32_t si_k = t * 32u + s * 4u + ch;
                    uint32_t di_k = t * 32u + ch * 8u + s;
                    uint32_t idx  = spt35_vec_addr(d_off, di_k, di) & (d_cap - 1u);
                    d_re[idx] = tmp_r[si_k];
                    d_im[idx] = tmp_i[si_k];
                }
            }
        }
        break;
    }

    case 4u: /* real_pack: pack 2 real cells -> (re, im) */
        for (uint32_t i = 0; i + 1u < n; i += 2u) {
            uint32_t idx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
            d_re[idx] = tmp_r[i];
            d_im[idx] = tmp_r[i + 1u];
        }
        break;

    case 5u: /* imag_pack: pack 2 imag cells -> (re, im) */
        for (uint32_t i = 0; i + 1u < n; i += 2u) {
            uint32_t idx = spt35_vec_addr(d_off, i >> 1, di) & (d_cap - 1u);
            d_re[idx] = tmp_i[i];
            d_im[idx] = tmp_i[i + 1u];
        }
        break;

    case 6u: /* unpack: (re, im) -> 2 real cells */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx0 = spt35_vec_addr(d_off, 2u * i, di) & (d_cap - 1u);
            uint32_t idx1 = spt35_vec_addr(d_off, 2u * i + 1u, di) & (d_cap - 1u);
            d_re[idx0] = tmp_r[i]; d_im[idx0] = 0;
            d_re[idx1] = tmp_i[i]; d_im[idx1] = 0;
        }
        break;

    case 7u: /* partial_real */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_re[idx] = tmp_r[i];
            if (rst_keep) d_im[idx] = 0;
        }
        break;

    case 8u: /* partial_imag */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_im[idx] = tmp_i[i];
            if (rst_keep) d_re[idx] = 0;
        }
        break;

    case 9u: /* partial_r2i */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_im[idx] = tmp_r[i];
            if (rst_keep) d_re[idx] = 0;
        }
        break;

    case 10u: /* partial_i2r */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
            d_re[idx] = tmp_i[i];
            if (rst_keep) d_im[idx] = 0;
        }
        break;

    case 12u: /* copy.shift: shift slice position within columns */
        for (uint32_t i = 0; i < n; i++) {
            uint32_t idx = (d_off + i) & (d_cap - 1u);
            d_re[idx] = tmp_r[i];
            d_im[idx] = tmp_i[i];
        }
        break;

    case 21u: /* scat_gath: 8-cell column gather/scatter via TRAM/ORAM (im=d_src_col, re=d_dst_col) */ {
        uint32_t idx_base = (uint32_t)((int32_t)spt35_bits(in, 63, 48) + tw_adj) & 0xFFFFu;
        int32_t *i_re = NULL, *i_im = NULL;
        uint32_t i_off = 0, i_cap = 0;
        if (spt35_bank_ptrs(c, idx_base, &i_re, &i_im, &i_off, &i_cap) == 0) {
            uint32_t n_cols = n >> 3;
            int32_t *dst_cols = (int32_t *)malloc((size_t)(n_cols ? n_cols : 1u) * sizeof(int32_t));
            if (!dst_cols) { free(tmp_r); free(tmp_i); return -1; }
            int32_t cur_s = (int32_t)s_off;
            int32_t cur_d = (int32_t)d_off;
            for (uint32_t col = 0; col < n_cols; col++) {
                uint32_t tidx = (i_off + col) & (i_cap - 1u);
                cur_s += i_im[tidx] * 8;
                cur_d += i_re[tidx] * 8;
                dst_cols[col] = cur_d;
                for (uint32_t sl = 0; sl < 8u; sl++) {
                    uint32_t sidx = (uint32_t)(cur_s + (int32_t)sl) & (s_cap - 1u);
                    int32_t vr = s_re[sidx], vi = s_im[sidx];
                    if (pre == 1u) {
                        vr = vr < 0 ? -vr : vr;
                        vi = vi < 0 ? -vi : vi;
                    } else if (pre == 2u) {
                        vr = spt35_vmt_mag(vr, vi);
                        vi = 0;
                    }
                    tmp_r[col * 8u + sl] = vr;
                    tmp_i[col * 8u + sl] = vi;
                }
            }
            for (uint32_t col = 0; col < n_cols; col++) {
                for (uint32_t sl = 0; sl < 8u; sl++) {
                    uint32_t didx = (uint32_t)(dst_cols[col] + (int32_t)sl) & (d_cap - 1u);
                    d_re[didx] = tmp_r[col * 8u + sl];
                    d_im[didx] = tmp_i[col * 8u + sl];
                }
            }
            free(dst_cols);
        } else {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t sidx = spt35_vec_addr(s_off, i, si) & (s_cap - 1u);
                uint32_t didx = spt35_vec_addr(d_off, i, di) & (d_cap - 1u);
                d_re[didx] = s_re[sidx];
                d_im[didx] = s_im[sidx];
            }
        }
        break;
    }

    default:
        free(tmp_r); free(tmp_i);
        return -1;
    }

    free(tmp_r);
    free(tmp_i);
    return 0;
}

/* ---- PDMA (opcode 0x28) ---- */

static inline uint32_t beat_sys_addr(uint32_t base, uint32_t b,
                                     uint32_t cont, uint32_t skip) {
    uint32_t blk = b / cont;
    uint32_t rem = b % cont;
    return base + (blk * (cont + skip) + rem) * 8u;
}

/* OPRAM skip/continuous counts 8-cell OPRAM columns (S32R41 RM PDMA). */
static inline uint32_t pdma_or_cell_idx(uint32_t base, uint32_t lin_cell,
                                        uint32_t cont, uint32_t skip) {
    if (skip == 0u)
        return base + lin_cell;
    uint32_t col = lin_cell >> 3;
    uint32_t sl  = lin_cell & 7u;
    uint32_t blk = col / cont;
    uint32_t rem = col % cont;
    return base + ((blk * (cont + skip) + rem) << 3) + sl;
}

int spt35_exec_pdma(spt35_core *c, const spt35_insn *in,
                    int32_t or_adj, int32_t sys_adj) {
    unsigned ind      = (unsigned)spt35_bits(in, 121, 121);
    unsigned se       = (unsigned)spt35_bits(in, 120, 120);
    unsigned pack     = (unsigned)spt35_bits(in, 119, 114);
    unsigned dir      = (unsigned)spt35_bits(in, 113, 113); /* 0=sys2or, 1=or2sys */
    uint32_t vec      = (uint32_t)spt35_bits(in, 111, 96);
    uint32_t sys_raw  = (uint32_t)spt35_bits(in, 95, 64);
    uint32_t or_raw   = (uint32_t)spt35_bits(in, 63, 48);
    uint32_t or_skip  = (uint32_t)spt35_bits(in, 47, 36);
    uint32_t or_cont  = (uint32_t)spt35_bits(in, 35, 24);
    uint32_t sys_skip = (uint32_t)spt35_bits(in, 23, 12);
    uint32_t sys_cont = (uint32_t)spt35_bits(in, 11, 0);

    if (or_cont  == 0u) or_cont  = 1u;
    if (sys_cont == 0u) sys_cont = 1u;

    uint32_t or_base, sys_base;
    if (ind) {
        uint64_t wv = c->wr[or_raw & 0x3Fu];
        or_base  = (uint32_t)(wv & 0xFFFFu);
        uint32_t off24 = (uint32_t)((wv >> 24) & 0xFFFFFFu);
        /* If sys_raw holds a full 32-bit base (e.g. RSDK_SPT_CUBE_BASE_ADDR),
         * add the 24-bit byte offset; if top byte is non-zero with low 24 bits zero,
         * (sys_raw + off24) == (sys_raw | off24). */
        sys_base = sys_raw + off24;
    } else {
        or_base  = or_raw;
        sys_base = sys_raw;
    }
    or_base  = (uint32_t)((int32_t)or_base + or_adj) & 0xFFFFu;
    sys_base = (uint32_t)((int32_t)sys_base + sys_adj);

    int32_t *o_re = NULL, *o_im = NULL;
    uint32_t o_off = 0, o_cap = 0;
    if (spt35_bank_ptrs(c, or_base, &o_re, &o_im, &o_off, &o_cap) != 0)
        return -1;

    int be = c->sysram_be;
    uint8_t beat[8];
    uint64_t xfer_bytes = 0;

    if (dir == 0u) {
        /* SYSRAM -> OPRAM: `vec` is number of 8-byte SRAM beats */
        uint32_t n_beats = vec;
        if (pack == 25u) { /* CP16_FMTC: 3 x 8B beats (24 B) -> 16 complex cells */
            uint32_t n_groups = n_beats / 3u;
            uint8_t grp[24];
            for (uint32_t g = 0; g < n_groups; g++) {
                for (uint32_t j = 0; j < 3u; j++) {
                    uint32_t saddr = beat_sys_addr(sys_base, g * 3u + j, sys_cont, sys_skip);
                    if (spt35_sys_read(c, saddr, grp + j * 8u, 8u) != 0)
                        return -1;
                    xfer_bytes += 8u;
                }
                int32_t r16[16], i16[16];
                spt35_cp16_fmtc_decode(grp, r16, i16);
                for (uint32_t k = 0; k < 16u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, g * 16u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = r16[k];
                    o_im[idx] = i16[k];
                }
            }
        } else {
        for (uint32_t b = 0; b < n_beats; b++) {
            uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
            if (spt35_sys_read(c, saddr, beat, 8u) != 0)
                return -1;
            xfer_bytes += 8u;

            if (pack == 0u) { /* .16cmplx: 2 complex per 8B beat */
                for (uint32_t k = 0; k < 2u; k++) {
                    uint16_t im_u = rd16_mode(beat + k * 4u, be);
                    uint16_t re_u = rd16_mode(beat + k * 4u + 2u, be);
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 2u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_im[idx] = se ? (int32_t)(int16_t)im_u : (int32_t)im_u;
                    o_re[idx] = se ? (int32_t)(int16_t)re_u : (int32_t)re_u;
                }
            } else if (pack == 5u) { /* .16swap: 2 swapped pairs (re, im) */
                for (uint32_t k = 0; k < 2u; k++) {
                    uint16_t re_u = rd16_mode(beat + k * 4u, be);
                    uint16_t im_u = rd16_mode(beat + k * 4u + 2u, be);
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 2u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = se ? (int32_t)(int16_t)re_u : (int32_t)re_u;
                    o_im[idx] = se ? (int32_t)(int16_t)im_u : (int32_t)im_u;
                }
            } else if (pack == 3u) { /* .16real: 4 real int16 per 8B beat */
                for (uint32_t k = 0; k < 4u; k++) {
                    uint16_t v = rd16_mode(beat + k * 2u, be);
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 4u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = se ? (int32_t)(int16_t)v : (int32_t)v;
                    o_im[idx] = 0;
                }
            } else if (pack == 2u) { /* .24real: 2 32-bit real per 8B beat */
                for (uint32_t k = 0; k < 2u; k++) {
                    uint32_t v = rd32_mode(beat + k * 4u, be);
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 2u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = se ? (int32_t)spt35_sext(v & 0xFFFFFFu, 24u)
                                   : (int32_t)(v & 0xFFFFFFu);
                    o_im[idx] = 0;
                }
            } else if (pack == 1u) { /* .24cmplx: 1 complex (im32, re32) per 8B beat */
                uint32_t idx = pdma_or_cell_idx(o_off, b, or_cont, or_skip) & (o_cap - 1u);
                uint32_t im_u = rd32_mode(beat, be);
                uint32_t re_u = rd32_mode(beat + 4u, be);
                o_im[idx] = se ? (int32_t)spt35_sext(im_u & 0xFFFFFFu, 24u) : (int32_t)(im_u & 0xFFFFFFu);
                o_re[idx] = se ? (int32_t)spt35_sext(re_u & 0xFFFFFFu, 24u) : (int32_t)(re_u & 0xFFFFFFu);
            } else if (pack == 16u || pack == 17u) { /* CP4D / CP4Q: 4 complex 24b per 8B beat */
                uint64_t w = ((uint64_t)rd32_mode(beat, be) << 32) | (uint64_t)rd32_mode(beat + 4u, be);
                unsigned sh = (unsigned)((w >> 56) & 0x1Fu);
                int64_t scale = (int64_t)(1ULL << sh);
                for (uint32_t k = 0; k < 4u; k++) {
                    int32_t im_m = (int32_t)spt35_sext((w >> (k * 14u + 7u)) & 0x7Fu, 7u);
                    int32_t re_m = (int32_t)spt35_sext((w >> (k * 14u)) & 0x7Fu, 7u);
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 4u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = spt35_sat24((int64_t)re_m * scale);
                    o_im[idx] = spt35_sat24((int64_t)im_m * scale);
                }
            } else if (pack == 19u || pack == 24u) { /* CP4Q_FMTB / CP16_FMTB */
                int32_t r8[8], i8[8];
                spt35_cp4q_fmtb_decode(beat, fmtb_get(c, saddr), r8, i8);
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 8u + k, or_cont, or_skip) & (o_cap - 1u);
                    o_re[idx] = r8[k];
                    o_im[idx] = i8[k];
                }
            } else {
                return -2; /* unsupported pack */
            }
        }
        }
    } else {
        /* OPRAM -> SYSRAM: `vec` is number of OPRAM cells */
        uint32_t n_cells = vec;
        if (pack == 0u || pack == 5u) { /* .16cmplx / .16swap: 2 cells per 8B beat */
            uint32_t n_beats = (n_cells + 1u) >> 1;
            for (uint32_t b = 0; b < n_beats; b++) {
                for (uint32_t k = 0; k < 2u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 2u + k, or_cont, or_skip) & (o_cap - 1u);
                    int32_t rv = o_re[idx], iv = o_im[idx];
                    uint16_t re_u, im_u;
                    if (se) {
                        if (rv >  32767) rv =  32767;
                        if (rv < -32768) rv = -32768;
                        if (iv >  32767) iv =  32767;
                        if (iv < -32768) iv = -32768;
                    }
                    re_u = (uint16_t)(rv & 0xFFFF);
                    im_u = (uint16_t)(iv & 0xFFFF);
                    if (pack == 0u) {
                        wr16_mode(beat + k * 4u,      im_u, be);
                        wr16_mode(beat + k * 4u + 2u, re_u, be);
                    } else {
                        wr16_mode(beat + k * 4u,      re_u, be);
                        wr16_mode(beat + k * 4u + 2u, im_u, be);
                    }
                }
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                xfer_bytes += 8u;
            }
        } else if (pack == 3u) { /* .16real: 4 cells per 8B beat */
            uint32_t n_beats = (n_cells + 3u) >> 2;
            for (uint32_t b = 0; b < n_beats; b++) {
                for (uint32_t k = 0; k < 4u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 4u + k, or_cont, or_skip) & (o_cap - 1u);
                    uint16_t v = (uint16_t)(o_re[idx] & 0xFFFF);
                    wr16_mode(beat + k * 2u, v, be);
                }
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                xfer_bytes += 8u;
            }
        } else if (pack == 2u) { /* .24real: 2 cells per 8B beat */
            uint32_t n_beats = (n_cells + 1u) >> 1;
            for (uint32_t b = 0; b < n_beats; b++) {
                for (uint32_t k = 0; k < 2u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 2u + k, or_cont, or_skip) & (o_cap - 1u);
                    uint32_t v = se ? (uint32_t)o_re[idx] : ((uint32_t)o_re[idx] & 0xFFFFFFu);
                    wr32_mode(beat + k * 4u, v, be);
                }
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                xfer_bytes += 8u;
            }
        } else if (pack == 1u) { /* .24cmplx: 1 cell per 8B beat */
            for (uint32_t b = 0; b < n_cells; b++) {
                uint32_t idx = pdma_or_cell_idx(o_off, b, or_cont, or_skip) & (o_cap - 1u);
                wr32_mode(beat,      (uint32_t)o_im[idx], be);
                wr32_mode(beat + 4u, (uint32_t)o_re[idx], be);
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                xfer_bytes += 8u;
            }
        } else if (pack == 16u || pack == 17u) { /* CP4D / CP4Q: 4 complex 24b -> 1 8B beat */
            uint32_t n_beats = (n_cells + 3u) >> 2;
            for (uint32_t b = 0; b < n_beats; b++) {
                int32_t r4[4], i4[4];
                int32_t peak = 0;
                for (uint32_t k = 0; k < 4u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 4u + k, or_cont, or_skip) & (o_cap - 1u);
                    r4[k] = o_re[idx];
                    i4[k] = o_im[idx];
                    int32_t ar = r4[k] < 0 ? -r4[k] : r4[k];
                    int32_t ai = i4[k] < 0 ? -i4[k] : i4[k];
                    if (ar > peak) peak = ar;
                    if (ai > peak) peak = ai;
                }
                unsigned sh = 0u;
                while (sh < 18u && ((peak + (sh ? (1 << (sh - 1u)) : 0)) >> sh) > 63) sh++;
                uint64_t w = ((uint64_t)sh) << 56;
                for (uint32_t k = 0; k < 4u; k++) {
                    int64_t rm = sh ? spt35_rha0(r4[k], sh) : r4[k];
                    int64_t im = sh ? spt35_rha0(i4[k], sh) : i4[k];
                    if (rm >  63) rm =  63;
                    if (rm < -64) rm = -64;
                    if (im >  63) im =  63;
                    if (im < -64) im = -64;
                    w |= (((uint64_t)(rm & 0x7F)) << (k * 14u));
                    w |= (((uint64_t)(im & 0x7F)) << (k * 14u + 7u));
                }
                wr32_mode(beat,      (uint32_t)(w >> 32), be);
                wr32_mode(beat + 4u, (uint32_t)(w & 0xFFFFFFFFu), be);
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                xfer_bytes += 8u;
            }
        } else if (pack == 19u || pack == 24u) { /* CP4Q_FMTB / CP16_FMTB */
            uint32_t n_beats = n_cells >> 3;
            for (uint32_t b = 0; b < n_beats; b++) {
                int32_t r8[8], i8[8];
                for (uint32_t k = 0; k < 8u; k++) {
                    uint32_t idx = pdma_or_cell_idx(o_off, b * 8u + k, or_cont, or_skip) & (o_cap - 1u);
                    r8[k] = o_re[idx];
                    i8[k] = o_im[idx];
                }
                uint8_t exp = 0;
                spt35_cp4q_fmtb_encode(r8, i8, beat, &exp);
                uint32_t saddr = beat_sys_addr(sys_base, b, sys_cont, sys_skip);
                if (spt35_sys_write(c, saddr, beat, 8u) != 0)
                    return -1;
                fmtb_set(c, saddr, exp);
                xfer_bytes += 8u;
            }
        } else if (pack == 25u) { /* CP16_FMTC: 16 complex cells -> 3 x 8B beats (24 B) */
            uint32_t n_groups = (n_cells + 15u) >> 4;
            uint8_t grp[24];
            for (uint32_t g = 0; g < n_groups; g++) {
                int32_t r16[16], i16[16];
                for (uint32_t k = 0; k < 16u; k++) {
                    if (g * 16u + k < n_cells) {
                        uint32_t idx = pdma_or_cell_idx(o_off, g * 16u + k, or_cont, or_skip) & (o_cap - 1u);
                        r16[k] = o_re[idx];
                        i16[k] = o_im[idx];
                    } else {
                        r16[k] = 0;
                        i16[k] = 0;
                    }
                }
                spt35_cp16_fmtc_encode(r16, i16, grp);
                for (uint32_t j = 0; j < 3u; j++) {
                    uint32_t saddr = beat_sys_addr(sys_base, g * 3u + j, sys_cont, sys_skip);
                    if (spt35_sys_write(c, saddr, grp + j * 8u, 8u) != 0)
                        return -1;
                    xfer_bytes += 8u;
                }
            }
        } else {
            return -2;
        }
    }

    c->stats.pdma_transfers++;
    c->stats.pdma_bytes += xfer_bytes;
    return 0;
}
