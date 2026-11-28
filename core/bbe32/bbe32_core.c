/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * ConnX BBE32EP + BBX C11 execution core: sparse paged memory / S32rBus adapter,
 * direct-mapped FLIX bundle cache, atomic FLIX transaction commit, debug hooks,
 * watchpoints, snapshots, and public state accessors.
 */

#include "bbe32_priv.h"
#include "bbe32_disasm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- */
/* Sparse 4 KiB RAM pages                                                    */
/* ------------------------------------------------------------------------- */

static bbe32_page *find_page(const bbe32_core *c, uint32_t page_no) {
    uint32_t b = (page_no * 2654435761u) & (BBE32_PAGE_BUCKETS - 1u);
    for (bbe32_page *p = c->pages[b]; p; p = p->next) {
        if (p->page_no == page_no)
            return p;
    }
    return NULL;
}

static bbe32_page *get_or_create_page(bbe32_core *c, uint32_t page_no) {
    uint32_t b = (page_no * 2654435761u) & (BBE32_PAGE_BUCKETS - 1u);
    for (bbe32_page *p = c->pages[b]; p; p = p->next) {
        if (p->page_no == page_no)
            return p;
    }
    bbe32_page *p = (bbe32_page *)calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    p->page_no = page_no;
    p->next = c->pages[b];
    c->pages[b] = p;
    c->page_cnt++;
    return p;
}

static void free_all_pages(bbe32_core *c) {
    for (size_t i = 0; i < BBE32_PAGE_BUCKETS; i++) {
        bbe32_page *p = c->pages[i];
        while (p) {
            bbe32_page *nx = p->next;
            free(p);
            p = nx;
        }
        c->pages[i] = NULL;
    }
    c->page_cnt = 0;
}

/* ------------------------------------------------------------------------- */
/* Lifecycle & reset                                                         */
/* ------------------------------------------------------------------------- */

static void init_default_state(bbe32_core *c) {
    c->windowbase  = 0;
    c->windowstart = 1;
    c->ps          = 0x00040000u; /* WOE = 1 (bit 18) */
    c->sregs[BBE32_SR_CPENABLE] = 0x7u;
    c->sregs[BBE32_SR_VECBASE]  = 0x24140800u;
    c->cache_gen   = 1u;
}

bbe32_core *bbe32_new(const s32r_bus *bus) {
    if (bbe32_decode_init() != 0)
        return NULL;
    bbe32_core *c = (bbe32_core *)calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    if (bus && bus->read && bus->write) {
        c->bus = *bus;
        c->has_bus = 1;
    }
    init_default_state(c);
    return c;
}

void bbe32_free(bbe32_core *c) {
    if (!c)
        return;
    free_all_pages(c);
    free(c->oram);
    free(c->wregs);
    free(c->crlu);
    free(c);
}

void bbe32_reset(bbe32_core *c, uint32_t entry_pc) {
    if (!c)
        return;
    c->pc = entry_pc;
    c->trap_pc = 0;
    c->trap_kind = BBE32_TRAP_NONE;
    c->trap_info[0] = '\0';
    c->steps = 0;
    c->ccount = 0;
    memset(c->ar, 0, sizeof(c->ar));
    c->windowbase = 0;
    c->windowstart = 1;
    c->ps = 0x00040000u;
    c->lbeg = c->lend = c->lcount = 0;
    c->sar = c->cbegin = c->cend = 0;
    c->br = 0;
    memset(c->v, 0, sizeof(c->v));
    memset(c->vb, 0, sizeof(c->vb));
    memset(c->s, 0, sizeof(c->s));
    memset(c->u, 0, sizeof(c->u));
    memset(c->u_off, 0, sizeof(c->u_off));
    memset(c->wv, 0, sizeof(c->wv));
    memset(c->lvec, 0, sizeof(c->lvec));
    memset(c->wwv, 0, sizeof(c->wwv));
    memset(c->wl, 0, sizeof(c->wl));
    memset(c->wl_off, 0, sizeof(c->wl_off));
    memset(c->bbx_state, 0, sizeof(c->bbx_state));
    memset(c->bbx_state0, 0, sizeof(c->bbx_state0));
    c->bbx_selects[0] = c->bbx_selects[1] = 0;
    c->bbx_opbr0 = c->bbx_opbr1 = c->bbx_opbw0 = 0;
    c->bbx_ur_fft_states = c->bbx_ur_opreg = 0;
    c->fcr = c->fsr = c->scf = 0;
    memset(c->sregs, 0, sizeof(c->sregs));
    c->sregs[BBE32_SR_CPENABLE] = 0x7u;
    c->sregs[BBE32_SR_VECBASE]  = 0x24140800u;
    memset(&c->stats, 0, sizeof(c->stats));
    bbe32_invalidate(c);
}

void bbe32_set_strict_mem(bbe32_core *c, int strict) {
    if (c)
        c->strict_mem = strict ? 1 : 0;
}

/* ------------------------------------------------------------------------- */
/* Memory subsystem + watchpoints + bloom-filtered decode cache invalidation */
/* ------------------------------------------------------------------------- */

int bbe32_map_ram(bbe32_core *c, uint32_t base, uint32_t size, uint8_t *host) {
    if (!c || size == 0)
        return 0;
    if (host) {
        if (c->ram_map_cnt >= BBE32_MAX_RAM_MAPS)
            return -1;
        c->ram_maps[c->ram_map_cnt++] = (bbe32_ram_map){ base, size, host };
        bbe32_invalidate(c);
        return 0;
    }
    if (c->has_bus)
        return 0;
    uint32_t first_pg = base >> BBE32_PAGE_SHIFT;
    uint32_t last_pg  = (uint32_t)(((uint64_t)base + size - 1u) >> BBE32_PAGE_SHIFT);
    for (uint32_t pg = first_pg; pg <= last_pg; pg++) {
        if (!get_or_create_page(c, pg))
            return -1;
        if (pg == 0xFFFFFu)
            break;
    }
    return 0;
}

void bbe32_clear_ram_maps(bbe32_core *c) {
    if (!c)
        return;
    c->ram_map_cnt = 0;
    bbe32_invalidate(c);
}

void bbe32_invalidate(bbe32_core *c) {
    if (!c)
        return;
    c->cache_gen++;
    if (c->cache_gen == 0) {
        memset(c->cache, 0, sizeof(c->cache));
        c->cache_gen = 1u;
    }
    c->cache_page_bloom = 0;
}

static void maybe_invalidate_range(bbe32_core *c, uint32_t addr, size_t len) {
    if (c->cache_page_bloom == 0 || len == 0)
        return;
    uint32_t first_pg = addr >> BBE32_PAGE_SHIFT;
    uint32_t last_pg  = (uint32_t)(((uint64_t)addr + len - 1u) >> BBE32_PAGE_SHIFT);
    for (uint32_t pg = first_pg; pg <= last_pg; pg++) {
        if ((c->cache_page_bloom >> (pg & 63u)) & 1ull) {
            bbe32_invalidate(c);
            return;
        }
        if (pg == 0xFFFFFu)
            break;
    }
}

int bbe32_mem_read(bbe32_core *c, uint32_t addr, uint8_t *dst, size_t len) {
    if (!c || !dst || len == 0)
        return 0;

    /* 1. Fast path: host-mapped RAM region */
    for (size_t i = 0; i < c->ram_map_cnt; i++) {
        const bbe32_ram_map *m = &c->ram_maps[i];
        uint64_t off = (uint64_t)addr - (uint64_t)m->base;
        if (addr >= m->base && off + len <= m->size) {
            memcpy(dst, m->host + off, len);
            return 0;
        }
    }

    /* 2. External coherent S32rBus */
    if (c->has_bus) {
        return c->bus.read(c->bus.opaque, addr, dst, len);
    }

    /* 3. Internal sparse 4 KiB pages */
    size_t pos = 0;
    uint32_t cur = addr;
    while (pos < len) {
        uint32_t pg  = cur >> BBE32_PAGE_SHIFT;
        uint32_t off = cur & BBE32_PAGE_MASK;
        size_t chunk = len - pos;
        if (chunk > BBE32_PAGE_SIZE - off)
            chunk = BBE32_PAGE_SIZE - off;
        bbe32_page *p = find_page(c, pg);
        if (!p) {
            if (c->strict_mem)
                return -1;
            memset(dst + pos, 0, chunk);
        } else {
            memcpy(dst + pos, p->data + off, chunk);
        }
        pos += chunk;
        cur += (uint32_t)chunk;
    }
    return 0;
}

int bbe32_mem_read_checked(bbe32_core *c, uint32_t addr, uint8_t *dst, size_t len) {
    int rc = bbe32_mem_read(c, addr, dst, len);
    if (rc != 0) {
        c->trap_pc = c->pc;
        c->trap_kind = BBE32_TRAP_MEM;
        snprintf(c->trap_info, sizeof(c->trap_info), "Unmapped read @ 0x%08X (%zu B)", addr, len);
    }
    return rc;
}

static void fire_watchpoints(bbe32_core *c, uint32_t addr, size_t len) {
    if (c->watch_cnt == 0 || len == 0)
        return;
    uint64_t a0 = addr;
    uint64_t a1 = (uint64_t)addr + len - 1u;
    for (size_t i = 0; i < c->watch_cnt; i++) {
        if (a1 >= c->watches[i].lo && a0 <= c->watches[i].hi) {
            c->watches[i].fn(c, c->watches[i].opaque, addr, len);
        }
    }
}

int bbe32_mem_write(bbe32_core *c, uint32_t addr, const uint8_t *src, size_t len) {
    if (!c || !src || len == 0)
        return 0;

    maybe_invalidate_range(c, addr, len);

    /* 1. Fast path: host-mapped RAM region */
    for (size_t i = 0; i < c->ram_map_cnt; i++) {
        const bbe32_ram_map *m = &c->ram_maps[i];
        uint64_t off = (uint64_t)addr - (uint64_t)m->base;
        if (addr >= m->base && off + len <= m->size) {
            memcpy(m->host + off, src, len);
            fire_watchpoints(c, addr, len);
            return 0;
        }
    }

    /* 2. External coherent S32rBus */
    if (c->has_bus) {
        int rc = c->bus.write(c->bus.opaque, addr, src, len);
        if (rc == 0)
            fire_watchpoints(c, addr, len);
        return rc;
    }

    /* 3. Internal sparse 4 KiB pages */
    size_t pos = 0;
    uint32_t cur = addr;
    while (pos < len) {
        uint32_t pg  = cur >> BBE32_PAGE_SHIFT;
        uint32_t off = cur & BBE32_PAGE_MASK;
        size_t chunk = len - pos;
        if (chunk > BBE32_PAGE_SIZE - off)
            chunk = BBE32_PAGE_SIZE - off;
        bbe32_page *p = find_page(c, pg);
        if (!p) {
            if (c->strict_mem)
                return -1;
            p = get_or_create_page(c, pg);
            if (!p)
                return -1;
        }
        memcpy(p->data + off, src + pos, chunk);
        pos += chunk;
        cur += (uint32_t)chunk;
    }
    fire_watchpoints(c, addr, len);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* System register unified read/write                                        */
/* ------------------------------------------------------------------------- */

uint32_t bbe32_sysreg_read_id(const bbe32_core *c, uint8_t sr_id) {
    switch (sr_id) {
    case BBE32_SR_SAR:            return c->sar;
    case BBE32_SR_LBEG:           return c->lbeg;
    case BBE32_SR_LEND:           return c->lend;
    case BBE32_SR_LCOUNT:         return c->lcount;
    case BBE32_SR_CCOUNT:         return c->ccount;
    case BBE32_SR_PS:             return c->ps;
    case BBE32_SR_BR:             return c->br;
    case BBE32_SR_WINDOWBASE:     return c->windowbase;
    case BBE32_SR_WINDOWSTART:    return c->windowstart;
    case BBE32_SR_CBEGIN:         return c->cbegin;
    case BBE32_SR_CEND:           return c->cend;
    case BBE32_SR_FCR:            return c->fcr;
    case BBE32_SR_FSR:            return c->fsr;
    case BBE32_SR_BBX_FFT_STATES: return c->bbx_ur_fft_states;
    case BBE32_SR_BBX_OPREG:      return c->bbx_ur_opreg;
    default:
        return (sr_id < BBE32_MAX_SREGS) ? c->sregs[sr_id] : 0u;
    }
}

void bbe32_sysreg_write_tx(bbe32_tx *tx, uint8_t sr_id, uint32_t val) {
    if (sr_id == BBE32_SR_BR) {
        tx->h.has_br_full = 1;
        tx->h.br_full_val = (uint16_t)(val & 0xFFFFu);
        return;
    }
    uint8_t n = tx->h.n_sreg++;
    tx->sreg_id[n] = sr_id;
    tx->sreg_val[n] = val;
}

static void apply_sysreg_write(bbe32_core *c, uint8_t sr_id, uint32_t val) {
    switch (sr_id) {
    case BBE32_SR_SAR:            c->sar = val & 0x3Fu; break;
    case BBE32_SR_LBEG:           c->lbeg = val; break;
    case BBE32_SR_LEND:           c->lend = val; break;
    case BBE32_SR_LCOUNT:         c->lcount = val; break;
    case BBE32_SR_CCOUNT:         c->ccount = val; break;
    case BBE32_SR_PS:             c->ps = val; break;
    case BBE32_SR_BR:             c->br = (uint16_t)(val & 0xFFFFu); break;
    case BBE32_SR_WINDOWBASE:     c->windowbase = val & (BBE32_NUM_PHYS_WINDOWS - 1u); break;
    case BBE32_SR_WINDOWSTART:    c->windowstart = val; break;
    case BBE32_SR_CBEGIN:         c->cbegin = val; break;
    case BBE32_SR_CEND:           c->cend = val; break;
    case BBE32_SR_FCR:            c->fcr = val; break;
    case BBE32_SR_FSR:            c->fsr = val; break;
    case BBE32_SR_BBX_FFT_STATES: c->bbx_ur_fft_states = val; break;
    case BBE32_SR_BBX_OPREG:      c->bbx_ur_opreg = val; break;
    default:
        if (sr_id < BBE32_MAX_SREGS)
            c->sregs[sr_id] = val;
        break;
    }
}

/* ------------------------------------------------------------------------- */
/* BBX sparse ORAM / W-reg / CRLU / SPT queue helpers                        */
/* ------------------------------------------------------------------------- */

void bbe32_oram_read(const bbe32_core *c, int32_t bank, int32_t col, uint8_t *dst, size_t len) {
    if (!dst || len == 0)
        return;
    if (len > 64)
        len = 64;
    if (c) {
        for (size_t i = 0; i < c->oram_len; i++) {
            if (c->oram[i].bank == bank && c->oram[i].col == col) {
                memcpy(dst, c->oram[i].data, len);
                return;
            }
        }
    }
    memset(dst, 0, len);
}

void bbe32_oram_write(bbe32_core *c, int32_t bank, int32_t col, const uint8_t *src, size_t len) {
    if (!c || !src || len == 0)
        return;
    if (len > 64)
        len = 64;
    for (size_t i = 0; i < c->oram_len; i++) {
        if (c->oram[i].bank == bank && c->oram[i].col == col) {
            memcpy(c->oram[i].data, src, len);
            return;
        }
    }
    if (c->oram_len == c->oram_cap) {
        size_t ncap = c->oram_cap ? c->oram_cap * 2u : 64u;
        bbe32_oram_entry *ne = (bbe32_oram_entry *)realloc(c->oram, ncap * sizeof(*ne));
        if (!ne)
            return;
        c->oram = ne;
        c->oram_cap = ncap;
    }
    bbe32_oram_entry *e = &c->oram[c->oram_len++];
    memset(e, 0, sizeof(*e));
    e->bank = bank;
    e->col  = col;
    memcpy(e->data, src, len);
}

void bbe32_wreg_read(const bbe32_core *c, int32_t idx, int32_t dst[16]) {
    if (!dst)
        return;
    if (c) {
        for (size_t i = 0; i < c->wregs_len; i++) {
            if (c->wregs[i].idx == idx) {
                memcpy(dst, c->wregs[i].lanes, 16 * sizeof(int32_t));
                return;
            }
        }
    }
    memset(dst, 0, 16 * sizeof(int32_t));
}

void bbe32_wreg_write(bbe32_core *c, int32_t idx, const int32_t src[16]) {
    if (!c || !src)
        return;
    for (size_t i = 0; i < c->wregs_len; i++) {
        if (c->wregs[i].idx == idx) {
            memcpy(c->wregs[i].lanes, src, 16 * sizeof(int32_t));
            return;
        }
    }
    if (c->wregs_len == c->wregs_cap) {
        size_t ncap = c->wregs_cap ? c->wregs_cap * 2u : 16u;
        bbe32_wreg_entry *ne = (bbe32_wreg_entry *)realloc(c->wregs, ncap * sizeof(*ne));
        if (!ne)
            return;
        c->wregs = ne;
        c->wregs_cap = ncap;
    }
    bbe32_wreg_entry *e = &c->wregs[c->wregs_len++];
    e->idx = idx;
    memcpy(e->lanes, src, 16 * sizeof(int32_t));
}

int bbe32_wreg_has(const bbe32_core *c, int32_t idx) {
    if (!c)
        return 0;
    for (size_t i = 0; i < c->wregs_len; i++) {
        if (c->wregs[i].idx == idx)
            return 1;
    }
    return 0;
}

size_t bbe32_wreg_count(const bbe32_core *c) {
    return c ? c->wregs_len : 0u;
}

int bbe32_wreg_entry_at(const bbe32_core *c, size_t pos, int32_t *idx, int32_t dst[16]) {
    if (!c || pos >= c->wregs_len)
        return -1;
    if (idx)
        *idx = c->wregs[pos].idx;
    if (dst)
        memcpy(dst, c->wregs[pos].lanes, 16 * sizeof(int32_t));
    return 0;
}

int bbe32_wreg_del(bbe32_core *c, int32_t idx) {
    if (!c)
        return -1;
    for (size_t i = 0; i < c->wregs_len; i++) {
        if (c->wregs[i].idx == idx) {
            if (i + 1u < c->wregs_len)
                memmove(&c->wregs[i], &c->wregs[i + 1u],
                        (c->wregs_len - i - 1u) * sizeof(bbe32_wreg_entry));
            c->wregs_len--;
            return 0;
        }
    }
    return -1;
}

void bbe32_wreg_clear(bbe32_core *c) {
    if (c)
        c->wregs_len = 0;
}

uint32_t bbe32_crlu_read(const bbe32_core *c, uint32_t reg_id) {
    if (!c)
        return 0;
    for (size_t i = 0; i < c->crlu_len; i++) {
        if (c->crlu[i].reg_id == reg_id)
            return c->crlu[i].val;
    }
    return 0;
}

void bbe32_crlu_write(bbe32_core *c, uint32_t reg_id, uint32_t val) {
    if (!c)
        return;
    for (size_t i = 0; i < c->crlu_len; i++) {
        if (c->crlu[i].reg_id == reg_id) {
            c->crlu[i].val = val;
            return;
        }
    }
    if (c->crlu_len == c->crlu_cap) {
        size_t ncap = c->crlu_cap ? c->crlu_cap * 2u : 16u;
        bbe32_crlu_entry *ne = (bbe32_crlu_entry *)realloc(c->crlu, ncap * sizeof(*ne));
        if (!ne)
            return;
        c->crlu = ne;
        c->crlu_cap = ncap;
    }
    c->crlu[c->crlu_len++] = (bbe32_crlu_entry){ reg_id, val };
}

int bbe32_crlu_has(const bbe32_core *c, uint32_t reg_id) {
    if (!c)
        return 0;
    for (size_t i = 0; i < c->crlu_len; i++) {
        if (c->crlu[i].reg_id == reg_id)
            return 1;
    }
    return 0;
}

size_t bbe32_crlu_count(const bbe32_core *c) {
    return c ? c->crlu_len : 0u;
}

int bbe32_crlu_entry_at(const bbe32_core *c, size_t pos, uint32_t *reg_id, uint32_t *val) {
    if (!c || pos >= c->crlu_len)
        return -1;
    if (reg_id)
        *reg_id = c->crlu[pos].reg_id;
    if (val)
        *val = c->crlu[pos].val;
    return 0;
}

int bbe32_crlu_del(bbe32_core *c, uint32_t reg_id) {
    if (!c)
        return -1;
    for (size_t i = 0; i < c->crlu_len; i++) {
        if (c->crlu[i].reg_id == reg_id) {
            if (i + 1u < c->crlu_len)
                memmove(&c->crlu[i], &c->crlu[i + 1u],
                        (c->crlu_len - i - 1u) * sizeof(bbe32_crlu_entry));
            c->crlu_len--;
            return 0;
        }
    }
    return -1;
}

void bbe32_crlu_clear(bbe32_core *c) {
    if (c)
        c->crlu_len = 0;
}

int bbe32_spt_cmd_push(bbe32_core *c, const uint8_t cmd16[16]) {
    if (!c || !cmd16 || c->spt_cmd_count >= BBE32_QUEUE_CAP)
        return -1;
    uint32_t tail = (c->spt_cmd_head + c->spt_cmd_count) % BBE32_QUEUE_CAP;
    memcpy(c->spt_cmd_q[tail], cmd16, 16);
    c->spt_cmd_count++;
    return 0;
}

size_t bbe32_spt_cmd_count(const bbe32_core *c) {
    return c ? c->spt_cmd_count : 0;
}

int bbe32_spt_resp_pop(bbe32_core *c, uint32_t *out) {
    if (!c || c->spt_resp_count == 0)
        return -1;
    if (out)
        *out = c->spt_resp_q[c->spt_resp_head];
    c->spt_resp_head = (c->spt_resp_head + 1u) % BBE32_QUEUE_CAP;
    c->spt_resp_count--;
    return 0;
}

size_t bbe32_spt_resp_count(const bbe32_core *c) {
    return c ? c->spt_resp_count : 0;
}

/* ------------------------------------------------------------------------- */
/* Atomic FLIX bundle commit                                                 */
/* ------------------------------------------------------------------------- */

static int tx_commit(bbe32_core *c, const bbe32_tx *tx, uint32_t fallthrough_pc) {
    const bbe32_tx_hdr *h = &tx->h;

    /* 1. Logical AR writes (pre-rotation windowbase), then physical AR writes */
    for (uint8_t i = 0; i < h->n_ar; i++) {
        c->ar[(c->windowbase * 4u + tx->ar_idx[i]) & (BBE32_NUM_PHYS_AR - 1u)] = tx->ar_val[i];
    }
    for (uint8_t i = 0; i < h->n_ar_phys; i++) {
        c->ar[tx->ar_phys_idx[i] & (BBE32_NUM_PHYS_AR - 1u)] = tx->ar_phys_val[i];
    }

    /* 2. Vector, scalar-VFPU lane-0, vbool, vsa, valign, accumulators, BBX regs */
    for (uint8_t i = 0; i < h->n_v; i++) {
        memcpy(c->v[tx->v_idx[i]], tx->v_val[i], 32);
    }
    for (uint8_t i = 0; i < h->n_v_lane0; i++) {
        /* ConnX BBE32EP scalar VFPU / 32-bit lane-0 writes zero upper lanes [4..31] */
        uint8_t *dst = c->v[tx->v_lane0_idx[i]];
        memset(dst + 4, 0, 28);
        bbe32_wr_le32(dst, tx->v_lane0_val[i]);
    }
    for (uint8_t i = 0; i < h->n_vb; i++) {
        c->vb[tx->vb_idx[i]] = tx->vb_val[i];
    }
    for (uint8_t i = 0; i < h->n_s; i++) {
        memcpy(c->s[tx->s_idx[i]], tx->s_val[i], 16);
    }
    for (uint8_t i = 0; i < h->n_u; i++) {
        uint8_t idx = tx->u_idx[i];
        memcpy(c->u[idx], tx->u_val[i], 32);
        c->u_off[idx] = tx->u_off[i];
    }
    for (uint8_t i = 0; i < h->n_wv; i++) {
        memcpy(c->wv[tx->wv_idx[i]], tx->wv_val[i], 16 * sizeof(int64_t));
    }
    for (uint8_t i = 0; i < h->n_lvec; i++) {
        memcpy(c->lvec[tx->lvec_idx[i]], tx->lvec_val[i], 16 * sizeof(int32_t));
    }
    for (uint8_t i = 0; i < h->n_wwv; i++) {
        memcpy(c->wwv[tx->wwv_idx[i]], tx->wwv_val[i], 16 * sizeof(int64_t));
    }
    for (uint8_t i = 0; i < h->n_wl; i++) {
        uint8_t idx = tx->wl_idx[i];
        memcpy(c->wl[idx], tx->wl_val[i], 64);
        c->wl_off[idx] = tx->wl_off[i];
    }

    /* 3. Scalar booleans, misc control regs, BBX states, sysregs, CRLU, ORAM, W-regs, SPT queues */
    if (h->has_br_full)
        c->br = h->br_full_val;
    for (uint8_t i = 0; i < h->n_br_bit; i++) {
        if (tx->br_bit_val[i])
            c->br |= (uint16_t)(1u << tx->br_bit_idx[i]);
        else
            c->br &= (uint16_t)~(1u << tx->br_bit_idx[i]);
    }
    if (h->misc_mask) {
        if (h->misc_mask & 0x01u) c->lbeg   = tx->new_lbeg;
        if (h->misc_mask & 0x02u) c->lend   = tx->new_lend;
        if (h->misc_mask & 0x04u) c->lcount = tx->new_lcount;
        if (h->misc_mask & 0x08u) c->sar    = tx->new_sar & 0x3Fu;
        if (h->misc_mask & 0x10u) c->ps     = tx->new_ps;
        if (h->misc_mask & 0x20u) c->scf    = tx->new_scf;
    }
    if (h->state_mask) {
        for (int k = 0; k < 4; k++) {
            if (h->state_mask & (1u << k))
                memcpy(c->bbx_state[k], tx->bbx_state[k], 16 * sizeof(int32_t));
        }
        if (h->state_mask & 0x10u) memcpy(c->bbx_state0, tx->bbx_state0, 16);
        if (h->state_mask & 0x20u) {
            c->bbx_opbr0 = tx->bbx_opbr0;
            c->bbx_opbr1 = tx->bbx_opbr1;
            c->bbx_opbw0 = tx->bbx_opbw0;
        }
        if (h->state_mask & 0x40u) c->bbx_selects[0] = tx->bbx_sel0;
        if (h->state_mask & 0x80u) c->bbx_selects[1] = tx->bbx_sel1;
    }
    for (uint8_t i = 0; i < h->n_sreg; i++) {
        apply_sysreg_write(c, tx->sreg_id[i], tx->sreg_val[i]);
    }
    for (uint8_t i = 0; i < h->n_crlu; i++) {
        bbe32_crlu_write(c, tx->crlu_id[i], tx->crlu_val[i]);
        if (c->crlu_cb) {
            c->crlu_cb(c, c->crlu_opaque, tx->crlu_id[i], tx->crlu_val[i]);
        }
    }
    for (uint8_t i = 0; i < h->n_oram; i++) {
        bbe32_oram_write(c, tx->oram_bank[i], tx->oram_col[i], tx->oram_data[i], tx->oram_len[i]);
    }
    for (uint8_t i = 0; i < h->n_wreg; i++) {
        bbe32_wreg_write(c, tx->wreg_idx[i], tx->wreg_lanes[i]);
    }
    for (uint8_t i = 0; i < h->spt_cmd_pops; i++) {
        if (c->spt_cmd_count > 0) {
            c->spt_cmd_head = (c->spt_cmd_head + 1u) % BBE32_QUEUE_CAP;
            c->spt_cmd_count--;
        }
    }
    for (uint8_t i = 0; i < h->n_spt_resp; i++) {
        if (c->spt_resp_count < BBE32_QUEUE_CAP) {
            uint32_t tail = (c->spt_resp_head + c->spt_resp_count) % BBE32_QUEUE_CAP;
            c->spt_resp_q[tail] = tx->spt_resp_val[i];
            c->spt_resp_count++;
        }
    }

    /* 4. Memory writes */
    for (uint8_t i = 0; i < h->n_mem; i++) {
        if (bbe32_mem_write(c, tx->mem_addr[i], tx->mem_data[i], tx->mem_len[i]) != 0) {
            c->trap_pc = c->pc;
            c->trap_kind = BBE32_TRAP_MEM;
            snprintf(c->trap_info, sizeof(c->trap_info), "Unmapped write @ 0x%08X (%u B)",
                     tx->mem_addr[i], (unsigned)tx->mem_len[i]);
            return -1;
        }
    }

    /* 5. Window rotation / CALLINC */
    if (h->windowbase_delta != 0) {
        c->windowbase = (uint32_t)((int32_t)c->windowbase + h->windowbase_delta)
                      & (BBE32_NUM_PHYS_WINDOWS - 1u);
    }
    if (h->has_callinc) {
        c->ps = (c->ps & ~(0x3u << 16)) | (((uint32_t)(h->callinc_val & 0x3u)) << 16);
    }

    /* 6. Next PC + Xtensa zero-overhead hardware loop check */
    if (h->has_next_pc) {
        c->pc = h->next_pc;
    } else if (fallthrough_pc == c->lend && c->lcount != 0) {
        c->lcount--;
        c->pc = c->lbeg;
    } else {
        c->pc = fallthrough_pc;
    }

    c->steps++;
    c->ccount++;
    c->stats.steps++;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Decode cache lookup + main execution loop                                 */
/* ------------------------------------------------------------------------- */

static const bbe32_bundle *fetch_bundle(bbe32_core *c, uint32_t pc) {
    uint32_t idx = (pc ^ (pc >> 11)) & BBE32_BUNDLE_CACHE_MASK;
    bbe32_bundle *e = &c->cache[idx];
    if (e->gen == c->cache_gen && e->pc == pc && e->valid) {
        c->stats.cache_hits++;
        return e;
    }
    c->stats.cache_misses++;
    bbe32_bundle tmp;
    if (bbe32_decode_bundle(c, pc, &tmp) != 0) {
        if (c->trap_kind == BBE32_TRAP_NONE) {
            c->trap_pc = pc;
            c->trap_kind = BBE32_TRAP_NO_INSN;
            snprintf(c->trap_info, sizeof(c->trap_info), "Invalid instruction @ 0x%08X", pc);
        }
        return NULL;
    }
    tmp.gen = c->cache_gen;
    *e = tmp;
    /* Record pages touched by this instruction in bloom filter */
    uint32_t p0 = pc >> BBE32_PAGE_SHIFT;
    uint32_t p1 = (pc + tmp.size - 1u) >> BBE32_PAGE_SHIFT;
    c->cache_page_bloom |= (1ull << (p0 & 63u)) | (1ull << (p1 & 63u));
    return e;
}

static int check_pc_hook(bbe32_core *c, uint32_t pc) {
    for (size_t i = 0; i < c->hook_cnt; i++) {
        if (c->hooks[i].pc == pc) {
            return c->hooks[i].fn(c, c->hooks[i].opaque);
        }
    }
    return 0;
}

static int pc_in_stops(uint32_t pc, const uint32_t *stops, size_t n_stops) {
    for (size_t i = 0; i < n_stops; i++) {
        if (stops[i] == pc)
            return 1;
    }
    return 0;
}

bbe32_stop bbe32_run_until(bbe32_core *c, const uint32_t *stop_pcs, size_t n_stops,
                           uint64_t budget, uint64_t *executed) {
    if (!c)
        return BBE32_STOP_FAULT;

    uint64_t ran = 0;
    bbe32_tx tx;
    c->trap_kind = BBE32_TRAP_NONE;
    c->trap_info[0] = '\0';

    while (1) {
        uint32_t pc = c->pc;
        if (n_stops > 0 && pc_in_stops(pc, stop_pcs, n_stops)) {
            if (executed) *executed = ran;
            return BBE32_STOP_OK;
        }
        if (ran >= budget) {
            if (executed) *executed = ran;
            return BBE32_STOP_BUDGET;
        }

        if (c->hook_cnt > 0) {
            int hrc = check_pc_hook(c, pc);
            if (hrc == 1) {
                if (executed) *executed = ran;
                return BBE32_STOP_HOOK;
            }
            if (hrc == 2) {
                /* Hook handled/emulated stub and updated PC */
                ran++;
                c->steps++;
                continue;
            }
        }

        const bbe32_bundle *b = fetch_bundle(c, pc);
        if (!b) {
            if (executed) *executed = ran;
            return (c->trap_kind == BBE32_TRAP_MEM) ? BBE32_STOP_FAULT : BBE32_STOP_UNDEF;
        }

        if (c->trace_fn) {
            c->trace_fn(c, c->trace_opaque, pc);
        }

        /* Only zero the ~48-byte header of stack-allocated transaction */
        memset(&tx.h, 0, sizeof(tx.h));

        uint8_t nslots = b->nslots;
        if (nslots > 1)
            c->stats.bundles++;
        c->stats.slots += nslots;

        for (uint8_t i = 0; i < nslots; i++) {
            const bbe32_slot *sl = &b->slots[i];
            uint16_t op = sl->op;
            int rc;
            if (op == OP_NOP) {
                rc = 0;
            } else if (op < OP_FP_FIRST) {
                rc = bbe32_exec_core(c, b, sl, &tx);
            } else if (op <= OP_FP_LAST) {
                rc = bbe32_exec_fp(c, b, sl, &tx);
            } else if (op <= OP_BBE_LAST) {
                rc = bbe32_exec_bbe(c, b, sl, &tx);
            } else if (op <= OP_BBX_LAST) {
                rc = bbe32_exec_bbx(c, b, sl, &tx);
            } else {
                rc = -1;
            }
            if (rc != 0) {
                if (c->trap_kind == BBE32_TRAP_NONE) {
                    const char *nm = bbe32_isa_opcode_name_by_id(sl->isa_opc);
                    c->trap_pc = pc;
                    c->trap_kind = BBE32_TRAP_UNIMPL;
                    snprintf(c->trap_info, sizeof(c->trap_info), "Unimplemented opcode '%s' @ 0x%08X",
                             nm ? nm : "?", pc);
                }
                if (executed) *executed = ran;
                return (c->trap_kind == BBE32_TRAP_MEM) ? BBE32_STOP_FAULT : BBE32_STOP_UNDEF;
            }
        }

        if (tx.h.trap_kind != BBE32_TRAP_NONE) {
            c->trap_pc = pc;
            c->trap_kind = (bbe32_trap_kind)tx.h.trap_kind;
            snprintf(c->trap_info, sizeof(c->trap_info), "Trap (%u) @ 0x%08X",
                     (unsigned)tx.h.trap_kind, pc);
            if (executed) *executed = ran;
            return BBE32_STOP_TRAP;
        }

        if (tx_commit(c, &tx, pc + b->size) != 0) {
            if (executed) *executed = ran;
            return BBE32_STOP_FAULT;
        }
        ran++;
    }
}

bbe32_stop bbe32_step(bbe32_core *c, uint64_t budget, uint64_t *executed) {
    return bbe32_run_until(c, NULL, 0, budget, executed);
}

bbe32_stop bbe32_call(bbe32_core *c, uint32_t entry_pc,
                      const uint32_t *args, size_t nargs,
                      int call_inc, uint32_t stack_top, uint32_t ret_sentinel,
                      uint64_t budget, uint64_t *executed, uint32_t *ret_a2) {
    if (!c)
        return BBE32_STOP_FAULT;
    if (call_inc < 0 || call_inc > 3)
        call_inc = 2;

    if (!c->has_bus) {
        (void)bbe32_map_ram(c, stack_top - 0x8000u, 0x9000u, NULL);
    }

    c->windowbase = 0;
    c->ps = (c->ps & ~(0x3u << 16)) | (((uint32_t)call_inc) << 16);
    c->lbeg = 0;
    c->lend = 0;
    c->lcount = 0;
    bbe32_set_a(c, 1, stack_top);

    uint32_t ret_encoded = (ret_sentinel & 0x3FFFFFFFu) | (((uint32_t)call_inc) << 30);
    bbe32_set_a(c, (unsigned)(call_inc * 4), ret_encoded);

    size_t reg_args = nargs < 6 ? nargs : 6;
    for (size_t i = 0; i < reg_args; i++) {
        bbe32_set_a(c, (unsigned)(call_inc * 4 + 2 + i), args[i]);
    }
    for (size_t i = 6; i < nargs; i++) {
        uint8_t tmp[4];
        bbe32_wr_le32(tmp, args[i]);
        if (bbe32_mem_write(c, stack_top + (uint32_t)((i - 6) * 4u), tmp, 4) != 0)
            return BBE32_STOP_FAULT;
    }

    c->pc = entry_pc;
    bbe32_stop st = bbe32_run_until(c, &ret_sentinel, 1, budget, executed);
    if (ret_a2)
        *ret_a2 = bbe32_get_a(c, (unsigned)(call_inc * 4 + 2));
    return st;
}

/* ------------------------------------------------------------------------- */
/* Hooks, watchpoints, trace, disassembly                                    */
/* ------------------------------------------------------------------------- */

int bbe32_hook_pc(bbe32_core *c, uint32_t pc, bbe32_hook_fn fn, void *opaque) {
    if (!c || !fn)
        return -1;
    for (size_t i = 0; i < c->hook_cnt; i++) {
        if (c->hooks[i].pc == pc) {
            c->hooks[i].fn = fn;
            c->hooks[i].opaque = opaque;
            return 0;
        }
    }
    if (c->hook_cnt >= BBE32_MAX_HOOKS)
        return -1;
    c->hooks[c->hook_cnt++] = (bbe32_hook_entry){ pc, fn, opaque };
    return 0;
}

void bbe32_unhook_pc(bbe32_core *c, uint32_t pc) {
    if (!c)
        return;
    for (size_t i = 0; i < c->hook_cnt; i++) {
        if (c->hooks[i].pc == pc) {
            c->hooks[i] = c->hooks[--c->hook_cnt];
            return;
        }
    }
}

int bbe32_watch_writes(bbe32_core *c, uint32_t lo, uint32_t hi,
                       bbe32_watch_fn fn, void *opaque) {
    if (!c || !fn || c->watch_cnt >= BBE32_MAX_WATCHES)
        return -1;
    c->watches[c->watch_cnt++] = (bbe32_watch_entry){ lo, hi, fn, opaque };
    return 0;
}

void bbe32_clear_watches(bbe32_core *c) {
    if (c)
        c->watch_cnt = 0;
}

void bbe32_set_trace(bbe32_core *c, bbe32_trace_fn fn, void *opaque) {
    if (!c)
        return;
    c->trace_fn = fn;
    c->trace_opaque = opaque;
}

void bbe32_set_crlu_cb(bbe32_core *c, bbe32_crlu_cb_fn fn, void *opaque) {
    if (!c)
        return;
    c->crlu_cb = fn;
    c->crlu_opaque = opaque;
}

int bbe32_disasm_at(bbe32_core *c, uint32_t addr, char *buf, size_t len) {
    if (!c || !buf || len == 0)
        return -1;
    uint8_t raw[16];
    memset(raw, 0, sizeof(raw));
    if (bbe32_mem_read(c, addr, raw, sizeof(raw)) != 0)
        return -1;
    int valid = 0, nslots = 0;
    return bbe32_disasm_one(addr, raw, sizeof(raw), buf, len, &valid, &nslots);
}

/* ------------------------------------------------------------------------- */
/* Public state accessors                                                    */
/* ------------------------------------------------------------------------- */

uint32_t        bbe32_get_pc(const bbe32_core *c)        { return c ? c->pc : 0; }
void            bbe32_set_pc(bbe32_core *c, uint32_t pc) { if (c) c->pc = pc; }
uint32_t        bbe32_trap_pc(const bbe32_core *c)       { return c ? c->trap_pc : 0; }
bbe32_trap_kind bbe32_get_trap_kind(const bbe32_core *c) { return c ? c->trap_kind : BBE32_TRAP_NONE; }
const char     *bbe32_get_trap_info(const bbe32_core *c) { return c ? c->trap_info : ""; }
uint64_t        bbe32_get_steps(const bbe32_core *c)     { return c ? c->steps : 0; }
uint32_t        bbe32_get_ccount(const bbe32_core *c)    { return c ? c->ccount : 0; }
void            bbe32_set_ccount(bbe32_core *c, uint32_t val) { if (c) c->ccount = val; }

uint32_t bbe32_get_a(const bbe32_core *c, unsigned idx) {
    return c ? bbe32_get_a_fast(c, idx) : 0;
}

void bbe32_set_a(bbe32_core *c, unsigned idx, uint32_t val) {
    if (c)
        c->ar[(c->windowbase * 4u + idx) & (BBE32_NUM_PHYS_AR - 1u)] = val;
}

uint32_t bbe32_get_ar_phys(const bbe32_core *c, unsigned phys_idx) {
    return c ? c->ar[phys_idx & (BBE32_NUM_PHYS_AR - 1u)] : 0;
}

void bbe32_set_ar_phys(bbe32_core *c, unsigned phys_idx, uint32_t val) {
    if (c)
        c->ar[phys_idx & (BBE32_NUM_PHYS_AR - 1u)] = val;
}

uint32_t bbe32_get_windowbase(const bbe32_core *c)  { return c ? c->windowbase : 0; }
void     bbe32_set_windowbase(bbe32_core *c, uint32_t wb) { if (c) c->windowbase = wb & (BBE32_NUM_PHYS_WINDOWS - 1u); }
uint32_t bbe32_get_windowstart(const bbe32_core *c) { return c ? c->windowstart : 0; }
void     bbe32_set_windowstart(bbe32_core *c, uint32_t ws) { if (c) c->windowstart = ws; }
uint32_t bbe32_get_ps(const bbe32_core *c)          { return c ? c->ps : 0; }
void     bbe32_set_ps(bbe32_core *c, uint32_t ps)   { if (c) c->ps = ps; }
uint32_t bbe32_get_lbeg(const bbe32_core *c)        { return c ? c->lbeg : 0; }
void     bbe32_set_lbeg(bbe32_core *c, uint32_t v)  { if (c) c->lbeg = v; }
uint32_t bbe32_get_lend(const bbe32_core *c)        { return c ? c->lend : 0; }
void     bbe32_set_lend(bbe32_core *c, uint32_t v)  { if (c) c->lend = v; }
uint32_t bbe32_get_lcount(const bbe32_core *c)      { return c ? c->lcount : 0; }
void     bbe32_set_lcount(bbe32_core *c, uint32_t v){ if (c) c->lcount = v; }
uint32_t bbe32_get_sar(const bbe32_core *c)         { return c ? c->sar : 0; }
void     bbe32_set_sar(bbe32_core *c, uint32_t v)   { if (c) c->sar = v & 0x3Fu; }
uint16_t bbe32_get_br(const bbe32_core *c)          { return c ? c->br : 0; }
void     bbe32_set_br(bbe32_core *c, uint16_t v)    { if (c) c->br = v; }
uint32_t bbe32_get_fcr(const bbe32_core *c)         { return c ? c->fcr : 0; }
void     bbe32_set_fcr(bbe32_core *c, uint32_t v)   { if (c) c->fcr = v; }
uint32_t bbe32_get_fsr(const bbe32_core *c)         { return c ? c->fsr : 0; }
void     bbe32_set_fsr(bbe32_core *c, uint32_t v)   { if (c) c->fsr = v; }
uint32_t bbe32_get_scf(const bbe32_core *c)         { return c ? c->scf : 0; }
void     bbe32_set_scf(bbe32_core *c, uint32_t v)   { if (c) c->scf = v; }

void bbe32_get_v(const bbe32_core *c, unsigned idx, uint8_t dst[32]) {
    if (c && dst) memcpy(dst, c->v[idx & 15u], 32);
}
void bbe32_set_v(bbe32_core *c, unsigned idx, const uint8_t src[32]) {
    if (c && src) memcpy(c->v[idx & 15u], src, 32);
}
uint32_t bbe32_get_f32_bits(const bbe32_core *c, unsigned idx) {
    return c ? bbe32_get_f32_bits_fast(c, idx) : 0;
}
void bbe32_set_f32_bits(bbe32_core *c, unsigned idx, uint32_t bits) {
    if (c) bbe32_wr_le32(c->v[idx & 15u], bits);
}
uint16_t bbe32_get_vb(const bbe32_core *c, unsigned idx) {
    return c ? c->vb[idx & 7u] : 0;
}
void bbe32_set_vb(bbe32_core *c, unsigned idx, uint16_t val) {
    if (c) c->vb[idx & 7u] = val;
}
void bbe32_get_s(const bbe32_core *c, unsigned idx, uint8_t dst[16]) {
    if (c && dst) memcpy(dst, c->s[idx & 7u], 16);
}
void bbe32_set_s(bbe32_core *c, unsigned idx, const uint8_t src[16]) {
    if (c && src) {
        for (int i = 0; i < 16; i++)
            c->s[idx & 7u][i] = src[i] & 0x7Fu;
    }
}
void bbe32_get_u(const bbe32_core *c, unsigned idx, uint8_t dst[32], uint8_t *off) {
    if (!c) return;
    if (dst) memcpy(dst, c->u[idx & 3u], 32);
    if (off) *off = c->u_off[idx & 3u];
}
void bbe32_set_u(bbe32_core *c, unsigned idx, const uint8_t src[32], uint8_t off) {
    if (!c) return;
    if (src) memcpy(c->u[idx & 3u], src, 32);
    c->u_off[idx & 3u] = off & 31u;
}
void bbe32_get_wv(const bbe32_core *c, unsigned idx, int64_t dst[16]) {
    if (c && dst) memcpy(dst, c->wv[idx & 3u], 16 * sizeof(int64_t));
}
void bbe32_set_wv(bbe32_core *c, unsigned idx, const int64_t src[16]) {
    if (c && src) memcpy(c->wv[idx & 3u], src, 16 * sizeof(int64_t));
}
void bbe32_get_lvec(const bbe32_core *c, unsigned idx, int32_t dst[16]) {
    if (c && dst) memcpy(dst, c->lvec[idx & 15u], 16 * sizeof(int32_t));
}
void bbe32_set_lvec(bbe32_core *c, unsigned idx, const int32_t src[16]) {
    if (c && src) memcpy(c->lvec[idx & 15u], src, 16 * sizeof(int32_t));
}
void bbe32_get_wwv(const bbe32_core *c, unsigned idx, int64_t dst[16]) {
    if (c && dst) memcpy(dst, c->wwv[idx & 3u], 16 * sizeof(int64_t));
}
void bbe32_set_wwv(bbe32_core *c, unsigned idx, const int64_t src[16]) {
    if (c && src) memcpy(c->wwv[idx & 3u], src, 16 * sizeof(int64_t));
}
void bbe32_get_wl(const bbe32_core *c, unsigned idx, uint8_t dst[64], uint8_t *off) {
    if (!c) return;
    if (dst) memcpy(dst, c->wl[idx & 3u], 64);
    if (off) *off = c->wl_off[idx & 3u];
}
void bbe32_set_wl(bbe32_core *c, unsigned idx, const uint8_t src[64], uint8_t off) {
    if (!c) return;
    if (src) memcpy(c->wl[idx & 3u], src, 64);
    c->wl_off[idx & 3u] = off & 63u;
}

uint32_t bbe32_sreg_read(const bbe32_core *c, const char *name) {
    if (!c || !name)
        return 0;
    int id = bbe32_sysreg_id_by_name(name);
    if (id < 0)
        return 0;
    return bbe32_sysreg_read_id(c, (uint8_t)id);
}

void bbe32_sreg_write(bbe32_core *c, const char *name, uint32_t val) {
    if (!c || !name)
        return;
    int id = bbe32_sysreg_id_by_name(name);
    if (id >= 0)
        apply_sysreg_write(c, (uint8_t)id, val);
}

void bbe32_get_stats(const bbe32_core *c, bbe32_stats *out) {
    if (c && out)
        *out = c->stats;
}

/* ------------------------------------------------------------------------- */
/* Full architectural + internal sparse RAM snapshot save / load             */
/* ------------------------------------------------------------------------- */

#define BBE32_SNAP_MAGIC   0x33454242u /* "BBE3" */
#define BBE32_SNAP_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t pc;
    uint64_t steps;
    uint32_t ccount;
    uint32_t ar[BBE32_NUM_PHYS_AR];
    uint32_t windowbase, windowstart, ps;
    uint32_t lbeg, lend, lcount, sar, cbegin, cend;
    uint16_t br;
    uint16_t pad0;
    uint8_t  v[BBE32_NUM_V][32];
    uint16_t vb[BBE32_NUM_VB];
    uint8_t  s[BBE32_NUM_S][16];
    uint8_t  u[BBE32_NUM_U][32];
    uint8_t  u_off[BBE32_NUM_U];
    int64_t  wv[BBE32_NUM_WV][16];
    int32_t  lvec[BBE32_NUM_LVEC][16];
    int64_t  wwv[BBE32_NUM_WWV][16];
    uint8_t  wl[BBE32_NUM_WL][64];
    uint8_t  wl_off[BBE32_NUM_WL];
    int32_t  bbx_state[4][16];
    uint8_t  bbx_state0[16];
    uint8_t  bbx_selects[2];
    uint8_t  bbx_opbr0, bbx_opbr1, bbx_opbw0;
    uint8_t  pad1[3];
    uint32_t bbx_ur_fft_states, bbx_ur_opreg;
    uint32_t fcr, fsr, scf;
    uint32_t sregs[BBE32_MAX_SREGS];
    uint8_t  spt_cmd_q[BBE32_QUEUE_CAP][16];
    uint32_t spt_cmd_head, spt_cmd_count;
    uint32_t spt_resp_q[BBE32_QUEUE_CAP];
    uint32_t spt_resp_head, spt_resp_count;
    uint32_t n_oram, n_wregs, n_crlu, n_pages;
} bbe32_snap_hdr;

size_t bbe32_save(const bbe32_core *c, uint8_t *buf) {
    if (!c)
        return 0;
    size_t total = sizeof(bbe32_snap_hdr)
                 + c->oram_len * sizeof(bbe32_oram_entry)
                 + c->wregs_len * sizeof(bbe32_wreg_entry)
                 + c->crlu_len * sizeof(bbe32_crlu_entry)
                 + c->page_cnt * (sizeof(uint32_t) + BBE32_PAGE_SIZE);
    if (!buf)
        return total;

    bbe32_snap_hdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic   = BBE32_SNAP_MAGIC;
    hdr.version = BBE32_SNAP_VERSION;
    hdr.pc      = c->pc;
    hdr.steps   = c->steps;
    hdr.ccount  = c->ccount;
    memcpy(hdr.ar, c->ar, sizeof(hdr.ar));
    hdr.windowbase  = c->windowbase;
    hdr.windowstart = c->windowstart;
    hdr.ps          = c->ps;
    hdr.lbeg = c->lbeg; hdr.lend = c->lend; hdr.lcount = c->lcount;
    hdr.sar = c->sar; hdr.cbegin = c->cbegin; hdr.cend = c->cend;
    hdr.br = c->br;
    memcpy(hdr.v, c->v, sizeof(hdr.v));
    memcpy(hdr.vb, c->vb, sizeof(hdr.vb));
    memcpy(hdr.s, c->s, sizeof(hdr.s));
    memcpy(hdr.u, c->u, sizeof(hdr.u));
    memcpy(hdr.u_off, c->u_off, sizeof(hdr.u_off));
    memcpy(hdr.wv, c->wv, sizeof(hdr.wv));
    memcpy(hdr.lvec, c->lvec, sizeof(hdr.lvec));
    memcpy(hdr.wwv, c->wwv, sizeof(hdr.wwv));
    memcpy(hdr.wl, c->wl, sizeof(hdr.wl));
    memcpy(hdr.wl_off, c->wl_off, sizeof(hdr.wl_off));
    memcpy(hdr.bbx_state, c->bbx_state, sizeof(hdr.bbx_state));
    memcpy(hdr.bbx_state0, c->bbx_state0, sizeof(hdr.bbx_state0));
    hdr.bbx_selects[0] = c->bbx_selects[0];
    hdr.bbx_selects[1] = c->bbx_selects[1];
    hdr.bbx_opbr0 = c->bbx_opbr0; hdr.bbx_opbr1 = c->bbx_opbr1; hdr.bbx_opbw0 = c->bbx_opbw0;
    hdr.bbx_ur_fft_states = c->bbx_ur_fft_states;
    hdr.bbx_ur_opreg      = c->bbx_ur_opreg;
    hdr.fcr = c->fcr; hdr.fsr = c->fsr; hdr.scf = c->scf;
    memcpy(hdr.sregs, c->sregs, sizeof(hdr.sregs));
    memcpy(hdr.spt_cmd_q, c->spt_cmd_q, sizeof(hdr.spt_cmd_q));
    hdr.spt_cmd_head = c->spt_cmd_head; hdr.spt_cmd_count = c->spt_cmd_count;
    memcpy(hdr.spt_resp_q, c->spt_resp_q, sizeof(hdr.spt_resp_q));
    hdr.spt_resp_head = c->spt_resp_head; hdr.spt_resp_count = c->spt_resp_count;
    hdr.n_oram  = (uint32_t)c->oram_len;
    hdr.n_wregs = (uint32_t)c->wregs_len;
    hdr.n_crlu  = (uint32_t)c->crlu_len;
    hdr.n_pages = (uint32_t)c->page_cnt;

    uint8_t *p = buf;
    memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
    if (c->oram_len) {
        size_t nb = c->oram_len * sizeof(bbe32_oram_entry);
        memcpy(p, c->oram, nb); p += nb;
    }
    if (c->wregs_len) {
        size_t nb = c->wregs_len * sizeof(bbe32_wreg_entry);
        memcpy(p, c->wregs, nb); p += nb;
    }
    if (c->crlu_len) {
        size_t nb = c->crlu_len * sizeof(bbe32_crlu_entry);
        memcpy(p, c->crlu, nb); p += nb;
    }
    for (size_t i = 0; i < BBE32_PAGE_BUCKETS; i++) {
        for (const bbe32_page *pg = c->pages[i]; pg; pg = pg->next) {
            memcpy(p, &pg->page_no, sizeof(uint32_t)); p += sizeof(uint32_t);
            memcpy(p, pg->data, BBE32_PAGE_SIZE);      p += BBE32_PAGE_SIZE;
        }
    }
    return total;
}

int bbe32_load(bbe32_core *c, const uint8_t *buf, size_t len) {
    if (!c || !buf || len < sizeof(bbe32_snap_hdr))
        return -1;
    bbe32_snap_hdr hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != BBE32_SNAP_MAGIC || hdr.version != BBE32_SNAP_VERSION)
        return -1;

    size_t expected = sizeof(bbe32_snap_hdr)
                    + (size_t)hdr.n_oram * sizeof(bbe32_oram_entry)
                    + (size_t)hdr.n_wregs * sizeof(bbe32_wreg_entry)
                    + (size_t)hdr.n_crlu * sizeof(bbe32_crlu_entry)
                    + (size_t)hdr.n_pages * (sizeof(uint32_t) + BBE32_PAGE_SIZE);
    if (len < expected)
        return -1;

    c->pc = hdr.pc; c->steps = hdr.steps; c->ccount = hdr.ccount;
    memcpy(c->ar, hdr.ar, sizeof(c->ar));
    c->windowbase = hdr.windowbase; c->windowstart = hdr.windowstart; c->ps = hdr.ps;
    c->lbeg = hdr.lbeg; c->lend = hdr.lend; c->lcount = hdr.lcount;
    c->sar = hdr.sar; c->cbegin = hdr.cbegin; c->cend = hdr.cend;
    c->br = hdr.br;
    memcpy(c->v, hdr.v, sizeof(c->v));
    memcpy(c->vb, hdr.vb, sizeof(c->vb));
    memcpy(c->s, hdr.s, sizeof(c->s));
    memcpy(c->u, hdr.u, sizeof(c->u));
    memcpy(c->u_off, hdr.u_off, sizeof(c->u_off));
    memcpy(c->wv, hdr.wv, sizeof(c->wv));
    memcpy(c->lvec, hdr.lvec, sizeof(c->lvec));
    memcpy(c->wwv, hdr.wwv, sizeof(c->wwv));
    memcpy(c->wl, hdr.wl, sizeof(c->wl));
    memcpy(c->wl_off, hdr.wl_off, sizeof(c->wl_off));
    memcpy(c->bbx_state, hdr.bbx_state, sizeof(c->bbx_state));
    memcpy(c->bbx_state0, hdr.bbx_state0, sizeof(c->bbx_state0));
    c->bbx_selects[0] = hdr.bbx_selects[0]; c->bbx_selects[1] = hdr.bbx_selects[1];
    c->bbx_opbr0 = hdr.bbx_opbr0; c->bbx_opbr1 = hdr.bbx_opbr1; c->bbx_opbw0 = hdr.bbx_opbw0;
    c->bbx_ur_fft_states = hdr.bbx_ur_fft_states; c->bbx_ur_opreg = hdr.bbx_ur_opreg;
    c->fcr = hdr.fcr; c->fsr = hdr.fsr; c->scf = hdr.scf;
    memcpy(c->sregs, hdr.sregs, sizeof(c->sregs));
    memcpy(c->spt_cmd_q, hdr.spt_cmd_q, sizeof(c->spt_cmd_q));
    c->spt_cmd_head = hdr.spt_cmd_head; c->spt_cmd_count = hdr.spt_cmd_count;
    memcpy(c->spt_resp_q, hdr.spt_resp_q, sizeof(c->spt_resp_q));
    c->spt_resp_head = hdr.spt_resp_head; c->spt_resp_count = hdr.spt_resp_count;

    const uint8_t *p = buf + sizeof(hdr);
    free(c->oram); c->oram = NULL; c->oram_len = c->oram_cap = 0;
    if (hdr.n_oram) {
        size_t nb = (size_t)hdr.n_oram * sizeof(bbe32_oram_entry);
        c->oram = (bbe32_oram_entry *)malloc(nb);
        if (!c->oram) return -1;
        memcpy(c->oram, p, nb); p += nb;
        c->oram_len = c->oram_cap = hdr.n_oram;
    }
    free(c->wregs); c->wregs = NULL; c->wregs_len = c->wregs_cap = 0;
    if (hdr.n_wregs) {
        size_t nb = (size_t)hdr.n_wregs * sizeof(bbe32_wreg_entry);
        c->wregs = (bbe32_wreg_entry *)malloc(nb);
        if (!c->wregs) return -1;
        memcpy(c->wregs, p, nb); p += nb;
        c->wregs_len = c->wregs_cap = hdr.n_wregs;
    }
    free(c->crlu); c->crlu = NULL; c->crlu_len = c->crlu_cap = 0;
    if (hdr.n_crlu) {
        size_t nb = (size_t)hdr.n_crlu * sizeof(bbe32_crlu_entry);
        c->crlu = (bbe32_crlu_entry *)malloc(nb);
        if (!c->crlu) return -1;
        memcpy(c->crlu, p, nb); p += nb;
        c->crlu_len = c->crlu_cap = hdr.n_crlu;
    }
    free_all_pages(c);
    for (uint32_t i = 0; i < hdr.n_pages; i++) {
        uint32_t pg_no;
        memcpy(&pg_no, p, sizeof(uint32_t)); p += sizeof(uint32_t);
        bbe32_page *pg = get_or_create_page(c, pg_no);
        if (!pg) return -1;
        memcpy(pg->data, p, BBE32_PAGE_SIZE); p += BBE32_PAGE_SIZE;
    }
    bbe32_invalidate(c);
    return 0;
}
