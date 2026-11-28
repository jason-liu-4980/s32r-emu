/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP SPT 3.x 128-bit instruction decoder & formatter (per spt3.0-GM.adl).
 */
#ifndef S32R_SPT35_DECODE_H
#define S32R_SPT35_DECODE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum spt35_opcode {
    SPT35_OP_SET      = 0x01,
    SPT35_OP_GET      = 0x02,
    SPT35_OP_ADD      = 0x03,
    SPT35_OP_STOP     = 0x04,
    SPT35_OP_LOOP     = 0x05,
    SPT35_OP_NEXT     = 0x06,
    SPT35_OP_SYNC     = 0x07,
    SPT35_OP_WAIT     = 0x08,
    SPT35_OP_EVT      = 0x09,
    SPT35_OP_WATCHDOG = 0x0A,
    SPT35_OP_SUB      = 0x0B,
    SPT35_OP_CMP      = 0x0C,
    SPT35_OP_JUMP     = 0x0D,
    SPT35_OP_SEL      = 0x0E,
    SPT35_OP_REPEAT   = 0x0F,
    SPT35_OP_THREAD   = 0x10,
    SPT35_OP_SORT     = 0x1D, /* legacy/alt sort alias */
    SPT35_OP_WIN      = 0x21,
    SPT35_OP_RDX4     = 0x22,
    SPT35_OP_RDX2     = 0x23,
    SPT35_OP_HIST     = 0x24,
    SPT35_OP_COPY     = 0x25,
    SPT35_OP_VMT      = 0x26,
    SPT35_OP_MAXS     = 0x27,
    SPT35_OP_PDMA     = 0x28,
    SPT35_OP_FIR      = 0x29,
    SPT35_OP_SCP      = 0x2A,
    SPT35_OP_IRDX4    = 0x2B,
    SPT35_OP_IRDX2    = 0x2C,
    SPT35_OP_SORT2D   = 0x2D, /* spt3.0-GM.adl sort opcode 0x2D */
    SPT35_OP_DSP      = 0x2E,
} spt35_opcode;

typedef struct spt35_insn {
    uint64_t lo;      /* bits [63:0] */
    uint64_t hi;      /* bits [127:64] */
    uint8_t  opcode;  /* bits [127:122] */
    uint8_t  valid;   /* 1 if opcode is known */
} spt35_insn;

static inline uint64_t spt35_bits(const spt35_insn *in, unsigned hi_bit, unsigned lo_bit) {
    unsigned width = hi_bit - lo_bit + 1u;
    uint64_t mask = (width == 64u) ? ~0ULL : ((1ULL << width) - 1ULL);
    if (lo_bit >= 64u)
        return (in->hi >> (lo_bit - 64u)) & mask;
    if (hi_bit < 64u)
        return (in->lo >> lo_bit) & mask;
    unsigned lo_part = 64u - lo_bit;
    uint64_t a = in->lo >> lo_bit;
    uint64_t b = in->hi << lo_part;
    return (a | b) & mask;
}

static inline int64_t spt35_sext(uint64_t v, unsigned nbits) {
    uint64_t sign = 1ULL << (nbits - 1u);
    uint64_t mask = (nbits == 64u) ? ~0ULL : ((1ULL << nbits) - 1ULL);
    v &= mask;
    return (v & sign) ? (int64_t)(v | ~mask) : (int64_t)v;
}

/* Decode 16 little-endian bytes into an spt35_insn. */
int spt35_decode_bytes(const uint8_t bytes[16], spt35_insn *out);

/* Return canonical opcode mnemonic, or NULL if unknown. */
const char *spt35_opcode_name(uint8_t opcode);

/* Format a decoded SPT 3.x instruction into human-readable assembly text. */
int spt35_format_insn(uint32_t va, const spt35_insn *in, char *buf, size_t len);

/* Options for lossless re-assemblable `.pspt` formatting. */
typedef struct spt35_pspt_opts {
    int         symbolize_addrs; /* 1: OR_b_c_s / TR_b_c_s / WR_n; 0: hex */
    const char *jump_label;      /* optional label name for JUMP targets */
} spt35_pspt_opts;

/* Format a 16-bit SPT internal address (WR_0..47, TR_b_c_s, OR_b_c_s, or hex). */
int spt35_format_addr(uint16_t addr, int symbolize, char *buf, size_t len);

/* Format a decoded SPT 3.x instruction into lossless re-assemblable `.pspt` text.
 * If non-NULL, `*has_unknown_bits` is set to 1 when the instruction is unknown or
 * contains non-zero reserved/unmapped bits outside the formatted `.pspt` syntax
 * (so callers requiring strict 0-bit round-trip can emit `.word128`). */
int spt35_format_pspt(uint32_t va, const spt35_insn *in,
                      const spt35_pspt_opts *opts,
                      char *buf, size_t len,
                      int *has_unknown_bits);

#ifdef __cplusplus
}
#endif

#endif /* S32R_SPT35_DECODE_H */
