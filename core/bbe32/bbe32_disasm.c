/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 ConnX BBE32EP + BBX native disassembler.
 * Formats single instructions and multi-slot FLIX bundles identically to
 * GNU Binutils `opcodes/xtensa-dis.c` using verbatim `xtensa-isa.c` and
 * `xtensa-modules.c` (`spt_bbe32_vfpu_gold_r1p3`).
 */

#include "bbe32_disasm.h"
#include "binutils/xtensa-isa.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static xtensa_isa g_isa = NULL;
static int g_max_len = 16;

typedef struct {
    char  *buf;
    size_t cap;
    size_t pos;
} str_sink;

static void sink_printf(str_sink *s, const char *fmt, ...) {
    if (!s->buf || s->cap == 0)
        return;
    if (s->pos >= s->cap - 1)
        return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(s->buf + s->pos, s->cap - s->pos, fmt, ap);
    va_end(ap);
    if (n > 0) {
        size_t un = (size_t)n;
        if (s->pos + un >= s->cap)
            s->pos = s->cap - 1;
        else
            s->pos += un;
    }
}

int bbe32_disasm_init(void) {
    if (g_isa)
        return 0;
    g_isa = xtensa_isa_init(0, 0);
    if (!g_isa)
        return -1;
    g_max_len = xtensa_isa_maxlength(g_isa);
    if (g_max_len < 4)
        g_max_len = 4;
    return 0;
}

int bbe32_disasm_max_length(void) {
    if (!g_isa && bbe32_disasm_init() != 0)
        return 16;
    return g_max_len;
}

int bbe32_disasm_num_opcodes(void) {
    if (!g_isa && bbe32_disasm_init() != 0)
        return 0;
    return xtensa_isa_num_opcodes(g_isa);
}

const char *bbe32_disasm_opcode_name(int opcode_id) {
    if (!g_isa && bbe32_disasm_init() != 0)
        return NULL;
    if (opcode_id < 0 || opcode_id >= xtensa_isa_num_opcodes(g_isa))
        return NULL;
    return xtensa_opcode_name(g_isa, opcode_id);
}

static void format_operand(str_sink *s, xtensa_isa isa, uint32_t pc,
                           xtensa_opcode opc, int opnd, uint32_t val) {
    (void)xtensa_operand_decode(isa, opc, opnd, &val);
    int32_t sval = (int32_t)val;

    if (xtensa_operand_is_register(isa, opc, opnd) == 0) {
        if (xtensa_operand_is_PCrelative(isa, opc, opnd) == 1) {
            (void)xtensa_operand_undo_reloc(isa, opc, opnd, &val, pc);
            sink_printf(s, "0x%x", val);
        } else {
            if (sval > -256 && sval < 256)
                sink_printf(s, "%d", sval);
            else
                sink_printf(s, "0x%x", (unsigned)sval);
        }
    } else {
        xtensa_regfile rf = xtensa_operand_regfile(isa, opc, opnd);
        const char *short_name = xtensa_regfile_shortname(isa, rf);
        int nregs = xtensa_operand_num_regs(isa, opc, opnd);
        sink_printf(s, "%s%u", short_name, val);
        for (int i = 1; i < nregs; i++) {
            val++;
            sink_printf(s, ":%s%u", short_name, val);
        }
    }
}

int bbe32_disasm_one(uint32_t pc, const uint8_t *bytes, size_t avail,
                     char *out, size_t out_len,
                     int *is_valid, int *nslots_out) {
    if (is_valid)   *is_valid = 0;
    if (nslots_out) *nslots_out = 0;
    if (out && out_len > 0)
        out[0] = '\0';
    if (!bytes || avail == 0)
        return 0;
    if (!g_isa && bbe32_disasm_init() != 0)
        return 0;

    xtensa_isa isa = g_isa;
    int maxsize = g_max_len;
    uint8_t raw[64];
    if (maxsize > (int)sizeof(raw))
        maxsize = (int)sizeof(raw);
    memset(raw, 0, (size_t)maxsize);
    size_t copy_len = avail < (size_t)maxsize ? avail : (size_t)maxsize;
    memcpy(raw, bytes, copy_len);

    xtensa_insnbuf_word ibuf[16];
    xtensa_insnbuf_word sbuf[16];
    int ibuf_words = xtensa_insnbuf_size(isa);
    if (ibuf_words > 16)
        return 0;
    memset(ibuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));
    memset(sbuf, 0, (size_t)ibuf_words * sizeof(xtensa_insnbuf_word));

    xtensa_insnbuf_from_chars(isa, ibuf, raw, (int)copy_len);

    int size = 0;
    int nslots = 0;
    int valid = 0;
    xtensa_format fmt = xtensa_format_decode(isa, ibuf);
    if (fmt != XTENSA_UNDEFINED) {
        size = xtensa_format_length(isa, fmt);
        if (size > 0 && (size_t)size <= copy_len) {
            valid = 1;
            nslots = xtensa_format_num_slots(isa, fmt);
            for (int n = 0; n < nslots; n++) {
                xtensa_format_get_slot(isa, fmt, n, ibuf, sbuf);
                if (xtensa_opcode_decode(isa, fmt, n, sbuf) == XTENSA_UNDEFINED) {
                    valid = 0;
                    break;
                }
            }
        }
    }

    str_sink sink = { out, out_len, 0 };
    if (!valid) {
        sink_printf(&sink, ".byte %#02x", (unsigned)bytes[0]);
        return 1;
    }

    if (is_valid)   *is_valid = 1;
    if (nslots_out) *nslots_out = nslots;

    if (nslots > 1)
        sink_printf(&sink, "{ ");

    for (int n = 0; n < nslots; n++) {
        if (n > 0)
            sink_printf(&sink, "; ");
        xtensa_format_get_slot(isa, fmt, n, ibuf, sbuf);
        xtensa_opcode opc = xtensa_opcode_decode(isa, fmt, n, sbuf);
        sink_printf(&sink, "%s", xtensa_opcode_name(isa, opc));

        int noperands = xtensa_opcode_num_operands(isa, opc);
        int first = 1;
        for (int i = 0; i < noperands; i++) {
            if (xtensa_operand_is_visible(isa, opc, i) == 0)
                continue;
            sink_printf(&sink, first ? "\t" : ", ");
            first = 0;
            uint32_t oval = 0;
            (void)xtensa_operand_get_field(isa, opc, i, fmt, n, sbuf, &oval);
            format_operand(&sink, isa, pc, opc, i, oval);
        }
    }

    if (nslots > 1)
        sink_printf(&sink, " }");

    return size;
}
