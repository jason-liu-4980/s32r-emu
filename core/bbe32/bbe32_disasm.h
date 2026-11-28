/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * NXP S32R41 ConnX BBE32EP + BBX native disassembler -- public C API.
 */
#ifndef S32R_BBE32_DISASM_H
#define S32R_BBE32_DISASM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Initialize the Xtensa BBE32EP + BBX ISA tables (idempotent; returns 0 on success). */
int bbe32_disasm_init(void);

/* Maximum instruction / FLIX bundle length in bytes (typically 16). */
int bbe32_disasm_max_length(void);

/* Disassemble one instruction or FLIX bundle at `pc` from `bytes[0..avail-1]`.
 * Writes NUL-terminated GNU-objdump-compatible text into `out[0..out_len-1]`.
 * Sets `*is_valid` to 1 if all slots decoded cleanly, 0 if emitted as `.byte 0x..`.
 * Sets `*nslots` (if non-NULL) to the number of FLIX slots (0 if invalid).
 * Returns the instruction length in bytes (>= 1), or 0 if `avail == 0`. */
int bbe32_disasm_one(uint32_t pc, const uint8_t *bytes, size_t avail,
                     char *out, size_t out_len,
                     int *is_valid, int *nslots);

/* Return the number of ISA opcodes and query opcode name by index. */
int bbe32_disasm_num_opcodes(void);
const char *bbe32_disasm_opcode_name(int opcode_id);

#ifdef __cplusplus
}
#endif

#endif /* S32R_BBE32_DISASM_H */
