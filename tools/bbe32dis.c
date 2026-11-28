/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Standalone NXP S32R41 BBE32EP + BBX raw-binary / ELF32 disassembler CLI.
 */

#include "bbe32/bbe32_disasm.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t rd16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void disasm_region(const uint8_t *data, size_t len, uint32_t base_va,
                          int stats_only, uint64_t *total_insns,
                          uint64_t *valid_insns, uint64_t *bad_bytes) {
    char text[512];
    size_t off = 0;
    while (off < len) {
        int valid = 0, nslots = 0;
        int sz = bbe32_disasm_one(base_va + (uint32_t)off,
                                  data + off, len - off,
                                  text, sizeof(text), &valid, &nslots);
        if (sz <= 0)
            break;
        (*total_insns)++;
        if (valid)
            (*valid_insns)++;
        else
            (*bad_bytes)++;

        if (!stats_only) {
            printf("%08x:\t", base_va + (uint32_t)off);
            for (int i = 0; i < sz; i++)
                printf("%02x", data[off + (size_t)i]);
            for (int i = sz; i < 8; i++)
                printf("  ");
            printf("\t%s\n", text);
        }
        off += (size_t)sz;
    }
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--stats] [--elf] <file> [base_va_hex]\n"
            "  Disassemble NXP S32R41 BBE32EP + BBX raw binary or ELF32 executable.\n"
            "  --stats  Print decode summary (exits 0 if 0 invalid bytes, 2 otherwise).\n"
            "  --elf    Auto-detect ELF32 SHF_EXECINSTR sections (auto-enabled for ELF files).\n",
            prog);
}

int main(int argc, char **argv) {
    int stats_only = 0;
    int force_elf = 0;
    const char *path = NULL;
    uint32_t base_va = 0;
    int have_va = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--stats") == 0) {
            stats_only = 1;
        } else if (strcmp(argv[i], "--elf") == 0) {
            force_elf = 1;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (!path) {
            path = argv[i];
        } else if (!have_va) {
            base_va = (uint32_t)strtoul(argv[i], NULL, 0);
            have_va = 1;
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (!path) {
        usage(argv[0]);
        return 1;
    }

    if (bbe32_disasm_init() != 0) {
        fprintf(stderr, "bbe32dis: failed to initialize Xtensa BBE32 ISA\n");
        return 1;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 0) {
        fclose(fp);
        return 1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz + 1);
    if (!buf) {
        fclose(fp);
        return 1;
    }
    if (fsz > 0 && fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);

    uint64_t total_insns = 0, valid_insns = 0, bad_bytes = 0;
    int is_elf = (fsz >= 52 && buf[0] == 0x7f && buf[1] == 'E' && buf[2] == 'L'
                  && buf[3] == 'F' && buf[4] == 1 && buf[5] == 1);

    if (is_elf || force_elf) {
        if (!is_elf) {
            fprintf(stderr, "bbe32dis: %s is not a 32-bit LE ELF file\n", path);
            free(buf);
            return 1;
        }
        uint32_t shoff = rd32(buf + 32);
        uint16_t shentsize = rd16(buf + 46);
        uint16_t shnum = rd16(buf + 48);
        uint16_t shstrndx = rd16(buf + 50);
        const uint8_t *shstr = NULL;
        size_t shstr_sz = 0;
        if (shstrndx < shnum && (size_t)shoff + (size_t)(shstrndx + 1) * shentsize <= (size_t)fsz) {
            const uint8_t *ss = buf + shoff + (size_t)shstrndx * shentsize;
            uint32_t ssoff = rd32(ss + 16);
            uint32_t sssz = rd32(ss + 20);
            if ((size_t)ssoff + sssz <= (size_t)fsz) {
                shstr = buf + ssoff;
                shstr_sz = sssz;
            }
        }
        for (uint16_t i = 0; i < shnum; i++) {
            if ((size_t)shoff + (size_t)(i + 1) * shentsize > (size_t)fsz)
                break;
            const uint8_t *sh = buf + shoff + (size_t)i * shentsize;
            uint32_t sh_name  = rd32(sh + 0);
            uint32_t sh_type  = rd32(sh + 4);
            uint32_t sh_flags = rd32(sh + 8);
            uint32_t sh_addr  = rd32(sh + 12);
            uint32_t sh_off   = rd32(sh + 16);
            uint32_t sh_size  = rd32(sh + 20);
            /* SHT_PROGBITS (1) && SHF_EXECINSTR (4) */
            if (sh_type == 1 && (sh_flags & 4u) && sh_size > 0
                && (size_t)sh_off + sh_size <= (size_t)fsz) {
                if (!stats_only) {
                    const char *name = (shstr && sh_name < shstr_sz)
                                     ? (const char *)(shstr + sh_name) : "";
                    printf("\nDisassembly of section %s:\n", name);
                }
                disasm_region(buf + sh_off, sh_size, sh_addr, stats_only,
                              &total_insns, &valid_insns, &bad_bytes);
            }
        }
    } else {
        disasm_region(buf, (size_t)fsz, base_va, stats_only,
                      &total_insns, &valid_insns, &bad_bytes);
    }

    if (stats_only) {
        printf("bbe32dis: total=%llu valid=%llu invalid=%llu\n",
               (unsigned long long)total_insns,
               (unsigned long long)valid_insns,
               (unsigned long long)bad_bytes);
    }

    free(buf);
    return (stats_only && bad_bytes > 0) ? 2 : 0;
}
