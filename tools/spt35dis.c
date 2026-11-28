/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Standalone NXP SPT 3.x 128-bit microcode disassembler CLI (`spt35dis`).
 */

#include "spt35/spt35_decode.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--stats] <file.bin> [base_va_hex]\n"
            "  Disassemble NXP SPT 3.x 128-bit microcode stream.\n"
            "  --stats  Print decode summary (exits 0 if all instructions decode, 2 otherwise).\n",
            prog);
}

int main(int argc, char **argv) {
    int stats_only = 0;
    const char *path = NULL;
    uint32_t base_va = 0;
    int have_va = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--stats") == 0) {
            stats_only = 1;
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
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz + 16u);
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

    uint64_t total = 0, valid = 0, invalid = 0;
    char text[256];
    for (size_t off = 0; off + 16u <= (size_t)fsz; off += 16u) {
        spt35_insn ins;
        int ok = spt35_decode_bytes(buf + off, &ins);
        total++;
        if (ok) valid++;
        else    invalid++;
        if (!stats_only) {
            spt35_format_insn(base_va + (uint32_t)off, &ins, text, sizeof(text));
            printf("%08x:\t%016llx %016llx\t%s\n",
                   base_va + (uint32_t)off,
                   (unsigned long long)ins.hi,
                   (unsigned long long)ins.lo,
                   text);
        }
    }

    if (stats_only) {
        printf("spt35dis: total=%llu valid=%llu invalid=%llu\n",
               (unsigned long long)total,
               (unsigned long long)valid,
               (unsigned long long)invalid);
    }

    free(buf);
    return (stats_only && invalid > 0) ? 2 : 0;
}
