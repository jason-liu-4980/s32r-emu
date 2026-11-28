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
            "Usage: %s [options] <file.bin> [base_va]\n"
            "  Disassemble NXP SPT 3.x 128-bit microcode stream.\n"
            "  --stats       Print decode summary (exits 0 if all instructions decode, 2 otherwise).\n"
            "  --pspt        Emit lossless, re-assemblable `.pspt` source with branch labels.\n"
            "  --no-sym      Disable OR_/TR_/WR_ address symbolization (with --pspt).\n"
            "  --comments    Append `; 0xVA: HI LO` annotations (with --pspt).\n"
            "  --no-header   Omit `.include` header directives (with --pspt).\n"
            "  --split-stop  Insert blank line after `stop` instructions (with --pspt).\n"
            "  -o <file>     Write output to <file> instead of stdout.\n",
            prog);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int has_u32(const uint32_t *arr, size_t n, uint32_t key) {
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] == key) return 1;
        if (arr[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

int main(int argc, char **argv) {
    int stats_only = 0;
    int pspt_mode  = 0;
    int sym_addrs  = 1;
    int comments   = 0;
    int no_header  = 0;
    int split_stop = 0;
    const char *path = NULL;
    const char *out_path = NULL;
    uint32_t base_va = 0u;
    int have_va = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--stats") == 0) {
            stats_only = 1;
        } else if (strcmp(argv[i], "--pspt") == 0) {
            pspt_mode = 1;
        } else if (strcmp(argv[i], "--no-sym") == 0) {
            sym_addrs = 0;
        } else if (strcmp(argv[i], "--comments") == 0) {
            comments = 1;
        } else if (strcmp(argv[i], "--no-header") == 0) {
            no_header = 1;
        } else if (strcmp(argv[i], "--split-stop") == 0) {
            split_stop = 1;
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 1;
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

    FILE *out = stdout;
    if (out_path) {
        out = fopen(out_path, "w");
        if (!out) {
            perror(out_path);
            free(buf);
            return 1;
        }
    }

    size_t n_insns = (size_t)fsz / 16u;
    uint64_t total = 0, valid = 0, invalid = 0;
    char text[512];

    if (pspt_mode && !stats_only) {
        /* Pass 1: collect sorted unique in-range 16-byte-aligned JUMP target VAs */
        uint32_t *labels = NULL;
        size_t n_labels = 0u, cap_labels = 0u;
        uint32_t end_va = base_va + (uint32_t)(n_insns * 16u);
        for (size_t idx = 0; idx < n_insns; idx++) {
            spt35_insn ins;
            spt35_decode_bytes(buf + idx * 16u, &ins);
            if (ins.opcode == SPT35_OP_JUMP) {
                uint32_t va = base_va + (uint32_t)(idx * 16u);
                uint32_t rel = (uint32_t)spt35_bits(&ins, 63u, 32u);
                uint32_t tgt = va + rel;
                if (tgt >= base_va && tgt < end_va && ((tgt - base_va) & 15u) == 0u) {
                    if (n_labels == cap_labels) {
                        cap_labels = cap_labels ? (cap_labels * 2u) : 64u;
                        uint32_t *nl = (uint32_t *)realloc(labels, cap_labels * sizeof(uint32_t));
                        if (!nl) {
                            free(labels);
                            free(buf);
                            if (out != stdout) fclose(out);
                            return 1;
                        }
                        labels = nl;
                    }
                    labels[n_labels++] = tgt;
                }
            }
        }
        if (n_labels > 1u) {
            qsort(labels, n_labels, sizeof(uint32_t), cmp_u32);
            size_t w = 1u;
            for (size_t r = 1u; r < n_labels; r++) {
                if (labels[r] != labels[w - 1u])
                    labels[w++] = labels[r];
            }
            n_labels = w;
        }

        if (!no_header) {
            fprintf(out, ".include \"oram.inc\"\n");
            fprintf(out, ".include \"tram.inc\"\n");
            fprintf(out, ".include \"wr.inc\"\n\n");
        }

        /* Pass 2: emit lossless re-assemblable `.pspt` lines */
        char jlbl[32];
        for (size_t idx = 0; idx < n_insns; idx++) {
            uint32_t va = base_va + (uint32_t)(idx * 16u);
            spt35_insn ins;
            spt35_decode_bytes(buf + idx * 16u, &ins);
            if (has_u32(labels, n_labels, va))
                fprintf(out, "L_%08x:\n", va);

            const char *lbl_arg = NULL;
            if (ins.opcode == SPT35_OP_JUMP) {
                uint32_t tgt = va + (uint32_t)spt35_bits(&ins, 63u, 32u);
                if (has_u32(labels, n_labels, tgt)) {
                    snprintf(jlbl, sizeof(jlbl), "L_%08x", tgt);
                    lbl_arg = jlbl;
                }
            }

            spt35_pspt_opts opts = { sym_addrs, lbl_arg };
            int unk = 0;
            spt35_format_pspt(va, &ins, &opts, text, sizeof(text), &unk);
            if (unk) {
                fprintf(out, "    .word128 0x%016llx, 0x%016llx",
                        (unsigned long long)ins.hi, (unsigned long long)ins.lo);
                if (comments)
                    fprintf(out, " ; 0x%08x: %s", va, text);
                fputc('\n', out);
            } else if (comments) {
                fprintf(out, "    %-68s ; 0x%08x: %016llx %016llx\n",
                        text, va, (unsigned long long)ins.hi, (unsigned long long)ins.lo);
            } else {
                fprintf(out, "    %s\n", text);
            }
            if (split_stop && ins.opcode == SPT35_OP_STOP && idx + 1u < n_insns)
                fputc('\n', out);
        }
        free(labels);
    } else {
        for (size_t off = 0; off + 16u <= (size_t)fsz; off += 16u) {
            spt35_insn ins;
            int ok = spt35_decode_bytes(buf + off, &ins);
            total++;
            if (ok) valid++;
            else    invalid++;
            if (!stats_only) {
                spt35_format_insn(base_va + (uint32_t)off, &ins, text, sizeof(text));
                fprintf(out, "%08x:\t%016llx %016llx\t%s\n",
                        base_va + (uint32_t)off,
                        (unsigned long long)ins.hi,
                        (unsigned long long)ins.lo,
                        text);
            }
        }
        if (stats_only) {
            fprintf(out, "spt35dis: total=%llu valid=%llu invalid=%llu\n",
                    (unsigned long long)total,
                    (unsigned long long)valid,
                    (unsigned long long)invalid);
        }
    }

    if (out != stdout)
        fclose(out);
    free(buf);
    return (stats_only && invalid > 0) ? 2 : 0;
}
