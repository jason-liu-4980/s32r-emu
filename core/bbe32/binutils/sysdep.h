/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Minimal freestanding shim for compiling verbatim GNU Binutils xtensa-isa.c
 * and xtensa-modules.c without autotools or libbfd. */
#ifndef S32R_BBE32_SYSDEP_H
#define S32R_BBE32_SYSDEP_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>

#ifndef ATTRIBUTE_UNUSED
#if defined(__GNUC__) || defined(__clang__)
#define ATTRIBUTE_UNUSED __attribute__((__unused__))
#else
#define ATTRIBUTE_UNUSED
#endif
#endif

#ifndef PARAMS
#define PARAMS(x) x
#endif

#ifndef _
#define _(s) (s)
#endif

typedef uint32_t uint32;
typedef int32_t  int32;
typedef uint64_t uint64;
typedef int64_t  int64;
typedef uint8_t  bfd_byte;
typedef uint32_t bfd_vma;
typedef int      bfd_boolean;

#ifndef TRUE
#define TRUE  1
#define FALSE 0
#endif

static inline void *bfd_malloc(size_t sz) {
    return malloc(sz ? sz : 1);
}

#define filename_cmp strcmp

#endif
