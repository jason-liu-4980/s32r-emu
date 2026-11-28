/* SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Copyright (C) 2026 kojimako.
 *
 * Shared memory bus and inter-core event interface for NXP S32R accelerators
 * (SPT 3.x and ConnX BBE32EP + BBX).
 */
#ifndef S32R_BUS_H
#define S32R_BUS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared SysRAM / MMIO bus callback interface (mirrors tic6x-emu c6x_bus).
 * Transfers are byte-granular so both SPT PDMA (64-bit beats) and BBE32
 * loads/stores (1..32 bytes) can share one coherent address space. */
typedef struct s32r_bus {
    void *opaque;
    int (*read)(void *opaque, uint32_t addr, uint8_t *dst, size_t len);
    int (*write)(void *opaque, uint32_t addr, const uint8_t *src, size_t len);
} s32r_bus;

/* Hardware event / inter-core trigger types matching SPT 3.x encoding. */
typedef enum s32r_ev_type {
    S32R_EV_CS   = 0,  /* Command sequencer / internal */
    S32R_EV_HOST = 1,  /* Host CPU (A53 / M7) */
    S32R_EV_CSI  = 2,  /* MIPI-CSI2 chirp acquisition */
    S32R_EV_BBE  = 3,  /* ConnX BBE32EP DSP */
} s32r_ev_type;

#ifdef __cplusplus
}
#endif

#endif /* S32R_BUS_H */
