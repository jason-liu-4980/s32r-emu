# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Dual-core NXP S32R41 / S32R45 Co-Simulation harness (SPT 3.5 + BBE32EP)."""

from __future__ import annotations

import struct
from typing import Callable

from .bbe32 import Bbe32Vm
from .bus import S32rBus
from .spt35 import Spt35Vm

# Default S32R41 memory map profiles
PROFILES: dict[str, dict[str, int]] = {
    "s32r41": {
        "sysram_base": 0x33C00000,
        "oram_window": 0x33E00000,  # 32,768 cells * 8 B (s32 re, s32 im) = 256 KiB MMIO view
        "bbe_dram0":   0x24100000,
        "bbe_iram":    0x24140000,
    },
    "s32r45": {
        "sysram_base": 0x34000000,
        "oram_window": 0x34400000,
        "bbe_dram0":   0x24100000,
        "bbe_iram":    0x24140000,
    },
    "saf85xx": {
        "sysram_base": 0x33C00000,
        "oram_window": 0x33E00000,
        "bbe_dram0":   0x24100000,
        "bbe_iram":    0x24140000,
    },
}


class S32rSystem:
    """Coherent SPT 3.5 + BBE32EP co-simulation system on a shared `S32rBus`.

    Features:
      - Shared byte-addressable SysRAM (SPT PDMA writes are immediately visible to BBE32).
      - Live ORAM MMIO window (`oram_window`): BBE32 reads/writes SPT ORAM cells directly
        as packed `(int32_t re, int32_t im)` pairs (8 bytes per cell, 256 KiB total).
      - SPT `dsp` opcode (`0x2E`) callback routing directly into BBE32 command handlers.
    """

    def __init__(self, profile: str = "s32r41", *, sysram_be: bool = False) -> None:
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(PROFILES)}")
        self.profile = profile
        self.mem_map = dict(PROFILES[profile])
        self.bus = S32rBus()
        self.spt = Spt35Vm(bus=self.bus, sysram_be=sysram_be)
        self.bbe = Bbe32Vm(bus=self.bus)
        self._dsp_handlers: dict[int, Callable[[S32rSystem, int], None]] = {}
        self._default_dsp_handler: Callable[[S32rSystem, int], None] | None = None

        # Expose SPT ORAM (32K cells x 8 B = 256 KiB) as live MMIO window on shared bus
        self.bus.add_mmio(
            self.mem_map["oram_window"],
            Spt35Vm.ORAM_CELLS * 8,
            self._oram_mmio_read,
            self._oram_mmio_write,
        )
        self.spt.on_dsp = self._on_spt_dsp

    def close(self) -> None:
        self.bbe.close()
        self.spt.close()

    def __enter__(self) -> "S32rSystem":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def register_dsp_handler(
        self, cmd_id: int | None, fn: Callable[["S32rSystem", int], None]
    ) -> None:
        """Register a handler invoked when SPT executes `dsp #cmd`."""
        if cmd_id is None:
            self._default_dsp_handler = fn
        else:
            self._dsp_handlers[cmd_id] = fn

    def _on_spt_dsp(self, _vm: Spt35Vm, cmd63: int) -> int:
        fn = self._dsp_handlers.get(cmd63, self._default_dsp_handler)
        if fn is not None:
            fn(self, cmd63)
        return 0

    def _oram_mmio_read(self, off: int, length: int) -> bytes:
        out = bytearray(length)
        pos = 0
        while pos < length:
            cur = off + pos
            cell = (cur >> 3) & (Spt35Vm.ORAM_CELLS - 1)
            sub = cur & 7
            raw8 = struct.pack("<ii", int(self.spt.oram_re[cell]), int(self.spt.oram_im[cell]))
            chunk = min(length - pos, 8 - sub)
            out[pos : pos + chunk] = raw8[sub : sub + chunk]
            pos += chunk
        return bytes(out)

    def _oram_mmio_write(self, off: int, data: bytes) -> None:
        pos = 0
        length = len(data)
        while pos < length:
            cur = off + pos
            cell = (cur >> 3) & (Spt35Vm.ORAM_CELLS - 1)
            sub = cur & 7
            raw8 = bytearray(struct.pack("<ii", int(self.spt.oram_re[cell]), int(self.spt.oram_im[cell])))
            chunk = min(length - pos, 8 - sub)
            raw8[sub : sub + chunk] = data[pos : pos + chunk]
            re, im = struct.unpack("<ii", raw8)
            self.spt.oram_re[cell] = max(-0x800000, min(0x7FFFFF, re))
            self.spt.oram_im[cell] = max(-0x800000, min(0x7FFFFF, im))
            pos += chunk
