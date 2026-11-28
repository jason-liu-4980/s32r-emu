# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Sparse paged 32-bit LE memory for Bbe32Vm (standalone or backed by shared S32rBus)."""

from __future__ import annotations

import struct
from typing import Callable

from ..bus import S32rBus


class MemoryFaultError(RuntimeError):
    """Raised on unmapped or out-of-bounds memory accesses when strict mode is enabled."""


PAGE_SHIFT = 12
PAGE_SIZE = 1 << PAGE_SHIFT
PAGE_MASK = PAGE_SIZE - 1


class Memory:
    """Sparse 4 KiB-paged 32-bit memory space, optionally sharing a coherent `S32rBus`."""

    def __init__(self, *, strict: bool = False, bus: S32rBus | None = None):
        self.strict = strict
        self._bus = bus
        self._pages: dict[int, bytearray] = {}
        self._regions: list[tuple[int, int, str]] = []
        self._write_hooks: list[tuple[int, int, Callable[[int, bytes], None]]] = []

    def map_ram(self, base: int, size: int, name: str = "ram", fill: int = 0) -> None:
        base &= 0xFFFFFFFF
        end = base + size
        self._regions.append((base, end, name))
        if self._bus is not None:
            if fill != 0 and size > 0:
                self._bus.write(base, bytes([fill & 0xFF]) * size)
            return
        first_page = base >> PAGE_SHIFT
        last_page = (end - 1) >> PAGE_SHIFT if size > 0 else first_page
        for pg in range(first_page, last_page + 1):
            if pg not in self._pages:
                self._pages[pg] = bytearray(PAGE_SIZE)
        if fill != 0 and size > 0:
            self.write_bytes(base, bytes([fill & 0xFF]) * size)

    def add_write_watchpoint(
        self, start: int, end_excl: int, cb: Callable[[int, bytes], None]
    ) -> None:
        if self._bus is not None:
            self._bus.watch_writes(start, max(start, end_excl - 1), cb)
            return
        self._write_hooks.append((start & 0xFFFFFFFF, end_excl & 0xFFFFFFFF, cb))

    def _get_page(self, pg: int, create: bool) -> bytearray:
        buf = self._pages.get(pg)
        if buf is None:
            if self.strict:
                raise MemoryFaultError(f"Unmapped memory access at page 0x{pg << PAGE_SHIFT:08X}")
            buf = bytearray(PAGE_SIZE)
            if create:
                self._pages[pg] = buf
        return buf

    def read_bytes(self, addr: int, size: int) -> bytes:
        addr &= 0xFFFFFFFF
        if size == 0:
            return b""
        if self._bus is not None:
            return self._bus.read(addr, size)
        pg = addr >> PAGE_SHIFT
        off = addr & PAGE_MASK
        if off + size <= PAGE_SIZE:
            buf = self._pages.get(pg)
            if buf is None:
                if self.strict:
                    raise MemoryFaultError(f"Unmapped read @ 0x{addr:08X} ({size} B)")
                return bytes(size)
            return bytes(buf[off : off + size])
        out = bytearray(size)
        pos = 0
        cur = addr
        while pos < size:
            pg = cur >> PAGE_SHIFT
            off = cur & PAGE_MASK
            chunk = min(size - pos, PAGE_SIZE - off)
            buf = self._pages.get(pg)
            if buf is None:
                if self.strict:
                    raise MemoryFaultError(f"Unmapped read @ 0x{cur:08X} ({chunk} B)")
            else:
                out[pos : pos + chunk] = buf[off : off + chunk]
            pos += chunk
            cur = (cur + chunk) & 0xFFFFFFFF
        return bytes(out)

    def write_bytes(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        addr &= 0xFFFFFFFF
        size = len(data)
        if size == 0:
            return
        if self._bus is not None:
            self._bus.write(addr, data)
            return
        if self._write_hooks:
            end = addr + size
            raw = bytes(data)
            for ws, we, cb in self._write_hooks:
                if addr < we and end > ws:
                    cb(addr, raw)
        pg = addr >> PAGE_SHIFT
        off = addr & PAGE_MASK
        if off + size <= PAGE_SIZE:
            buf = self._get_page(pg, create=True)
            buf[off : off + size] = data
            return
        pos = 0
        cur = addr
        mv = memoryview(data)
        while pos < size:
            pg = cur >> PAGE_SHIFT
            off = cur & PAGE_MASK
            chunk = min(size - pos, PAGE_SIZE - off)
            buf = self._get_page(pg, create=True)
            buf[off : off + chunk] = mv[pos : pos + chunk]
            pos += chunk
            cur = (cur + chunk) & 0xFFFFFFFF

    def read_u8(self, addr: int) -> int:
        return self.read_bytes(addr, 1)[0]

    def read_s8(self, addr: int) -> int:
        v = self.read_u8(addr)
        return v - 256 if v & 0x80 else v

    def read_u16(self, addr: int) -> int:
        return struct.unpack("<H", self.read_bytes(addr, 2))[0]

    def read_s16(self, addr: int) -> int:
        return struct.unpack("<h", self.read_bytes(addr, 2))[0]

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read_bytes(addr, 4))[0]

    def read_s32(self, addr: int) -> int:
        return struct.unpack("<i", self.read_bytes(addr, 4))[0]

    def read_f32(self, addr: int) -> float:
        return struct.unpack("<f", self.read_bytes(addr, 4))[0]

    def write_u8(self, addr: int, val: int) -> None:
        self.write_bytes(addr, bytes([val & 0xFF]))

    def write_u16(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<H", val & 0xFFFF))

    def write_u32(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<I", val & 0xFFFFFFFF))

    def write_f32(self, addr: int, val: float) -> None:
        self.write_bytes(addr, struct.pack("<f", val))

    def snapshot(self) -> dict[int, bytes]:
        if self._bus is not None:
            return self._bus.snapshot()
        return {pg: bytes(buf) for pg, buf in self._pages.items()}

    def restore(self, snap: dict[int, bytes]) -> None:
        if self._bus is not None:
            self._bus.restore(snap)
            return
        self._pages = {pg: bytearray(data) for pg, data in snap.items()}
