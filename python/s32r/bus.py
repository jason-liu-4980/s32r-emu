# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Shared memory bus and inter-core event routing for NXP S32R accelerators."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Callable

import numpy as np


def find_native_lib(name: str) -> Path:
    """Locate a built shared library (libspt35.so / libbbe32_disasm.so)."""
    env_dir = os.environ.get("S32R_BUILD")
    candidates: list[Path] = []
    if env_dir:
        p = Path(env_dir)
        candidates.extend([p / f"{name}.so", p / f"{name}.dylib"])
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_root / "build" / f"{name}.so",
        repo_root / "build" / f"{name}.dylib",
        Path(__file__).resolve().parent / f"{name}.so",
        Path(__file__).resolve().parent / f"{name}.dylib",
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Native library '{name}' not found. Run `make` in {repo_root} or set S32R_BUILD."
    )


_BUS_READ_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t
)
_BUS_WRITE_CB = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t
)


class S32rBusC(ctypes.Structure):
    _fields_ = [
        ("opaque", ctypes.c_void_p),
        ("read", _BUS_READ_CB),
        ("write", _BUS_WRITE_CB),
    ]


class S32rBus:
    """Sparse 4 KiB-paged shared SysRAM + optional MMIO / ORAM windows.

    Both C11 `libspt35` (via `S32rBusC` callbacks) and Python `Bbe32Vm`
    share this single coherent byte-addressable bus.
    """

    PAGE_SIZE = 4096
    PAGE_MASK = PAGE_SIZE - 1

    def __init__(self) -> None:
        self._pages: dict[int, bytearray] = {}
        self._mmio: list[tuple[int, int, Callable[[int, int], bytes], Callable[[int, bytes], None]]] = []
        self._write_watches: list[tuple[int, int, Callable[[int, bytes], None]]] = []
        self._c_read_cb = _BUS_READ_CB(self._c_read)
        self._c_write_cb = _BUS_WRITE_CB(self._c_write)
        self._c_bus = S32rBusC(None, self._c_read_cb, self._c_write_cb)

    @property
    def c_bus(self) -> S32rBusC:
        return self._c_bus

    def add_mmio(
        self,
        base: int,
        size: int,
        on_read: Callable[[int, int], bytes],
        on_write: Callable[[int, bytes], None],
    ) -> None:
        self._mmio.append((base & 0xFFFFFFFF, (base + size) & 0xFFFFFFFF, on_read, on_write))

    def watch_writes(self, lo: int, hi: int, fn: Callable[[int, bytes], None]) -> None:
        self._write_watches.append((lo & 0xFFFFFFFF, hi & 0xFFFFFFFF, fn))

    def _get_page(self, page_base: int, create: bool = False) -> bytearray | None:
        pg = self._pages.get(page_base)
        if pg is None and create:
            pg = bytearray(self.PAGE_SIZE)
            self._pages[page_base] = pg
        return pg

    def read(self, addr: int, length: int) -> bytes:
        addr &= 0xFFFFFFFF
        if length == 0:
            return b""
        for lo, hi, on_read, _ in self._mmio:
            if lo <= addr and addr + length <= hi:
                return on_read(addr - lo, length)
        out = bytearray(length)
        pos = 0
        while pos < length:
            cur = (addr + pos) & 0xFFFFFFFF
            pbase = cur & ~self.PAGE_MASK
            poff = cur & self.PAGE_MASK
            chunk = min(length - pos, self.PAGE_SIZE - poff)
            pg = self._pages.get(pbase)
            if pg is not None:
                out[pos : pos + chunk] = pg[poff : poff + chunk]
            pos += chunk
        return bytes(out)

    def write(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        addr &= 0xFFFFFFFF
        raw = bytes(data)
        length = len(raw)
        if length == 0:
            return
        for lo, hi, _, on_write in self._mmio:
            if lo <= addr and addr + length <= hi:
                on_write(addr - lo, raw)
                self._fire_watches(addr, raw)
                return
        pos = 0
        while pos < length:
            cur = (addr + pos) & 0xFFFFFFFF
            pbase = cur & ~self.PAGE_MASK
            poff = cur & self.PAGE_MASK
            chunk = min(length - pos, self.PAGE_SIZE - poff)
            pg = self._get_page(pbase, create=True)
            assert pg is not None
            pg[poff : poff + chunk] = raw[pos : pos + chunk]
            pos += chunk
        self._fire_watches(addr, raw)

    def _fire_watches(self, addr: int, raw: bytes) -> None:
        if not self._write_watches:
            return
        a0 = addr
        a1 = addr + len(raw) - 1
        for lo, hi, fn in self._write_watches:
            if a1 >= lo and a0 <= hi:
                fn(addr, raw)

    def _c_read(self, _opaque: int, addr: int, dst_ptr: ctypes.POINTER(ctypes.c_uint8), length: int) -> int:
        data = self.read(int(addr), int(length))
        ctypes.memmove(dst_ptr, data, length)
        return 0

    def _c_write(self, _opaque: int, addr: int, src_ptr: ctypes.POINTER(ctypes.c_uint8), length: int) -> int:
        data = ctypes.string_at(src_ptr, int(length))
        self.write(int(addr), data)
        return 0

    def read_u32(self, addr: int) -> int:
        return int.from_bytes(self.read(addr, 4), "little")

    def write_u32(self, addr: int, val: int) -> None:
        self.write(addr, (val & 0xFFFFFFFF).to_bytes(4, "little"))

    def read_array(self, addr: int, count: int, dtype) -> np.ndarray:
        dt = np.dtype(dtype)
        return np.frombuffer(self.read(addr, count * dt.itemsize), dtype=dt).copy()

    def write_array(self, addr: int, arr: np.ndarray) -> None:
        self.write(addr, np.ascontiguousarray(arr).tobytes())

    def snapshot(self) -> dict[int, bytes]:
        return {k: bytes(v) for k, v in self._pages.items()}

    def restore(self, snap: dict[int, bytes]) -> None:
        self._pages = {k: bytearray(v) for k, v in snap.items()}
