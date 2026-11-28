# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""In-process ctypes wrapper around C11 `libbbe32_disasm` (NXP BBE32EP + BBX)."""

from __future__ import annotations

import ctypes
from ..bus import find_native_lib

_DIS_LIB: ctypes.CDLL | None = None


def _load_disasm_lib() -> ctypes.CDLL:
    global _DIS_LIB
    if _DIS_LIB is not None:
        return _DIS_LIB
    lib = ctypes.CDLL(str(find_native_lib("libbbe32_disasm")))
    lib.bbe32_disasm_init.argtypes = []
    lib.bbe32_disasm_init.restype = ctypes.c_int
    lib.bbe32_disasm_max_length.argtypes = []
    lib.bbe32_disasm_max_length.restype = ctypes.c_int
    lib.bbe32_disasm_one.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.bbe32_disasm_one.restype = ctypes.c_int
    lib.bbe32_disasm_num_opcodes.argtypes = []
    lib.bbe32_disasm_num_opcodes.restype = ctypes.c_int
    lib.bbe32_disasm_opcode_name.argtypes = [ctypes.c_int]
    lib.bbe32_disasm_opcode_name.restype = ctypes.c_char_p
    if lib.bbe32_disasm_init() != 0:
        raise RuntimeError("bbe32_disasm_init failed")
    _DIS_LIB = lib
    return lib


def disasm_one(pc: int, data: bytes | bytearray, offset: int = 0) -> tuple[int, str, bool, int]:
    """Disassemble one BBE32 instruction or FLIX bundle at `pc` from `data[offset:]`.

    Returns `(size_bytes, text, is_valid, num_slots)`.
    """
    lib = _load_disasm_lib()
    avail = len(data) - offset
    if avail <= 0:
        return 0, "", False, 0
    chunk = bytes(data[offset : offset + min(avail, 16)])
    c_bytes = (ctypes.c_uint8 * len(chunk)).from_buffer_copy(chunk)
    out_buf = ctypes.create_string_buffer(512)
    is_valid = ctypes.c_int(0)
    nslots = ctypes.c_int(0)
    sz = int(
        lib.bbe32_disasm_one(
            pc & 0xFFFFFFFF,
            c_bytes,
            len(chunk),
            out_buf,
            len(out_buf),
            ctypes.byref(is_valid),
            ctypes.byref(nslots),
        )
    )
    return sz, out_buf.value.decode("utf-8", errors="replace"), bool(is_valid.value), int(nslots.value)


def disasm_buffer(data: bytes | bytearray, base_va: int = 0) -> list[tuple[int, int, str, bool, int]]:
    """Linearly disassemble a byte buffer into `(pc, size, text, is_valid, nslots)` tuples."""
    lib = _load_disasm_lib()
    n = len(data)
    if n == 0:
        return []
    raw = bytes(data)
    c_arr = (ctypes.c_uint8 * n).from_buffer_copy(raw)
    base_ptr = ctypes.cast(c_arr, ctypes.c_void_p).value
    assert base_ptr is not None
    out_buf = ctypes.create_string_buffer(512)
    is_valid = ctypes.c_int(0)
    nslots = ctypes.c_int(0)
    out: list[tuple[int, int, str, bool, int]] = []
    off = 0
    while off < n:
        pc = (base_va + off) & 0xFFFFFFFF
        ptr = ctypes.cast(base_ptr + off, ctypes.POINTER(ctypes.c_uint8))
        sz = int(
            lib.bbe32_disasm_one(
                pc, ptr, n - off, out_buf, len(out_buf), ctypes.byref(is_valid), ctypes.byref(nslots)
            )
        )
        if sz <= 0:
            break
        out.append((pc, sz, out_buf.value.decode("utf-8", errors="replace"), bool(is_valid.value), int(nslots.value)))
        off += sz
    return out
