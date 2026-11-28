#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""IDAPython helper to annotate NXP SPT 3.x 128-bit microcode blobs in an IDB.

Usage in IDA:
  1. File -> Script file... -> select `ida_spt35_annotate.py`
  2. Or call `annotate_spt35_range(start_ea, end_ea)` from the IDA Python console.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from s32r.bus import find_native_lib


def _load_decoder():
    lib = ctypes.CDLL(str(find_native_lib("libspt35")))

    class SptInsnC(ctypes.Structure):
        _fields_ = [
            ("lo", ctypes.c_uint64),
            ("hi", ctypes.c_uint64),
            ("opcode", ctypes.c_uint8),
            ("valid", ctypes.c_uint8),
        ]

    lib.spt35_decode_bytes.argtypes = [ctypes.c_char_p, ctypes.POINTER(SptInsnC)]
    lib.spt35_decode_bytes.restype = ctypes.c_int
    lib.spt35_format_insn.argtypes = [ctypes.c_uint32, ctypes.POINTER(SptInsnC), ctypes.c_char_p, ctypes.c_size_t]
    lib.spt35_format_insn.restype = ctypes.c_int
    return lib, SptInsnC


def annotate_spt35_range(start_ea: int, end_ea: int) -> int:
    """Decode every 16-byte SPT 3.x instruction in [start_ea, end_ea) and attach IDA comments."""
    import ida_bytes
    import idc

    lib, SptInsnC = _load_decoder()
    buf = ctypes.create_string_buffer(256)
    count = 0
    for ea in range(start_ea, end_ea, 16):
        raw = ida_bytes.get_bytes(ea, 16)
        if not raw or len(raw) < 16:
            break
        ins = SptInsnC()
        lib.spt35_decode_bytes(raw, ctypes.byref(ins))
        lib.spt35_format_insn(ea & 0xFFFFFFFF, ctypes.byref(ins), buf, len(buf))
        text = buf.value.decode("utf-8", errors="replace")
        ida_bytes.del_items(ea, ida_bytes.DELIT_SIMPLE, 16)
        ida_bytes.create_oword(ea, 16)
        idc.set_cmt(ea, f"SPT35: {text}", 0)
        count += 1
    print(f"ida_spt35_annotate: annotated {count} instructions in 0x{start_ea:08X}..0x{end_ea:08X}")
    return count


if __name__ == "__main__":
    try:
        import ida_kernwin

        s = ida_kernwin.ask_addr(0, "SPT 3.5 start EA")
        e = ida_kernwin.ask_addr(s + 0x100 if s is not None else 0, "SPT 3.5 end EA")
        if s is not None and e is not None and e > s:
            annotate_spt35_range(s, e)
    except ImportError:
        print("Run this script inside IDA Pro (File -> Script file...).")
