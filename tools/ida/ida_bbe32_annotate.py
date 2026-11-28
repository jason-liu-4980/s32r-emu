# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Import the NXP BBE32 listing into the current IDA database."""

import os
from pathlib import Path

import ida_auto
import ida_bytes
import ida_kernwin
import ida_ua


def read_rows(path):
    rows = []
    previous_end = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) not in (6, 7):
                raise ValueError(f"Invalid TSV row {line_number}")
            address, length, kind, mnemonic, _, text = fields[:6]
            ea, size = int(address, 16), int(length)
            if size < 1 or ea < previous_end:
                raise ValueError(f"Invalid or overlapping row at {ea:#x}")
            actual = ida_bytes.get_bytes(ea, size)
            if actual is None or len(actual) != size:
                raise ValueError(f"IR row outside initialized memory at {ea:#x}")
            if len(fields) == 7 and actual != bytes.fromhex(fields[6]):
                raise ValueError(f"IR bytes differ at {ea:#x}")
            opaque = kind != "insn" or mnemonic.startswith(("bbe_", "bbx_"))
            rows.append((ea, size, opaque, text))
            previous_end = ea + size
    if not rows:
        raise ValueError(f"Empty IR: {path}")
    return rows


def annotate(path):
    rows = read_rows(path)
    ida_auto.auto_wait()
    opaque_count = 0
    for ea, size, opaque, text in rows:
        flags = ida_bytes.get_full_flags(ea)
        if not opaque and not (ida_bytes.is_code(flags) and ida_bytes.get_item_size(ea) == size):
            ida_ua.create_insn(ea)
            flags = ida_bytes.get_full_flags(ea)
        if opaque or not (ida_bytes.is_code(flags) and ida_bytes.get_item_size(ea) == size):
            if not (ida_bytes.is_data(flags) and ida_bytes.get_item_size(ea) == size):
                if not ida_bytes.create_byte(ea, size, force=True):
                    raise RuntimeError(f"Cannot create {size}-byte data at {ea:#x}")
            opaque_count += 1
        if not ida_bytes.set_cmt(ea, "BBE32: " + text, False):
            raise RuntimeError(f"Cannot write listing comment at {ea:#x}")
    ida_kernwin.msg(f"BBE32 import: sites={len(rows)} opaque={opaque_count}\n")


if __name__ == "__main__":
    ir_path = globals().get("BBE32_IR_PATH") or os.environ.get("BBE32_IR")
    if not ir_path:
        ir_path = ida_kernwin.ask_file(False, "*.tsv", "Select BBE32 listing TSV")
    if ir_path:
        annotate(ir_path)
