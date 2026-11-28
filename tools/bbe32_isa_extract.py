#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Extract the BBE32 ISA map from NXP gdb_bbe32 bfd/xtensa-modules.c.

The generated C file is Tensilica output for the S32R41 BBE32 core.  It
contains the authoritative format lengths, slot layout, opcode names and
per-slot encode patterns.  This script exports the tables for offline inspection.

Output: samples/bbe32_isa.json

Usage:
    python3 tools/bbe32_isa_extract.py /tmp/bbe32_src/xtensa-modules.c
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FORMAT_RE = re.compile(
    r'\{\s*"([A-Za-z0-9_]+)",\s*(\d+),\s*Format_\w+_encode,\s*(\d+),\s*Format_\w+_slots\s*\}')
SLOT_RE = re.compile(r'\{\s*"([A-Za-z0-9_]+)",\s*"([A-Za-z0-9_]+)",\s*(\d+),')
SLOT_LIST_RE = re.compile(r"static int Format_(\w+)_slots\[\]\s*=\s*\{([^}]*)\};")
LEN_TABLE_RE = re.compile(r"static int length_table\[256\]\s*=\s*\{([^}]*)\};", re.S)
OPCODE_RE = re.compile(
    r'\{\s*"([A-Za-z0-9_]+)",\s*ICLASS_\w+,\s*\d+,\s*(Opcode_\w+_encode_fns|0),\s*\d+,\s*[^}]+\}')
ENCODE_ARRAY_RE = re.compile(
    r"static xtensa_opcode_encode_fn\s+(Opcode_\w+_encode_fns)\[\]\s*=\s*\{([^}]*)\};", re.S)
SLOT_ENCODE_RE = re.compile(
    r"static void\s+(Opcode_\w+_Slot_\w+_encode)\s*\(xtensa_insnbuf slotbuf\)\s*"
    r"\{\s*slotbuf\[0\]\s*=\s*(0x[0-9a-fA-F]+);", re.S)
DECODER_RE = re.compile(
    r"\(insn\[(\d+)\]\s*&\s*(0x[0-9a-fA-F]+|0)\)\s*==\s*(0x[0-9a-fA-F]+|0)")


def parse_formats(text: str) -> dict:
    formats = {}
    for m in FORMAT_RE.finditer(text):
        name, length, slots = m.group(1), int(m.group(2)), int(m.group(3))
        formats[name] = {"length": length, "slot_count": slots}
    return formats


def parse_slot_lists(text: str) -> dict:
    out = {}
    for m in SLOT_LIST_RE.finditer(text):
        name = m.group(1)
        vals = [int(x.strip()) for x in m.group(2).split(",") if x.strip()]
        out[name] = vals
    return out


def parse_slots(text: str) -> list[dict]:
    # Restrict to the slots[] table.
    start = text.find("static xtensa_slot_internal slots[]")
    if start < 0:
        return []
    end = text.find("};", start)
    body = text[start:end]
    return [
        {"index": i, "name": m.group(1), "format": m.group(2), "slot_index": int(m.group(3))}
        for i, m in enumerate(SLOT_RE.finditer(body))
    ]


def parse_length_table(text: str) -> list[int]:
    m = LEN_TABLE_RE.search(text)
    if not m:
        return []
    vals = [int(x.strip(), 0) for x in m.group(1).split(",") if x.strip()]
    return vals[:256]


def parse_format_decoder(text: str) -> dict:
    start = text.find("format_decoder (const xtensa_insnbuf insn)")
    if start < 0:
        return {}
    end = text.find("return -1;", start)
    body = text[start:end]
    out = {}
    for m in re.finditer(
            r"if\s*\((.*?)\)\s*\n\s*return\s+(\d+);\s*/\*\s*([A-Za-z0-9_]+)\s*\*/",
            body, re.S):
        cond, idx, name = m.group(1), int(m.group(2)), m.group(3)
        terms = [{"word": int(w), "mask": int(mask, 0), "value": int(val, 0)}
                 for w, mask, val in DECODER_RE.findall(cond)]
        out[name] = {"format_index": idx, "terms": terms}
    return out


def parse_opcodes(text: str) -> list[dict]:
    start = text.find("static xtensa_opcode_internal opcodes[]")
    if start < 0:
        return []
    end = text.find("};", start)
    body = text[start:end]
    return [{"name": m.group(1), "encode_fns": m.group(2)}
            for m in OPCODE_RE.finditer(body)]


def parse_encode_arrays(text: str) -> dict:
    out = {}
    for m in ENCODE_ARRAY_RE.finditer(text):
        name = m.group(1)
        entries = {}
        for idx, item in enumerate(m.group(2).split(",")):
            item = item.strip()
            if re.fullmatch(r"Opcode_\w+_encode", item):
                entries[idx] = item
        out[name] = entries
    return out


def parse_slot_encodes(text: str) -> dict:
    return {m.group(1): int(m.group(2), 16) for m in SLOT_ENCODE_RE.finditer(text)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modules_c")
    ap.add_argument("-o", "--out", default="samples/bbe32_isa.json")
    args = ap.parse_args()

    text = Path(args.modules_c).read_text(errors="replace")
    formats = parse_formats(text)
    slot_lists = parse_slot_lists(text)
    slots = parse_slots(text)
    length_table = parse_length_table(text)
    decoder = parse_format_decoder(text)
    opcodes = parse_opcodes(text)
    encode_arrays = parse_encode_arrays(text)
    slot_encodes = parse_slot_encodes(text)

    for name, info in formats.items():
        idxs = slot_lists.get(name, [])
        info["slot_members"] = [
            {"index": i, "name": slots[i]["name"], "format": slots[i]["format"]}
            for i in idxs if 0 <= i < len(slots)
        ]

    resolved = {}
    for op in opcodes:
        fns = encode_arrays.get(op["encode_fns"], {})
        members = []
        for slot_idx, fn in sorted(fns.items()):
            if slot_idx >= len(slots):
                continue
            slot = slots[slot_idx]
            members.append({
                "slot_index": slot_idx,
                "slot": slot["name"],
                "format": slot["format"],
                "pattern": f"0x{slot_encodes[fn]:08X}" if fn in slot_encodes else None,
            })
        resolved[op["name"]] = members

    bbe_ops = [n for n in resolved if n.startswith("bbe_")]
    report = {
        "source": str(Path(args.modules_c)),
        "formats": formats,
        "format_decoder": decoder,
        "slots": slots,
        "length_table": length_table,
        "opcodes": resolved,
        "stats": {
            "formats": len(formats),
            "slots": len(slots),
            "opcodes": len(resolved),
            "bbe_opcodes": len(bbe_ops),
            "bbe_names": sorted(bbe_ops),
            "length_values": sorted(set(length_table)),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["stats"], indent=2))
    print(f"wrote {args.out}")

    errors = []
    if len(formats) < 15:
        errors.append(f"formats={len(formats)} expected >=15")
    if len(length_table) != 256:
        errors.append(f"length_table={len(length_table)} expected 256")
    if len(bbe_ops) < 300:
        errors.append(f"bbe_opcodes={len(bbe_ops)} expected >=300")
    if errors:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
