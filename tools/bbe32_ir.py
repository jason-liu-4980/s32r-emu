#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Generate a BBE32 listing TSV (`bbe32_ir.tsv`) for Ghidra/IDA using native `libbbe32_disasm`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from s32r.bbe32.disasm import disasm_buffer
from s32r.bbe32.ir import parse_elf32_segments


def parse_range(value: str) -> tuple[int, int]:
    try:
        start, end = (int(address, 0) for address in value.split(":"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected START:END (e.g. 0x24140000:0x24140100)") from None
    if not 0 <= start < end:
        raise argparse.ArgumentTypeError("expected 0 <= START < END")
    return start, end


def disassemble_elf(elf_path: Path, ranges: list[tuple[int, int]] | None = None) -> list[tuple[int, int, str, str, str, str]]:
    segs, _syms, exec_secs = parse_elf32_segments(elf_path.read_bytes())
    sources = exec_secs or segs
    rows: list[tuple[int, int, str, str, str, str]] = []

    def _emit_region(va: int, raw: bytes) -> None:
        for pc, sz, text, valid, nslots in disasm_buffer(raw, va):
            t = " ".join(text.split())
            ins_bytes = raw[pc - va : pc - va + sz]
            mnemonic = t.split(maxsplit=1)[0] if t else ""
            if not valid or mnemonic.startswith("."):
                kind = "data"
            elif nslots > 1 or t.startswith("{"):
                kind = mnemonic = "bundle"
            else:
                kind = "insn"
            rows.append((pc, sz, kind, mnemonic, t, ins_bytes.hex()))

    if ranges:
        for start, end in ranges:
            found = False
            for s_va, s_data, _ in sources:
                if s_va <= start < s_va + len(s_data):
                    c_end = min(end, s_va + len(s_data))
                    _emit_region(start, s_data[start - s_va : c_end - s_va])
                    found = True
                    break
            if not found:
                raise SystemExit(f"Range {start:#x}:{end:#x} not found in {elf_path}")
    else:
        for s_va, s_data, _ in sources:
            _emit_region(s_va, s_data)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path, help="BBE32 ELF32 executable")
    parser.add_argument("-o", "--outdir", type=Path, default=Path("."))
    parser.add_argument(
        "--range",
        action="append",
        type=parse_range,
        metavar="START:END",
        help="decode from START up to END (exclusive), repeatable",
    )
    args = parser.parse_args()

    ranges = None
    if args.range:
        ranges = sorted(args.range)
        if any(end > next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:])):
            parser.error("--range intervals overlap")

    rows = disassemble_elf(args.elf, ranges)
    if not rows:
        parser.exit(1, f"No disassembled rows in {args.elf}\n")

    args.outdir.mkdir(parents=True, exist_ok=True)
    out_path = args.outdir / "bbe32_ir.tsv"
    with out_path.open("w", encoding="utf-8") as stream:
        for address, size, kind, mnemonic, text, raw_hex in sorted(rows):
            stream.write(f"{address:X}\t{size}\t{kind}\t{mnemonic}\t\t{text}\t{raw_hex}\n")
    print(f"{out_path}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
