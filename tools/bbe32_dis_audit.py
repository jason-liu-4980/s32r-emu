#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Audit instruction handler coverage of any BBE32 ELF, `.a` archive, or IR TSV."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from s32r.bbe32.ir import _iter_ar_members, load_archive_member_ir, load_elf_ir, load_tsv_ir
from s32r.bbe32.vm import build_dispatch_table


def is_supported(mn: str, table: dict) -> bool:
    if mn in table:
        return True
    if "." in mn:
        prefix, _ = mn.split(".", 1)
        if prefix in ("rsr", "wsr", "xsr", "rur", "wur"):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="BBE32 ELF32 binary, .a archive, or bbe32_ir.tsv")
    ap.add_argument("--range", action="append", default=[], help="Optional START:END hex range(s) for ELF")
    args = ap.parse_args()

    insns = []
    if args.input.suffix == ".tsv":
        insns = list(load_tsv_ir(args.input).insns.values())
    elif args.input.suffix == ".a":
        members = _iter_ar_members(args.input.read_bytes())
        for mname in sorted(members):
            if mname.endswith(".o"):
                insns.extend(load_archive_member_ir(args.input, mname).insns.values())
    else:
        ranges = [tuple(int(x, 0) for x in r.split(":")) for r in args.range] or None
        insns = list(load_elf_ir(args.input, ranges=ranges).insns.values())

    table = build_dispatch_table()
    total_ops = 0
    covered_ops = 0
    missing: Counter[str] = Counter()

    for insn in insns:
        for s in insn.slots:
            total_ops += 1
            if is_supported(s.mnemonic, table):
                covered_ops += 1
            else:
                missing[s.mnemonic] += 1

    pct = (100.0 * covered_ops / total_ops) if total_ops else 0.0
    print(f"Input:        {args.input}")
    print(f"Instructions: {len(insns)} sites ({total_ops} atomic slot ops)")
    print(f"Covered:      {covered_ops}/{total_ops} ({pct:.2f}%)")
    print(f"Missing ops:  {len(missing)} distinct mnemonics")
    for mn, cnt in missing.most_common(40):
        print(f"  {mn:26s}: {cnt}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
