# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Native in-process IR loader and ELF32 / `.a` archive linker for BBE32EP + BBX."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .disasm import disasm_buffer, disasm_one
from .native import apply_slot_reloc

_TARGET_COMMENT = re.compile(r"\s*<[^>]*>\s*$")


@dataclass(slots=True)
class SlotOp:
    """One atomic operation inside a scalar instruction or FLIX bundle slot."""

    mnemonic: str
    operands: tuple[str, ...]
    raw_text: str


@dataclass(slots=True)
class Instruction:
    """One decoded Xtensa/FLIX instruction or bundle at a given PC."""

    pc: int
    size: int
    next_pc: int
    is_bundle: bool
    slots: tuple[SlotOp, ...]
    text: str


@dataclass
class Program:
    """Loaded BBE32 program: PC-indexed IR instructions, symbols, and loadable memory images."""

    insns: dict[int, Instruction] = field(default_factory=dict)
    symbols: dict[str, int] = field(default_factory=dict)
    segments: list[tuple[int, bytes, str]] = field(default_factory=list)

    def add_insn(self, insn: Instruction) -> None:
        self.insns[insn.pc] = insn


def parse_slot_text(slot_text: str) -> SlotOp:
    """Parse one instruction slot (e.g., 'bbe_lvnx16_ip v1, a3, 32') into a SlotOp."""
    clean = _TARGET_COMMENT.sub("", slot_text.strip())
    clean = re.sub(r"\s*<[^>]+>", "", clean).strip()
    parts = clean.split(None, 1)
    if not parts:
        return SlotOp("nop", (), "")
    mn = parts[0].lower()
    if len(parts) == 1:
        return SlotOp(mn, (), clean)
    ops = tuple(op.strip() for op in parts[1].split(",") if op.strip())
    return SlotOp(mn, ops, clean)


def parse_instruction_line(pc: int, size: int, text: str) -> Instruction:
    """Parse either a single instruction or a '{ op0; op1; ... }' FLIX bundle."""
    t = " ".join(text.split())
    if t.startswith("{") and t.endswith("}"):
        inner = t[1:-1].strip()
        raw_slots = [s.strip() for s in inner.split(";") if s.strip()]
        slots = tuple(parse_slot_text(s) for s in raw_slots)
        return Instruction(pc=pc, size=size, next_pc=pc + size, is_bundle=True, slots=slots, text=t)
    slot = parse_slot_text(t)
    return Instruction(pc=pc, size=size, next_pc=pc + size, is_bundle=False, slots=(slot,), text=t)


def decode_one_bytes(pc: int, data: bytes | bytearray, offset: int = 0) -> Instruction | None:
    sz, text, valid, _nslots = disasm_one(pc, data, offset)
    if not valid or sz <= 0:
        return None
    return parse_instruction_line(pc, sz, text)


def parse_elf32_segments(
    elf_bytes: bytes,
) -> tuple[list[tuple[int, bytes, str]], dict[str, int], list[tuple[int, bytes, str]]]:
    """Pure-Python ELF32-LE parser returning `(load_segments, symbols, exec_sections)`."""
    if elf_bytes[:4] != b"\x7fELF" or elf_bytes[4] != 1 or elf_bytes[5] != 1:
        raise ValueError("Expected ELF32 little-endian binary")
    (
        _e_type, _e_mach, _e_ver, _e_entry, e_phoff, e_shoff, _flags, _ehsz,
        e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx,
    ) = struct.unpack_from("<HHIIIIIHHHHHH", elf_bytes, 16)

    segments: list[tuple[int, bytes, str]] = []
    exec_secs: list[tuple[int, bytes, str]] = []
    symbols: dict[str, int] = {}

    sections = []
    if e_shoff and e_shnum:
        for i in range(e_shnum):
            sections.append(struct.unpack_from("<IIIIIIIIII", elf_bytes, e_shoff + i * e_shentsize))
        shstr_off = sections[e_shstrndx][4]
        shstr_sz = sections[e_shstrndx][5]
        shstr = elf_bytes[shstr_off : shstr_off + shstr_sz]

        def get_str(tbl: bytes, idx: int) -> str:
            end = tbl.find(b"\x00", idx)
            return tbl[idx:end].decode("utf-8", errors="replace")

        for sh in sections:
            sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, _info, _align, sh_entsize = sh
            if sh_type == 2 and sh_entsize >= 16:  # SHT_SYMTAB
                str_sh = sections[sh_link]
                strtab = elf_bytes[str_sh[4] : str_sh[4] + str_sh[5]]
                for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                    st_name, st_val, _sz, _info2, _other, st_shndx = struct.unpack_from("<IIIBBH", elf_bytes, pos)
                    if st_name and st_shndx != 0:
                        nm = get_str(strtab, st_name)
                        if nm:
                            symbols[nm] = st_val
            if sh_type == 1 and (sh_flags & 4) and sh_size > 0:  # SHT_PROGBITS & SHF_EXECINSTR
                exec_secs.append((sh_addr, elf_bytes[sh_offset : sh_offset + sh_size], get_str(shstr, sh_name)))

        if e_phoff and e_phnum:
            for i in range(e_phnum):
                p_type, p_offset, p_vaddr, _pa, p_filesz, p_memsz, _fl, _al = struct.unpack_from(
                    "<IIIIIIII", elf_bytes, e_phoff + i * e_phentsize
                )
                if p_type == 1 and p_memsz > 0:
                    data = bytearray(p_memsz)
                    if p_filesz > 0:
                        data[:p_filesz] = elf_bytes[p_offset : p_offset + p_filesz]
                    segments.append((p_vaddr, bytes(data), f"PT_LOAD_{i}"))
        else:
            for sh in sections:
                sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, *_ = sh
                if (sh_flags & 2) and sh_size > 0:  # SHF_ALLOC
                    nm = get_str(shstr, sh_name)
                    if sh_type == 8:
                        segments.append((sh_addr, bytes(sh_size), nm))
                    else:
                        segments.append((sh_addr, elf_bytes[sh_offset : sh_offset + sh_size], nm))
    elif e_phoff and e_phnum:
        for i in range(e_phnum):
            p_type, p_offset, p_vaddr, _pa, p_filesz, p_memsz, p_flags, _al = struct.unpack_from(
                "<IIIIIIII", elf_bytes, e_phoff + i * e_phentsize
            )
            if p_type == 1 and p_memsz > 0:
                data = bytearray(p_memsz)
                if p_filesz > 0:
                    data[:p_filesz] = elf_bytes[p_offset : p_offset + p_filesz]
                segments.append((p_vaddr, bytes(data), f"PT_LOAD_{i}"))
                if p_flags & 1:
                    exec_secs.append((p_vaddr, bytes(data[:p_filesz]), f"PT_LOAD_{i}"))

    return segments, symbols, exec_secs


def load_tsv_ir(tsv_path: str | Path, elf_path: str | Path | None = None) -> Program:
    """Load pre-disassembled `bbe32_ir.tsv` (and optionally ELF memory segments)."""
    prog = Program()
    if elf_path is not None:
        segs, syms, _ = parse_elf32_segments(Path(elf_path).read_bytes())
        prog.segments.extend(segs)
        prog.symbols.update(syms)

    for line in Path(tsv_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        if parts[2] not in ("insn", "bundle"):
            continue
        prog.add_insn(parse_instruction_line(int(parts[0], 16), int(parts[1]), parts[5]))
    return prog


def load_elf_ir(
    elf_path: str | Path,
    *,
    ranges: Iterable[tuple[int, int]] | None = None,
    disasm_ir: bool = True,
) -> Program:
    """Load an ELF32 BBE32 executable and optionally disassemble in-process via `libbbe32_disasm`."""
    elf_bytes = Path(elf_path).read_bytes()
    segs, syms, exec_secs = parse_elf32_segments(elf_bytes)
    prog = Program(symbols=dict(syms), segments=list(segs))
    if not disasm_ir:
        return prog

    if ranges is not None:
        for lo, hi in ranges:
            for s_va, s_data, _ in exec_secs or segs:
                s_end = s_va + len(s_data)
                if s_va <= lo < s_end:
                    c_end = min(hi, s_end)
                    for pc, sz, text, valid, _ in disasm_buffer(s_data[lo - s_va : c_end - s_va], lo):
                        if valid:
                            prog.add_insn(parse_instruction_line(pc, sz, text))
                    break
        return prog

    for s_va, s_data, _ in exec_secs:
        for pc, sz, text, valid, _ in disasm_buffer(s_data, s_va):
            if valid:
                prog.add_insn(parse_instruction_line(pc, sz, text))
    return prog


# ---------------------------------------------------------------------------
# Relocatable ELF32 (.o inside .a archive) native linker & disassembler
# ---------------------------------------------------------------------------

def _iter_ar_members(ar_bytes: bytes) -> dict[str, bytes]:
    if not ar_bytes.startswith(b"!<arch>\n"):
        raise ValueError("Not a Unix ar archive")
    pos = 8
    longnames = b""
    members: dict[str, bytes] = {}
    while pos + 60 <= len(ar_bytes):
        hdr = ar_bytes[pos : pos + 60]
        pos += 60
        name_raw = hdr[:16].decode("latin1").rstrip()
        size = int(hdr[48:58].decode("latin1").strip())
        data = ar_bytes[pos : pos + size]
        pos += size + (size & 1)
        if name_raw == "/":
            continue
        if name_raw == "//":
            longnames = data
            continue
        if name_raw.startswith("/") and name_raw[1:].isdigit():
            off = int(name_raw[1:])
            end = longnames.find(b"/\n", off)
            if end == -1:
                end = longnames.find(b"\n", off)
            name = longnames[off:end].decode("latin1").rstrip("/")
        else:
            name = name_raw.rstrip("/")
        members[name] = data
    return members


# Standard Xtensa ELF relocation numbers (include/elf/xtensa.h):
#   1: R_XTENSA_32
#  20..34: R_XTENSA_SLOT0_OP .. R_XTENSA_SLOT14_OP
#  35..49: R_XTENSA_SLOT0_ALT .. R_XTENSA_SLOT14_ALT
def _decode_xtensa_reloc(r_type: int) -> tuple[int, str] | None:
    if 20 <= r_type <= 34:
        return (r_type - 20, "OP")
    if 35 <= r_type <= 49:
        return (r_type - 35, "ALT")
    return None


def load_archive_member_ir(
    archive_path: str | Path,
    member_name: str | Iterable[str],
    *,
    base_addr: int = 0x24140000,
    disasm_ir: bool = True,
) -> Program:
    """Link one or more relocatable `.o` members from a BBE32 `.a` archive completely in-process.

    Resolves `R_XTENSA_32` and `R_XTENSA_SLOT{0..14}_{OP,ALT}` across members and
    disassembles every executable section natively via `libbbe32_disasm` (zero subprocesses).
    """
    members = _iter_ar_members(Path(archive_path).read_bytes())
    names_in = [member_name] if isinstance(member_name, str) else list(member_name)
    resolved_names: list[str] = []
    for mn in names_in:
        if mn in members:
            resolved_names.append(mn)
        else:
            matches = [k for k in members if mn in k]
            if len(matches) == 1:
                resolved_names.append(matches[0])
            else:
                raise KeyError(f"Member '{mn}' not found (candidates: {matches[:8]})")

    cur = base_addr
    parsed_objs = []
    global_symbols: dict[str, int] = {}

    for mn in resolved_names:
        obj_bytes = members[mn]
        (
            _type, _mach, _ver, _entry, _phoff, e_shoff, _fl, _eh,
            _pe, _pn, e_shentsize, e_shnum, e_shstrndx,
        ) = struct.unpack_from("<HHIIIIIHHHHHH", obj_bytes, 16)
        sections = [
            struct.unpack_from("<IIIIIIIIII", obj_bytes, e_shoff + i * e_shentsize)
            for i in range(e_shnum)
        ]
        shstr = obj_bytes[sections[e_shstrndx][4] : sections[e_shstrndx][4] + sections[e_shstrndx][5]]

        def sname(sh_name_idx: int, _shstr=shstr) -> str:
            end = _shstr.find(b"\x00", sh_name_idx)
            return _shstr[sh_name_idx:end].decode("utf-8", errors="replace")

        sec_addrs: dict[int, int] = {}
        sec_data: dict[int, bytearray] = {}
        for idx, sh in enumerate(sections):
            sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size, _link, _info, sh_align, _entsz = sh
            if (sh_flags & 2) and sh_size > 0:
                align = max(sh_align, 16)
                cur = (cur + align - 1) & ~(align - 1)
                sec_addrs[idx] = cur
                sec_data[idx] = bytearray(sh_size) if sh_type == 8 else bytearray(obj_bytes[sh_offset : sh_offset + sh_size])
                cur += sh_size

        sym_table: list[tuple[str, int, int]] = []
        local_symbols: dict[str, int] = {}
        for sh in sections:
            _sn, sh_type, _fl, _ad, sh_offset, sh_size, sh_link, _info, _al, sh_entsize = sh
            if sh_type == 2 and sh_entsize >= 16:
                strtab = obj_bytes[sections[sh_link][4] : sections[sh_link][4] + sections[sh_link][5]]
                for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                    st_name, st_val, _sz, st_info, _other, st_shndx = struct.unpack_from("<IIIBBH", obj_bytes, pos)
                    end = strtab.find(b"\x00", st_name)
                    nm = strtab[st_name:end].decode("utf-8", errors="replace") if st_name else ""
                    addr = sec_addrs.get(st_shndx, 0) + st_val
                    sym_table.append((nm, addr, st_shndx))
                    if nm and st_shndx in sec_addrs:
                        local_symbols[nm] = addr
                        if (st_info >> 4) != 0:
                            global_symbols[nm] = addr
        parsed_objs.append((mn, obj_bytes, sections, shstr, sec_addrs, sec_data, sym_table, local_symbols))

    prog = Program(symbols=dict(global_symbols))
    # Place external stubs (e.g. memcpy) adjacent to linked sections so call8 (+/-512 KiB) fits natively!
    stub_base = (cur + 0x100 + 15) & ~0xF
    extern_stub_next = stub_base
    extern_symbols: dict[str, int] = {}

    for mn, obj_bytes, sections, shstr, sec_addrs, sec_data, sym_table, local_symbols in parsed_objs:
        prog.symbols.update(local_symbols)

        def sname(sh_name_idx: int, _shstr=shstr) -> str:
            end = _shstr.find(b"\x00", sh_name_idx)
            return _shstr[sh_name_idx:end].decode("utf-8", errors="replace")

        # Collect relocations per (sec_idx, offset) -> list[(slot_num, sub, target)]
        slot_relocs: dict[tuple[int, int], list[tuple[int, str, int]]] = {}
        for sh in sections:
            _sn, sh_type, _fl, _ad, sh_offset, sh_size, _link, sh_info, _al, sh_entsize = sh
            if sh_type == 4 and sh_entsize >= 12 and sh_info in sec_data:
                for pos in range(sh_offset, sh_offset + sh_size, sh_entsize):
                    r_offset, r_info, r_addend = struct.unpack_from("<IIi", obj_bytes, pos)
                    r_sym = r_info >> 8
                    r_type = r_info & 0xFF
                    if r_sym < len(sym_table):
                        sym_nm, sym_addr, sym_shndx = sym_table[r_sym]
                        if sym_shndx == 0:
                            if sym_nm in global_symbols:
                                sym_addr = global_symbols[sym_nm]
                            elif sym_nm:
                                if sym_nm not in extern_symbols:
                                    extern_symbols[sym_nm] = extern_stub_next
                                    prog.symbols[sym_nm] = extern_stub_next
                                    extern_stub_next += 4
                                sym_addr = extern_symbols[sym_nm]
                        target = (sym_addr + r_addend) & 0xFFFFFFFF
                        if r_type == 1:  # R_XTENSA_32
                            struct.pack_into("<I", sec_data[sh_info], r_offset, target)
                        else:
                            sr = _decode_xtensa_reloc(r_type)
                            if sr is not None:
                                slot_num, slot_sub = sr
                                apply_slot_reloc(
                                    sec_data[sh_info],
                                    r_offset,
                                    (sec_addrs[sh_info] + r_offset) & 0xFFFFFFFF,
                                    slot_num,
                                    slot_sub == "ALT",
                                    target,
                                )
                                slot_relocs.setdefault((sh_info, r_offset), []).append((slot_num, slot_sub, target))

        for idx, buf in sec_data.items():
            prog.segments.append((sec_addrs[idx], bytes(buf), f"{mn}:{sname(sections[idx][0])}"))

        if not disasm_ir:
            continue

        # Disassemble every SHF_EXECINSTR section directly via libbbe32_disasm
        for idx, sh in enumerate(sections):
            _sn, sh_type, sh_flags, _ad, _off, _sz, *_ = sh
            if idx not in sec_data or not (sh_flags & 4) or sh_type != 1:
                continue
            s_base = sec_addrs[idx]
            s_bytes = bytes(sec_data[idx])
            branch_targets: set[int] = set()

            def _disasm_window(start_off: int, end_off: int) -> None:
                for pc, sz, text, valid, _ in disasm_buffer(s_bytes[start_off:end_off], s_base + start_off):
                    if not valid:
                        continue
                    insn = parse_instruction_line(pc, sz, text)
                    rel_off = pc - s_base
                    slots = list(insn.slots)
                    # Apply any slot relocations at this instruction offset
                    for slot_num, slot_sub, target_addr in slot_relocs.get((idx, rel_off), ()):
                        if slot_num < len(slots):
                            s = slots[slot_num]
                            if s.operands:
                                new_ops = list(s.operands)
                                if s.mnemonic == "const16":
                                    imm16 = ((target_addr >> 16) & 0xFFFF) if slot_sub == "ALT" else (target_addr & 0xFFFF)
                                    new_ops[-1] = f"0x{imm16:x}"
                                else:
                                    new_ops[-1] = f"0x{target_addr:x}"
                                    if s.mnemonic in _BRANCH_OR_LOOP_OPS:
                                        branch_targets.add(target_addr)
                                slots[slot_num] = SlotOp(s.mnemonic, tuple(new_ops), s.raw_text)
                    # Track internal branch targets for alignment resync
                    for s in slots:
                        if s.mnemonic in _BRANCH_OR_LOOP_OPS and s.operands:
                            try:
                                t_addr = int(s.operands[-1], 0)
                                if s_base <= t_addr < s_base + len(s_bytes):
                                    branch_targets.add(t_addr)
                            except ValueError:
                                pass
                    prog.add_insn(
                        Instruction(
                            pc=pc, size=sz, next_pc=pc + sz, is_bundle=insn.is_bundle,
                            slots=tuple(slots), text=insn.text,
                        )
                    )

            # Disassemble aligned to every symbol start in this executable section
            # (prevents inter-function padding bytes from desynchronizing the next function entry)
            sym_offs = sorted({
                addr - s_base
                for addr in local_symbols.values()
                if s_base <= addr < s_base + len(s_bytes)
            })
            if not sym_offs or sym_offs[0] != 0:
                sym_offs.insert(0, 0)
            for i_s, start_off in enumerate(sym_offs):
                end_off = sym_offs[i_s + 1] if (i_s + 1) < len(sym_offs) else len(s_bytes)
                _disasm_window(start_off, end_off)
            for t_addr in sorted(branch_targets):
                if t_addr not in prog.insns:
                    rel_start = t_addr - s_base
                    _disasm_window(rel_start, min(len(s_bytes), rel_start + 0x80))

    if extern_stub_next > stub_base:
        prog.segments.append((stub_base, bytes(extern_stub_next - stub_base), "<extern_stubs>"))
    return prog


_BRANCH_OR_LOOP_OPS = frozenset({
    "j", "call0", "call4", "call8", "call12",
    "loop", "loopnez", "loopgtz",
    "beqz", "beqz.n", "beqz.w15", "bnez", "bnez.n", "bnez.w15",
    "bgez", "bgez.w15", "bltz", "bltz.w15",
    "beq", "beq.w15", "bne", "bne.w15",
    "bge", "bge.w15", "blt", "blt.w15",
    "bgeu", "bgeu.w15", "bltu", "bltu.w15",
    "beqi", "beqi.w15", "bnei", "bnei.w15",
    "bgei", "bgei.w15", "blti", "blti.w15",
    "bgeui", "bgeui.w15", "bltui", "bltui.w15",
    "ball", "ball.w15", "bnall", "bnall.w15",
    "bany", "bany.w15", "bnone", "bnone.w15",
    "bbc", "bbc.w15", "bbs", "bbs.w15",
    "bbci", "bbci.w15", "bbsi", "bbsi.w15",
    "bt", "bf",
})
