# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""NXP S32R41 ConnX BBE32EP + BBX functional simulator & native disassembler."""

from .disasm import disasm_buffer, disasm_one
from .ir import Instruction, Program, SlotOp, decode_one_bytes, load_archive_member_ir, load_elf_ir, load_tsv_ir
from .memory import Memory, MemoryFaultError
from .native import Bbe32NativeCore, Bbe32Stop, Bbe32TrapKind, apply_slot_reloc
from .state import Bbe32State, f32_to_u32, s16, s24, s32, s40, s56, u16, u32, u32_to_f32
from .vm import Bbe32Trap, Bbe32Vm, RunResult, UnimplementedOpcodeError

__all__ = [
    "Bbe32Vm",
    "Bbe32NativeCore",
    "Bbe32Stop",
    "Bbe32TrapKind",
    "Bbe32State",
    "Bbe32Trap",
    "UnimplementedOpcodeError",
    "MemoryFaultError",
    "RunResult",
    "Memory",
    "Instruction",
    "SlotOp",
    "Program",
    "disasm_one",
    "disasm_buffer",
    "decode_one_bytes",
    "apply_slot_reloc",
    "load_elf_ir",
    "load_tsv_ir",
    "load_archive_member_ir",
    "u32",
    "s32",
    "s16",
    "u16",
    "s24",
    "s40",
    "s56",
    "f32_to_u32",
    "u32_to_f32",
]
