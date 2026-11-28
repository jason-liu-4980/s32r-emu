# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""s32r-emu: Bit-exact functional emulator for NXP S32R radar accelerators (SPT 3.5 & BBE32EP/BBX)."""

from .bbe32 import (
    Bbe32State,
    Bbe32Trap,
    Bbe32Vm,
    Program,
    RunResult,
    UnimplementedOpcodeError,
    disasm_buffer,
    disasm_one,
    f32_to_u32,
    u32_to_f32,
)
from .bus import S32rBus
from .spt35 import Spt35Stop, Spt35Vm
from .spt35_asm import assemble_pspt, assemble_pspt_file
from .system import S32rSystem

__all__ = [
    "S32rBus",
    "S32rSystem",
    "Spt35Vm",
    "Spt35Stop",
    "assemble_pspt",
    "assemble_pspt_file",
    "Bbe32Vm",
    "Bbe32State",
    "Bbe32Trap",
    "Program",
    "UnimplementedOpcodeError",
    "RunResult",
    "disasm_one",
    "disasm_buffer",
    "f32_to_u32",
    "u32_to_f32",
]
