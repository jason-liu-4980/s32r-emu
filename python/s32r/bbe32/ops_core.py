# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Core Xtensa LX integer, branch, loop, memory, windowed-ABI, and control-register ops."""

from __future__ import annotations

import struct
from typing import Callable

from .flix import BundleTx
from .ir import Instruction, SlotOp
from .memory import Memory
from .state import Bbe32State, NUM_PHYS_AR, s8, s16, s32, u32

Handler = Callable[[Bbe32State, Memory, Instruction, SlotOp, BundleTx], None]


# ---------------------------------------------------------------------------
# Operand parsing helpers
# ---------------------------------------------------------------------------

def reg_a(op: str) -> int:
    if not op.startswith("a"):
        raise ValueError(f"Expected AR register, got {op!r}")
    return int(op[1:])


def reg_b(op: str) -> int:
    if not op.startswith("b"):
        raise ValueError(f"Expected BR register, got {op!r}")
    return int(op[1:])


def parse_imm(op: str) -> int:
    return int(op, 0)


def parse_addr(op: str) -> int:
    if op.startswith(("0x", "0X", "-0x", "-0X")):
        return int(op, 16) & 0xFFFFFFFF
    # objdump sometimes prints bare hex branch targets without 0x prefix in relocatable .o
    try:
        return int(op, 0) & 0xFFFFFFFF
    except ValueError:
        return int(op, 16) & 0xFFFFFFFF


def _trunc_div_s32(a: int, b: int) -> int:
    if b == 0:
        return 0
    if a == -0x80000000 and b == -1:
        return -0x80000000
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _trunc_rem_s32(a: int, b: int) -> int:
    if b == 0:
        return 0
    if a == -0x80000000 and b == -1:
        return 0
    return a - _trunc_div_s32(a, b) * b


def register_core_ops(table: dict[str, Handler]) -> None:
    """Populate dispatch table with core Xtensa LX instructions."""

    # --- No-ops, barriers, cache hints ---
    def op_nop(st, mem, insn, slot, tx):
        pass

    for mn in (
        "nop", "nop.n", "isync", "dsync", "esync", "rsync", "extw", "memw",
        "dpfr", "dpfw", "dpfro", "dpfwo", "dhwb", "dhwbi", "dhi", "dii", "ihi", "iii",
        "ipf", "clrex", "waiti", "wptlb", "pptlb", "rptlb0", "rptlb1", "sdcw", "ldct",
    ):
        table[mn] = op_nop

    # --- Moves & constants ---
    def op_mov(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movi(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), parse_imm(slot.operands[1]))

    def op_const16(st, mem, insn, slot, tx):
        rd = reg_a(slot.operands[0])
        imm16 = parse_imm(slot.operands[1]) & 0xFFFF
        tx.set_a(rd, ((st.get_a(rd) << 16) | imm16) & 0xFFFFFFFF)

    table["mov"] = op_mov
    table["mov.n"] = op_mov
    table["movsp"] = op_mov
    table["movi"] = op_movi
    table["movi.n"] = op_movi
    table["const16"] = op_const16

    # --- Conditional moves ---
    def op_moveqz(st, mem, insn, slot, tx):
        if st.get_a(reg_a(slot.operands[2])) == 0:
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movnez(st, mem, insn, slot, tx):
        if st.get_a(reg_a(slot.operands[2])) != 0:
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movltz(st, mem, insn, slot, tx):
        if s32(st.get_a(reg_a(slot.operands[2]))) < 0:
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movgez(st, mem, insn, slot, tx):
        if s32(st.get_a(reg_a(slot.operands[2]))) >= 0:
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movt(st, mem, insn, slot, tx):
        if (st.br >> reg_b(slot.operands[2])) & 1:
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    def op_movf(st, mem, insn, slot, tx):
        if not ((st.br >> reg_b(slot.operands[2])) & 1):
            tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])))

    table["moveqz"] = op_moveqz
    table["movnez"] = op_movnez
    table["movltz"] = op_movltz
    table["movgez"] = op_movgez
    table["movt"] = op_movt
    table["movf"] = op_movf

    # --- Arithmetic ---
    def op_add(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) + st.get_a(reg_a(slot.operands[2])))

    def op_addi(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))

    def op_sub(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) - st.get_a(reg_a(slot.operands[2])))

    def make_addx(shift: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            tx.set_a(reg_a(slot.operands[0]), (st.get_a(reg_a(slot.operands[1])) << shift) + st.get_a(reg_a(slot.operands[2])))
        return fn

    def make_subx(shift: int) -> Handler:
        def fn(st, mem, insn, slot, tx):
            tx.set_a(reg_a(slot.operands[0]), (st.get_a(reg_a(slot.operands[1])) << shift) - st.get_a(reg_a(slot.operands[2])))
        return fn

    def op_neg(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), -st.get_a(reg_a(slot.operands[1])))

    def op_abs(st, mem, insn, slot, tx):
        v = s32(st.get_a(reg_a(slot.operands[1])))
        tx.set_a(reg_a(slot.operands[0]), abs(v) if v != -0x80000000 else 0x80000000)

    def op_min(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), min(s32(st.get_a(reg_a(slot.operands[1]))), s32(st.get_a(reg_a(slot.operands[2])))))

    def op_max(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), max(s32(st.get_a(reg_a(slot.operands[1]))), s32(st.get_a(reg_a(slot.operands[2])))))

    def op_minu(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), min(st.get_a(reg_a(slot.operands[1])), st.get_a(reg_a(slot.operands[2]))))

    def op_maxu(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), max(st.get_a(reg_a(slot.operands[1])), st.get_a(reg_a(slot.operands[2]))))

    def op_clamps(st, mem, insn, slot, tx):
        v = s32(st.get_a(reg_a(slot.operands[1])))
        bits = parse_imm(slot.operands[2])  # objdump prints bit width (7..22)
        hi = (1 << (bits - 1)) - 1
        lo = -(1 << (bits - 1))
        tx.set_a(reg_a(slot.operands[0]), max(lo, min(hi, v)))

    def op_sext(st, mem, insn, slot, tx):
        v = st.get_a(reg_a(slot.operands[1]))
        b = parse_imm(slot.operands[2])  # sign bit index (7..22)
        mask = (1 << (b + 1)) - 1
        val = v & mask
        if val & (1 << b):
            val -= 1 << (b + 1)
        tx.set_a(reg_a(slot.operands[0]), val)

    def op_salt(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), 1 if s32(st.get_a(reg_a(slot.operands[1]))) < s32(st.get_a(reg_a(slot.operands[2]))) else 0)

    def op_saltu(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), 1 if st.get_a(reg_a(slot.operands[1])) < st.get_a(reg_a(slot.operands[2])) else 0)

    table["add"] = op_add
    table["add.n"] = op_add
    table["addi"] = op_addi
    table["addi.n"] = op_addi
    table["addmi"] = op_addi
    table["sub"] = op_sub
    table["addx2"] = make_addx(1)
    table["addx4"] = make_addx(2)
    table["addx8"] = make_addx(3)
    table["subx2"] = make_subx(1)
    table["subx4"] = make_subx(2)
    table["subx8"] = make_subx(3)
    table["neg"] = op_neg
    table["abs"] = op_abs
    table["min"] = op_min
    table["max"] = op_max
    table["minu"] = op_minu
    table["maxu"] = op_maxu
    table["clamps"] = op_clamps
    table["sext"] = op_sext
    table["salt"] = op_salt
    table["saltu"] = op_saltu

    # --- Logical & bit ops ---
    def op_and(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) & st.get_a(reg_a(slot.operands[2])))

    def op_or(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) | st.get_a(reg_a(slot.operands[2])))

    def op_xor(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) ^ st.get_a(reg_a(slot.operands[2])))

    def op_extui(st, mem, insn, slot, tx):
        val = st.get_a(reg_a(slot.operands[1]))
        shift = parse_imm(slot.operands[2])
        width = parse_imm(slot.operands[3])
        tx.set_a(reg_a(slot.operands[0]), (val >> shift) & ((1 << width) - 1))

    def op_nsa(st, mem, insn, slot, tx):
        v = st.get_a(reg_a(slot.operands[1]))
        if v == 0 or v == 0xFFFFFFFF:
            cnt = 31
        else:
            sign = (v >> 31) & 1
            cnt = 0
            for bit in range(30, -1, -1):
                if ((v >> bit) & 1) == sign:
                    cnt += 1
                else:
                    break
        tx.set_a(reg_a(slot.operands[0]), cnt)

    def op_nsau(st, mem, insn, slot, tx):
        v = st.get_a(reg_a(slot.operands[1]))
        tx.set_a(reg_a(slot.operands[0]), 32 if v == 0 else (32 - v.bit_length()))

    table["and"] = op_and
    table["or"] = op_or
    table["xor"] = op_xor
    table["extui"] = op_extui
    table["nsa"] = op_nsa
    table["nsau"] = op_nsau

    # --- Shifts & SAR ---
    def op_slli(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) << (parse_imm(slot.operands[2]) & 31))

    def op_srli(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.get_a(reg_a(slot.operands[1])) >> (parse_imm(slot.operands[2]) & 31))

    def op_srai(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), s32(st.get_a(reg_a(slot.operands[1]))) >> (parse_imm(slot.operands[2]) & 31))

    def op_ssl(st, mem, insn, slot, tx):
        tx.set_attr("sar", (32 - (st.get_a(reg_a(slot.operands[0])) & 31)) & 0x3F)

    def op_ssr(st, mem, insn, slot, tx):
        tx.set_attr("sar", st.get_a(reg_a(slot.operands[0])) & 31)

    def op_ssai(st, mem, insn, slot, tx):
        tx.set_attr("sar", parse_imm(slot.operands[0]) & 31)

    def op_ssa8l(st, mem, insn, slot, tx):
        tx.set_attr("sar", (st.get_a(reg_a(slot.operands[0])) & 3) * 8)

    def op_ssa8b(st, mem, insn, slot, tx):
        tx.set_attr("sar", 32 - (st.get_a(reg_a(slot.operands[0])) & 3) * 8)

    def op_sll(st, mem, insn, slot, tx):
        sh = 32 - st.sar
        tx.set_a(reg_a(slot.operands[0]), 0 if sh >= 32 or sh < 0 else (st.get_a(reg_a(slot.operands[1])) << sh))

    def op_srl(st, mem, insn, slot, tx):
        sh = st.sar
        tx.set_a(reg_a(slot.operands[0]), 0 if sh >= 32 else (st.get_a(reg_a(slot.operands[1])) >> sh))

    def op_sra(st, mem, insn, slot, tx):
        sh = min(st.sar, 31)
        tx.set_a(reg_a(slot.operands[0]), s32(st.get_a(reg_a(slot.operands[1]))) >> sh)

    def op_src(st, mem, insn, slot, tx):
        hi = st.get_a(reg_a(slot.operands[1]))
        lo = st.get_a(reg_a(slot.operands[2]))
        comb = (hi << 32) | lo
        tx.set_a(reg_a(slot.operands[0]), (comb >> st.sar) & 0xFFFFFFFF)

    table["slli"] = op_slli
    table["srli"] = op_srli
    table["srai"] = op_srai
    table["ssl"] = op_ssl
    table["ssr"] = op_ssr
    table["ssai"] = op_ssai
    table["ssa8l"] = op_ssa8l
    table["ssa8b"] = op_ssa8b
    table["sll"] = op_sll
    table["srl"] = op_srl
    table["sra"] = op_sra
    table["src"] = op_src

    # --- Integer Multiply & Divide ---
    def op_mull(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), s32(st.get_a(reg_a(slot.operands[1]))) * s32(st.get_a(reg_a(slot.operands[2]))))

    def op_mulsh(st, mem, insn, slot, tx):
        p = s32(st.get_a(reg_a(slot.operands[1]))) * s32(st.get_a(reg_a(slot.operands[2])))
        tx.set_a(reg_a(slot.operands[0]), (p >> 32) & 0xFFFFFFFF)

    def op_muluh(st, mem, insn, slot, tx):
        p = st.get_a(reg_a(slot.operands[1])) * st.get_a(reg_a(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), (p >> 32) & 0xFFFFFFFF)

    def op_mul16s(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), s16(st.get_a(reg_a(slot.operands[1]))) * s16(st.get_a(reg_a(slot.operands[2]))))

    def op_mul16u(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), (st.get_a(reg_a(slot.operands[1])) & 0xFFFF) * (st.get_a(reg_a(slot.operands[2])) & 0xFFFF))

    def op_quos(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), _trunc_div_s32(s32(st.get_a(reg_a(slot.operands[1]))), s32(st.get_a(reg_a(slot.operands[2])))))

    def op_quou(st, mem, insn, slot, tx):
        b = st.get_a(reg_a(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), (st.get_a(reg_a(slot.operands[1])) // b) if b else 0)

    def op_rems(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), _trunc_rem_s32(s32(st.get_a(reg_a(slot.operands[1]))), s32(st.get_a(reg_a(slot.operands[2])))))

    def op_remu(st, mem, insn, slot, tx):
        b = st.get_a(reg_a(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), (st.get_a(reg_a(slot.operands[1])) % b) if b else 0)

    table["mull"] = op_mull
    table["mulsh"] = op_mulsh
    table["muluh"] = op_muluh
    table["mul16s"] = op_mul16s
    table["mul16u"] = op_mul16u
    table["quos"] = op_quos
    table["quou"] = op_quou
    table["rems"] = op_rems
    table["remu"] = op_remu

    # --- Scalar Boolean (BR b0..b15) ---
    def op_andb(st, mem, insn, slot, tx):
        a = (st.br >> reg_b(slot.operands[1])) & 1
        b = (st.br >> reg_b(slot.operands[2])) & 1
        tx.set_br_bit(reg_b(slot.operands[0]), a & b)

    def op_andbc(st, mem, insn, slot, tx):
        a = (st.br >> reg_b(slot.operands[1])) & 1
        b = (st.br >> reg_b(slot.operands[2])) & 1
        tx.set_br_bit(reg_b(slot.operands[0]), a & (1 - b))

    def op_orb(st, mem, insn, slot, tx):
        a = (st.br >> reg_b(slot.operands[1])) & 1
        b = (st.br >> reg_b(slot.operands[2])) & 1
        tx.set_br_bit(reg_b(slot.operands[0]), a | b)

    def op_orbc(st, mem, insn, slot, tx):
        a = (st.br >> reg_b(slot.operands[1])) & 1
        b = (st.br >> reg_b(slot.operands[2])) & 1
        tx.set_br_bit(reg_b(slot.operands[0]), a | (1 - b))

    def op_xorb(st, mem, insn, slot, tx):
        a = (st.br >> reg_b(slot.operands[1])) & 1
        b = (st.br >> reg_b(slot.operands[2])) & 1
        tx.set_br_bit(reg_b(slot.operands[0]), a ^ b)

    def make_any_all(width: int, is_all: bool) -> Handler:
        mask = (1 << width) - 1
        def fn(st, mem, insn, slot, tx):
            bits = (st.br >> reg_b(slot.operands[1])) & mask
            tx.set_br_bit(reg_b(slot.operands[0]), int(bits == mask) if is_all else int(bits != 0))
        return fn

    table["andb"] = op_andb
    table["andbc"] = op_andbc
    table["orb"] = op_orb
    table["orbc"] = op_orbc
    table["xorb"] = op_xorb
    table["any4"] = make_any_all(4, False)
    table["all4"] = make_any_all(4, True)
    table["any8"] = make_any_all(8, False)
    table["all8"] = make_any_all(8, True)

    # --- Memory Loads & Stores ---
    def op_l8ui(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_u8(addr))

    def op_l16ui(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_u16(addr))

    def op_l16si(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_s16(addr))

    def op_l32i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.set_a(reg_a(slot.operands[0]), mem.read_u32(addr))

    def op_l32r(st, mem, insn, slot, tx):
        addr = parse_addr(slot.operands[1])
        tx.set_a(reg_a(slot.operands[0]), mem.read_u32(addr))

    def op_s8i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, bytes([st.get_a(reg_a(slot.operands[0])) & 0xFF]))

    def op_s16i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, struct.pack("<H", st.get_a(reg_a(slot.operands[0])) & 0xFFFF))

    def op_s32i(st, mem, insn, slot, tx):
        addr = u32(st.get_a(reg_a(slot.operands[1])) + parse_imm(slot.operands[2]))
        tx.write_mem(addr, struct.pack("<I", st.get_a(reg_a(slot.operands[0]))))

    def op_getex(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), 1)

    table["l8ui"] = op_l8ui
    table["l16ui"] = op_l16ui
    table["l16si"] = op_l16si
    table["l32i"] = op_l32i
    table["l32i.n"] = op_l32i
    table["l32ai"] = op_l32i
    table["l32e"] = op_l32i
    table["l32ex"] = lambda st, mem, insn, slot, tx: tx.set_a(reg_a(slot.operands[0]), mem.read_u32(st.get_a(reg_a(slot.operands[1]))))
    table["l32r"] = op_l32r
    table["s8i"] = op_s8i
    table["s16i"] = op_s16i
    table["s32i"] = op_s32i
    table["s32i.n"] = op_s32i
    table["s32ri"] = op_s32i
    table["s32nb"] = op_s32i
    table["s32e"] = op_s32i
    table["getex"] = op_getex

    # --- Unconditional Jumps & Calls & Windowed ABI ---
    def op_j(st, mem, insn, slot, tx):
        tx.jump(parse_addr(slot.operands[0]))

    def op_jx(st, mem, insn, slot, tx):
        tx.jump(st.get_a(reg_a(slot.operands[0])))

    def make_call(inc: int, indirect: bool) -> Handler:
        def fn(st, mem, insn, slot, tx):
            target = st.get_a(reg_a(slot.operands[0])) if indirect else parse_addr(slot.operands[0])
            ret_addr = (insn.next_pc & 0x3FFFFFFF) | (inc << 30)
            tx.set_a(inc * 4, ret_addr)
            if inc > 0:
                tx.callinc_set = inc
            tx.jump(target)
        return fn

    def op_entry(st, mem, insn, slot, tx):
        sp_reg = reg_a(slot.operands[0])
        framesize = parse_imm(slot.operands[1])
        inc = st.ps_callinc
        new_sp = u32(st.get_a(sp_reg) - framesize)
        # Write callee's SP into ar[(windowbase + inc)*4 + sp_reg]
        tx.set_a_abs((st.windowbase + inc) * 4 + sp_reg, new_sp)
        tx.windowbase_delta = inc

    def op_ret(st, mem, insn, slot, tx):
        tx.jump(st.get_a(0))

    def op_retw(st, mem, insn, slot, tx):
        a0 = st.get_a(0)
        inc = (a0 >> 30) & 0x3
        target = (insn.pc & 0xC0000000) | (a0 & 0x3FFFFFFF)
        tx.windowbase_delta = -inc
        tx.jump(target)

    def op_rotw(st, mem, insn, slot, tx):
        tx.windowbase_delta = parse_imm(slot.operands[0])

    table["j"] = op_j
    table["jx"] = op_jx
    table["call0"] = make_call(0, False)
    table["call4"] = make_call(1, False)
    table["call8"] = make_call(2, False)
    table["call12"] = make_call(3, False)
    table["callx0"] = make_call(0, True)
    table["callx4"] = make_call(1, True)
    table["callx8"] = make_call(2, True)
    table["callx12"] = make_call(3, True)
    table["entry"] = op_entry
    table["ret"] = op_ret
    table["ret.n"] = op_ret
    table["retw"] = op_retw
    table["retw.n"] = op_retw
    table["rotw"] = op_rotw

    # --- Conditional Branches (standard, .n, and .w15 FLIX variants) ---
    def reg_branch(names: tuple[str, ...], pred: Callable[[Bbe32State, tuple[str, ...]], bool]) -> None:
        def fn(st, mem, insn, slot, tx):
            if pred(st, slot.operands):
                tx.jump(parse_addr(slot.operands[-1]))
        for nm in names:
            table[nm] = fn

    reg_branch(("beqz", "beqz.n", "beqz.w15"), lambda st, o: st.get_a(reg_a(o[0])) == 0)
    reg_branch(("bnez", "bnez.n", "bnez.w15"), lambda st, o: st.get_a(reg_a(o[0])) != 0)
    reg_branch(("bgez", "bgez.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) >= 0)
    reg_branch(("bltz", "bltz.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) < 0)

    reg_branch(("beq", "beq.w15"), lambda st, o: st.get_a(reg_a(o[0])) == st.get_a(reg_a(o[1])))
    reg_branch(("bne", "bne.w15"), lambda st, o: st.get_a(reg_a(o[0])) != st.get_a(reg_a(o[1])))
    reg_branch(("bge", "bge.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) >= s32(st.get_a(reg_a(o[1]))))
    reg_branch(("blt", "blt.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) < s32(st.get_a(reg_a(o[1]))))
    reg_branch(("bgeu", "bgeu.w15"), lambda st, o: st.get_a(reg_a(o[0])) >= st.get_a(reg_a(o[1])))
    reg_branch(("bltu", "bltu.w15"), lambda st, o: st.get_a(reg_a(o[0])) < st.get_a(reg_a(o[1])))

    reg_branch(("beqi", "beqi.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) == parse_imm(o[1]))
    reg_branch(("bnei", "bnei.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) != parse_imm(o[1]))
    reg_branch(("bgei", "bgei.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) >= parse_imm(o[1]))
    reg_branch(("blti", "blti.w15"), lambda st, o: s32(st.get_a(reg_a(o[0]))) < parse_imm(o[1]))
    reg_branch(("bgeui", "bgeui.w15"), lambda st, o: st.get_a(reg_a(o[0])) >= (parse_imm(o[1]) & 0xFFFFFFFF))
    reg_branch(("bltui", "bltui.w15"), lambda st, o: st.get_a(reg_a(o[0])) < (parse_imm(o[1]) & 0xFFFFFFFF))

    reg_branch(("ball", "ball.w15"), lambda st, o: (~st.get_a(reg_a(o[0])) & st.get_a(reg_a(o[1]))) == 0)
    reg_branch(("bnall", "bnall.w15"), lambda st, o: (~st.get_a(reg_a(o[0])) & st.get_a(reg_a(o[1]))) != 0)
    reg_branch(("bany", "bany.w15"), lambda st, o: (st.get_a(reg_a(o[0])) & st.get_a(reg_a(o[1]))) != 0)
    reg_branch(("bnone", "bnone.w15"), lambda st, o: (st.get_a(reg_a(o[0])) & st.get_a(reg_a(o[1]))) == 0)
    reg_branch(("bbc", "bbc.w15"), lambda st, o: ((st.get_a(reg_a(o[0])) >> (st.get_a(reg_a(o[1])) & 31)) & 1) == 0)
    reg_branch(("bbs", "bbs.w15"), lambda st, o: ((st.get_a(reg_a(o[0])) >> (st.get_a(reg_a(o[1])) & 31)) & 1) == 1)
    reg_branch(("bbci", "bbci.w15"), lambda st, o: ((st.get_a(reg_a(o[0])) >> (parse_imm(o[1]) & 31)) & 1) == 0)
    reg_branch(("bbsi", "bbsi.w15"), lambda st, o: ((st.get_a(reg_a(o[0])) >> (parse_imm(o[1]) & 31)) & 1) == 1)
    reg_branch(("bt",), lambda st, o: ((st.br >> reg_b(o[0])) & 1) == 1)
    reg_branch(("bf",), lambda st, o: ((st.br >> reg_b(o[0])) & 1) == 0)

    # --- Zero-Overhead Hardware Loops ---
    def op_loop(st, mem, insn, slot, tx):
        cnt = st.get_a(reg_a(slot.operands[0]))
        tx.set_attr("lbeg", insn.next_pc)
        tx.set_attr("lend", parse_addr(slot.operands[1]))
        tx.set_attr("lcount", u32(cnt - 1))

    def op_loopnez(st, mem, insn, slot, tx):
        cnt = st.get_a(reg_a(slot.operands[0]))
        target = parse_addr(slot.operands[1])
        if cnt == 0:
            tx.jump(target)
        else:
            tx.set_attr("lbeg", insn.next_pc)
            tx.set_attr("lend", target)
            tx.set_attr("lcount", u32(cnt - 1))

    def op_loopgtz(st, mem, insn, slot, tx):
        cnt = s32(st.get_a(reg_a(slot.operands[0])))
        target = parse_addr(slot.operands[1])
        if cnt <= 0:
            tx.jump(target)
        else:
            tx.set_attr("lbeg", insn.next_pc)
            tx.set_attr("lend", target)
            tx.set_attr("lcount", u32(cnt - 1))

    table["loop"] = op_loop
    table["loopnez"] = op_loopnez
    table["loopgtz"] = op_loopgtz

    # --- Traps & Interrupt Control ---
    def op_rsil(st, mem, insn, slot, tx):
        tx.set_a(reg_a(slot.operands[0]), st.ps)
        lvl = parse_imm(slot.operands[1]) & 0xF
        tx.set_attr("ps", (st.ps & ~0xF) | lvl)

    def op_trap(kind: str) -> Handler:
        def fn(st, mem, insn, slot, tx):
            tx.trap = (kind, f"{slot.raw_text} @ 0x{insn.pc:08X}")
        return fn

    table["rsil"] = op_rsil
    table["break"] = op_trap("BREAK")
    table["break.n"] = op_trap("BREAK")
    table["ill"] = op_trap("ILL")
    table["ill.n"] = op_trap("ILL")
    table["simcall"] = op_trap("SIMCALL")

    # Exception / interrupt / window / debug returns & cache writeback
    def op_rfe(st, mem, insn, slot, tx):
        tx.set_attr("ps", st.ps & ~0x10)  # clear EXCM
        tx.jump(st.sregs.get("epc1", 0))

    def op_rfi(st, mem, insn, slot, tx):
        lvl = parse_imm(slot.operands[0])
        tx.set_attr("ps", st.sregs.get(f"eps{lvl}", st.ps))
        tx.jump(st.sregs.get(f"epc{lvl}", 0))

    def op_rfdo(st, mem, insn, slot, tx):
        tx.jump(st.sregs.get("depc", 0))

    def op_rfwo(st, mem, insn, slot, tx):
        tx.jump(st.sregs.get("epc1", 0))

    def op_rfwu(st, mem, insn, slot, tx):
        tx.jump(st.sregs.get("epc1", 0))

    table["rfe"] = op_rfe
    table["rfi"] = op_rfi
    table["rfdo"] = op_rfdo
    table["rfwo"] = op_rfwo
    table["rfwu"] = op_rfwu
    for _cache_op in (
        "diwb", "diwbi", "dii", "dhi", "dhwb", "dhwbi",
        "dhi.b", "dhwb.b", "dhwbi.b", "diwb.b", "diwbi.b", "dii.b",
        "dpfr", "dpfw", "dpfro", "dpfwo", "ihi", "iii", "ipf",
    ):
        table.setdefault(_cache_op, lambda st, mem, insn, slot, tx: None)


# ---------------------------------------------------------------------------
# Dynamic Special Register / User Register dispatch (rsr.*, wsr.*, xsr.*, rur.*, wur.*)
# ---------------------------------------------------------------------------

_ATTR_REGS = {
    "sar": "sar",
    "lbeg": "lbeg",
    "lend": "lend",
    "lcount": "lcount",
    "ccount": "ccount",
    "ps": "ps",
    "br": "br",
    "windowbase": "windowbase",
    "windowstart": "windowstart",
    "cbegin": "cbegin",
    "cend": "cend",
    "fcr": "fcr",
    "fsr": "fsr",
    "bbx_ur_fft_states": "bbx_ur_fft_states",
    "bbx_ur_opreg": "bbx_ur_opreg",
}


def try_exec_sysreg(st: Bbe32State, slot: SlotOp, tx: BundleTx) -> bool:
    """Handle rsr.<reg>, wsr.<reg>, xsr.<reg>, rur.<reg>, wur.<reg>."""
    mn = slot.mnemonic
    if "." not in mn:
        return False
    prefix, regname = mn.split(".", 1)
    if prefix not in ("rsr", "wsr", "xsr", "rur", "wur"):
        return False

    def read_reg() -> int:
        if regname in _ATTR_REGS:
            return int(getattr(st, _ATTR_REGS[regname])) & 0xFFFFFFFF
        return st.sregs.get(regname, 0) & 0xFFFFFFFF

    def write_reg(val: int) -> None:
        val &= 0xFFFFFFFF
        if regname in _ATTR_REGS:
            if regname == "br":
                tx.br_full_write = val & 0xFFFF
            elif regname == "sar":
                tx.set_attr("sar", val & 0x3F)
            else:
                tx.set_attr(_ATTR_REGS[regname], val)
        else:
            tx.sreg_writes.append((regname, val))

    at = reg_a(slot.operands[0])
    if prefix in ("rsr", "rur"):
        tx.set_a(at, read_reg())
    elif prefix in ("wsr", "wur"):
        write_reg(st.get_a(at))
    elif prefix == "xsr":
        old = read_reg()
        write_reg(st.get_a(at))
        tx.set_a(at, old)
    return True
