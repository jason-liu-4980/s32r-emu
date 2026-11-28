# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Pure-Python NXP SPT 3.x (.pspt) assembler.

Assembles SPT 3.5 assembly text (including `.include`, `.set`, `.if/.elseif/
.else/.endif`, `.ifdef`, labels, expressions, and all 30 SPT 3.x opcodes) into
authoritative 128-bit little-endian microcode per NXP `spt3.0-GM.adl`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

# ---- Built-in S32R41 SPT 3.5 symbol resolution ----

_OR_RE = re.compile(r"^OR_(\d+)_(\d+)_(\d+)$")
_TR_RE = re.compile(r"^TR_(\d+)_(\d+)_(\d+)$")
_WR_RE = re.compile(r"^WR_(\d+)$")

_BUILTIN_SYMS: dict[str, int] = {
    "OPRAM_BANK_SIZE": 0x1000,
    "TRAM_BANK_SIZE": 0x1000,
    "MEM_SLICES": 8,
}


def resolve_builtin_sym(name: str) -> int | None:
    if name in _BUILTIN_SYMS:
        return _BUILTIN_SYMS[name]
    m = _OR_RE.match(name)
    if m:
        b, col, sl = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return 0x8000 + b * 0x1000 + col * 8 + sl
    m = _TR_RE.match(name)
    if m:
        b, col, sl = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return 0x4000 + b * 0x1000 + col * 8 + sl
    m = _WR_RE.match(name)
    if m:
        return int(m.group(1))
    return None


# ---- Safe integer expression evaluator (GNU-as precedence: << >> bind tighter than + -) ----

_EXPR_TOK_RE = re.compile(
    r"\s*(?:(0[xX][0-9a-fA-F]+|\d+)|([A-Za-z_][A-Za-z0-9_]*)|(<<|>>|==|!=|<=|>=|&&|\|\||[+\-*/%&|^~()<>!])|(\.))"
)


def eval_expr(expr: str, syms: Mapping[str, int], cur_pc: int = 0) -> int:
    s = expr.strip()
    if s.startswith("#"):
        s = s[1:].strip()

    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        m = _EXPR_TOK_RE.match(s, pos)
        if not m:
            if s[pos].isspace():
                pos += 1
                continue
            raise ValueError(f"Unexpected character {s[pos]!r} in expression {expr!r}")
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("ID", m.group(2)))
        elif m.group(3) is not None:
            tokens.append(("OP", m.group(3)))
        elif m.group(4) is not None:
            tokens.append(("DOT", "."))
        pos = m.end()

    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> tuple[str, str]:
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def parse_lor() -> int:
        v = parse_land()
        while (t := peek()) and t == ("OP", "||"):
            consume()
            r = parse_land()
            v = int(bool(v) or bool(r))
        return v

    def parse_land() -> int:
        v = parse_bitor()
        while (t := peek()) and t == ("OP", "&&"):
            consume()
            r = parse_bitor()
            v = int(bool(v) and bool(r))
        return v

    def parse_bitor() -> int:
        v = parse_bitxor()
        while (t := peek()) and t == ("OP", "|"):
            consume()
            v |= parse_bitxor()
        return v

    def parse_bitxor() -> int:
        v = parse_bitand()
        while (t := peek()) and t == ("OP", "^"):
            consume()
            v ^= parse_bitand()
        return v

    def parse_bitand() -> int:
        v = parse_cmp()
        while (t := peek()) and t == ("OP", "&"):
            consume()
            v &= parse_cmp()
        return v

    def parse_cmp() -> int:
        v = parse_add()
        while (t := peek()) and t[0] == "OP" and t[1] in ("==", "!=", "<", "<=", ">", ">="):
            op = consume()[1]
            r = parse_add()
            if op == "==": v = int(v == r)
            elif op == "!=": v = int(v != r)
            elif op == "<": v = int(v < r)
            elif op == "<=": v = int(v <= r)
            elif op == ">": v = int(v > r)
            elif op == ">=": v = int(v >= r)
        return v

    def parse_add() -> int:
        v = parse_mul_shift()
        while (t := peek()) and t[0] == "OP" and t[1] in ("+", "-"):
            op = consume()[1]
            r = parse_mul_shift()
            v = (v + r) if op == "+" else (v - r)
        return v

    def parse_mul_shift() -> int:
        # GNU `as` precedence: *, /, %, <<, >> share the highest binary precedence
        v = parse_unary()
        while (t := peek()) and t[0] == "OP" and t[1] in ("*", "/", "%", "<<", ">>"):
            op = consume()[1]
            r = parse_unary()
            if op == "*": v *= r
            elif op == "/": v //= r
            elif op == "%": v %= r
            elif op == "<<": v <<= r
            elif op == ">>": v >>= r
        return v

    def parse_unary() -> int:
        t = peek()
        if t and t[0] == "OP" and t[1] in ("+", "-", "~", "!"):
            op = consume()[1]
            v = parse_unary()
            if op == "+": return +v
            if op == "-": return -v
            if op == "~": return ~v
            return int(not v)
        return parse_primary()

    def parse_primary() -> int:
        t = consume()
        if t[0] == "NUM":
            return int(t[1], 0)
        if t[0] == "DOT":
            return cur_pc
        if t[0] == "ID":
            if t[1] in syms:
                return int(syms[t[1]])
            bv = resolve_builtin_sym(t[1])
            if bv is not None:
                return bv
            raise KeyError(f"Undefined SPT symbol: '{t[1]}' in expression '{expr}'")
        if t == ("OP", "("):
            v = parse_lor()
            if consume() != ("OP", ")"):
                raise ValueError(f"Missing ')' in expression '{expr}'")
            return v
        raise ValueError(f"Unexpected token {t} in expression '{expr}'")

    val = parse_lor()
    if idx != len(tokens):
        raise ValueError(f"Trailing tokens {tokens[idx:]} in expression '{expr}'")
    return val


def _put_bits(word: int, hi: int, lo: int, val: int) -> int:
    width = hi - lo + 1
    mask = (1 << width) - 1
    return (word & ~(mask << lo)) | ((val & mask) << lo)


def _strip_comments(text: str) -> str:
    # Remove C block comments /* ... */ preserving line count
    def _repl(m: re.Match[str]) -> str:
        return "\n" * m.group(0).count("\n")

    text = re.sub(r"/\*.*?\*/", _repl, text, flags=re.S)
    lines = []
    for line in text.splitlines():
        # Strip // and ; comments (ignore inside quotes)
        line = re.sub(r"//.*$", "", line)
        line = re.sub(r";.*$", "", line)
        # Strip full-line # comments, but preserve C preprocessor directives
        stripped = line.lstrip()
        if stripped.startswith("#") and not re.match(
            r"^#\s*(?:include|define|undef|ifdef|ifndef|if|elif|else|endif)\b", stripped
        ):
            line = ""
        lines.append(line)
    return "\n".join(lines)


def _split_args(arg_str: str) -> list[str]:
    """Split comma-separated operand list respecting parentheses."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        out.append(tok)
    return out


# ---- Instruction encoder ----

_SHFT_ENC = {
    ".nosft": 0, ".shift1": 1, ".shift2": 2, ".shift3": 3, ".shift4": 4, ".shift8": 5,
}
_WIN_TYPE_ENC = {
    ".no_win": 0, ".cmplx_win": 1, ".real_win_im_tram": 2, ".real_win_real_tram": 3,
}
_OVS_ENC = {
    ".noovs": 0, ".ovs2": 1, ".ovs4": 2, ".ovs8": 3, ".ovs16": 4,
    ".ovs32": 5, ".ovs64": 6, ".ovs128": 7, ".ovs256": 8, ".ovs512": 9,
}
_COPY_TYPE_ENC = {
    "simple": 0, "simple_copy": 0,
    "threshold_ge": 1, "threshold_lt": 2,
    "trans": 3, "transpose": 3, "transpose_copy": 3,
    "real_pack": 4, "copy_real_pack": 4,
    "imag_pack": 5, "copy_imag_pack": 5,
    "unpack": 6, "copy_unpack": 6,
    "partial_real": 7, "partial_copy_real": 7,
    "partial_imag": 8, "partial_copy_imag": 8,
    "partial_r2i": 9, "partial_copy_r2i": 9,
    "partial_i2r": 10, "partial_copy_i2r": 10,
    "clear": 11, "copy_clear": 11,
    "shift": 12, "copy_shift": 12,
    "trans_fwd_8x8": 13, "transpose_fwd_x8": 13,
    "trans_bck_8x8": 14, "transpose_bck_x8": 14,
    "trans_fwd_8x4": 15, "transpose_fwd_x4": 15,
    "trans_bck_4x8": 16, "transpose_bck_x4": 16,
    "threshold_gt": 17, "threshold_ge_step": 18,
    "threshold_gt_step": 19, "threshold_lt_step": 20,
    "scat_gath": 21, "scat": 21,
}
_PDMA_PACK_ENC = {
    ".16cmplx": 0, ".24cmplx": 1, ".24real": 2, ".16real": 3,
    ".48bin": 4, ".16swap": 5, ".16clubbing": 6,
    ".cp4d": 16, ".cp4q": 17, ".cp4q_fmta": 18, ".cp4q_fmtb": 19,
    ".cp8d_fmta": 20, ".cp8d_fmtb": 21, ".cp8d_fmtc": 22,
    ".cp16_fmta": 23, ".cp16_fmtb": 24, ".cp16_fmtc": 25,
    ".cp16_fmtd": 26, ".cp32_fmtb": 27,
    ".abs_8_untagged": 34, ".idx_8_untagged": 35, ".idx_sum8_untagged": 36,
    ".abs_8_tagged": 37, ".idx_8_tagged": 38, ".idx_sum8_tagged": 39,
    ".abs_16_untagged": 40, ".idx_16_untagged": 41, ".idx_sum16_untagged": 42,
    ".abs_16_tagged": 43, ".idx_16_tagged": 44, ".idx_sum16_tagged": 45,
    ".abs_24_untagged": 46, ".idx_24_untagged": 47, ".idx_sum24_untagged": 48,
    ".abs_24_tagged": 49, ".idx_24_tagged": 50, ".idx_sum24_tagged": 51,
    ".abs_32_untagged": 52, ".idx_32_untagged": 53, ".idx_sum32_untagged": 54,
}
_MCA_MOD_ENC = {
    ".mod0": 0, ".mod2": 1, ".mod4": 2, ".mod8": 3, ".mod16": 4,
    ".mod32": 5, ".mod64": 6, ".mod128": 7, ".mod256": 8, ".mod512": 9,
}
_FFT_REPEAT_ENC = {
    ".no_repeat": 0, ".fft8": 1, ".fft16": 2, ".fft32": 3,
}
_ADPTV_OFST_ENC = {
    ".bits_0_5": 0, ".bits_6_11": 1, ".bits_12_17": 2, ".bits_18_23": 3,
    ".bits_24_29": 4, ".bits_30_35": 5, ".bits_36_41": 6, ".bits_42_47": 7,
}
_WDOG_TR_ENC = {".l0": 0, ".l1": 1, ".pos": 2, ".neg": 3}
_WDOG_OP_ENC = {".start": 0, ".stop": 1, ".reset": 2, ".event": 3}
_WDOG_EV_ENC = {".ev0": 0, ".ev1": 1, ".ev2": 2, ".ev3": 3, ".rcs": 4, ".rfs": 5}


def _parse_head_and_args_ex(stmt: str) -> tuple[str, list[str], list[str], list[str]]:
    """Split an instruction into (base_mnemonic, dot_flags, head_operands, comma_operands).

    SPT assembly mixes dot modifiers and leading operands before the first comma,
    e.g.:
      `rdx4 .cmplx .no_win .qext .round1 .nosft, 512, OR_0_0_0, ...`
      `add .noshift .mod24 WR_1, #(OR_0_0_0), WR_11`
      `vmt.shift_sq2s2 .cmplx .rst_sum .in_48 .op_off .no_sq2s1 WR_46 .no_sq2s3, 256, ...`
    """
    parts = _split_args(stmt)
    if not parts:
        return "", [], [], []

    # Parse part 0 into mnemonic + dot flags + any embedded non-dot tokens
    # Tokenize while keeping parenthesized expressions intact
    head_str = parts[0]
    toks: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in head_str:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch.isspace() and depth == 0:
            if cur:
                toks.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        toks.append("".join(cur))

    raw_mn = toks[0]
    flags: list[str] = []
    head_ops: list[str] = []
    if "." in raw_mn:
        sub = raw_mn.split(".")
        mn = sub[0].lower()
        for f in sub[1:]:
            if f:
                flags.append("." + f.lower())
    else:
        mn = raw_mn.lower()

    for t in toks[1:]:
        if t.startswith("."):
            flags.append(t.lower())
        else:
            head_ops.append(t)

    # Also extract any dot flags embedded in later comma-separated args (e.g. `.mod0` in rdx4)
    comma_ops: list[str] = []
    for p in parts[1:]:
        if p.startswith(".") and " " not in p:
            flags.append(p.lower())
        else:
            comma_ops.append(p)
    return mn, flags, head_ops, comma_ops


def _parse_head_and_args(stmt: str) -> tuple[str, list[str], list[str]]:
    mn, flags, head_ops, comma_ops = _parse_head_and_args_ex(stmt)
    return mn, flags, head_ops + comma_ops


def _encode_insn(stmt: str, pc: int, syms: Mapping[str, int]) -> int:
    mn, flags, head_ops, comma_ops = _parse_head_and_args_ex(stmt)
    args = head_ops + comma_ops
    fset = set(flags)
    ev = lambda s: eval_expr(s, syms, pc)  # noqa: E731
    w = 0

    if mn == "" and ".word128" in fset:
        if len(args) == 2:
            return ((ev(args[0]) & 0xFFFFFFFFFFFFFFFF) << 64) | (ev(args[1]) & 0xFFFFFFFFFFFFFFFF)
        if len(args) == 1:
            return ev(args[0]) & ((1 << 128) - 1)
        raise ValueError(f".word128 expects 1 or 2 operands in statement: {stmt}")

    if mn == "stop":
        return _put_bits(0, 127, 122, 0x04)

    if mn == "next":
        return _put_bits(0, 127, 122, 0x06)

    if mn == "set":
        w = _put_bits(w, 127, 122, 0x01)
        if ".ind" in fset:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 109, 109, 1)
            w = _put_bits(w, 95, 80, ev(args[0]))
        elif args[0].lstrip().startswith("#"):
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 47, 0, ev(args[0]))
            w = _put_bits(w, 79, 64, ev(args[1]))
        else:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 95, 80, ev(args[0]))
            w = _put_bits(w, 79, 64, ev(args[1]))
        return w

    if mn == "get":
        w = _put_bits(w, 127, 122, 0x02)
        if ".ind" in fset:
            w = _put_bits(w, 109, 109, 1)
            w = _put_bits(w, 95, 80, ev(args[0]))
        else:
            w = _put_bits(w, 95, 80, ev(args[0]))
            w = _put_bits(w, 79, 64, ev(args[1]))
        return w

    if mn in ("add", "sub"):
        w = _put_bits(w, 127, 122, 0x03 if mn == "add" else 0x0B)
        w = _put_bits(w, 120, 120, 1 if ".shift" in fset else 0)
        mod = 0
        for fl in flags:
            if fl.startswith(".mod"):
                mod = int(fl[4:])
        w = _put_bits(w, 100, 96, mod)
        w = _put_bits(w, 95, 80, ev(args[0]))
        if args[1].lstrip().startswith("#"):
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 47, 0, ev(args[1]))
        else:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 63, 48, ev(args[1]))
        w = _put_bits(w, 79, 64, ev(args[2]))
        return w

    if mn == "cmp":
        w = _put_bits(w, 127, 122, 0x0C)
        w = _put_bits(w, 95, 80, ev(args[0]))
        if args[1].lstrip().startswith("#"):
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 47, 0, ev(args[1]))
        else:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 63, 48, ev(args[1]))
        w = _put_bits(w, 79, 64, ev(args[2]))
        return w

    if mn == "sel":
        w = _put_bits(w, 127, 122, 0x0E)
        bit_sel = None
        for fl in flags:
            if fl.startswith(".bit"):
                bit_sel = int(fl[4:])
        if bit_sel is not None:
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 120, 117, bit_sel)
            w = _put_bits(w, 85, 80, ev(args[0]))
            if len(args) >= 5:
                w = _put_bits(w, 31, 16, ev(args[1]))
                w = _put_bits(w, 63, 48, ev(args[2]))
                w = _put_bits(w, 47, 32, ev(args[3]))
                w = _put_bits(w, 79, 64, ev(args[4]))
            else:
                w = _put_bits(w, 31, 16, ev(args[1]))
                w = _put_bits(w, 47, 32, ev(args[2]))
                w = _put_bits(w, 79, 64, ev(args[3]))
        elif ".re" in fset or ".im" in fset or len(args) >= 5:
            # 3-way compare select: sel .re|.im WR_cmp SRC1(lt), SRC2(eq), SRC3(gt), DST
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 120, 120, 1 if ".im" in fset else 0)
            w = _put_bits(w, 85, 80, ev(args[0]))
            w = _put_bits(w, 31, 16, ev(args[1]))
            w = _put_bits(w, 63, 48, ev(args[2]))
            w = _put_bits(w, 47, 32, ev(args[3]))
            w = _put_bits(w, 79, 64, ev(args[4]))
        else:
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 85, 80, ev(args[0]))
            w = _put_bits(w, 31, 16, ev(args[1]))
            w = _put_bits(w, 47, 32, ev(args[2]))
            w = _put_bits(w, 79, 64, ev(args[3]))
        return w

    if mn == "jump":
        w = _put_bits(w, 127, 122, 0x0D)
        bit = None
        for fl in flags:
            if fl.startswith(".bit"):
                bit = int(fl[4:])
            elif fl == ".lsb":
                bit = 0
        if bit is not None:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 120, 117, bit)
            w = _put_bits(w, 85, 80, ev(args[0]))
            tgt = ev(args[1])
        else:
            w = _put_bits(w, 121, 121, 0)
            tgt = ev(args[0])
        rel = (tgt - pc) & 0xFFFFFFFF
        w = _put_bits(w, 63, 32, rel)
        return w

    if mn == "loop":
        w = _put_bits(w, 127, 122, 0x05)
        if args[0].lstrip().startswith("#") or ".immed" in fset:
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 111, 96, ev(args[0]))
        elif args[0].upper().startswith("WR_") or ".reg" in fset:
            w = _put_bits(w, 121, 121, 1)
            w = _put_bits(w, 85, 80, ev(args[0]))
        else:
            w = _put_bits(w, 121, 121, 0)
            w = _put_bits(w, 111, 96, ev(args[0]))
        return w

    if mn == "repeat":
        w = _put_bits(w, 127, 122, 0x0F)
        w = _put_bits(w, 108, 96, ev(args[0]))
        if len(args) > 1: w = _put_bits(w, 63, 48, ev(args[1]))
        if len(args) > 2: w = _put_bits(w, 47, 32, ev(args[2]))
        if len(args) > 3: w = _put_bits(w, 31, 16, ev(args[3]))
        if len(args) > 4: w = _put_bits(w, 15, 0,  ev(args[4]))
        return w

    if mn == "evt":
        w = _put_bits(w, 127, 122, 0x09)
        w = _put_bits(w, 121, 121, 1 if ".high" in fset else 0)
        tp = 1 if ".cpu" in fset else (2 if ".ext" in fset else (3 if ".int" in fset else 0))
        w = _put_bits(w, 120, 119, tp)
        ev_id = ev(args[0]) if args else 0
        w = _put_bits(w, 98, 96, ev_id & 7)
        return w

    if mn == "wait":
        w = _put_bits(w, 127, 122, 0x08)
        tp = 1 if ".cpu" in fset else (2 if ".ext" in fset else (3 if ".int" in fset else 0))
        w = _put_bits(w, 120, 119, tp)
        w = _put_bits(w, 102, 96, ev(args[0]) if args else 0)
        return w

    if mn == "sync":
        w = _put_bits(w, 127, 122, 0x07)
        tp = 1 if ".pdma" in fset else (2 if ".thread" in fset else (3 if ".dsp" in fset else 0))
        w = _put_bits(w, 121, 120, tp)
        if args:
            w = _put_bits(w, 4, 0, ev(args[0]))
        return w

    if mn == "dsp":
        w = _put_bits(w, 127, 122, 0x2E)
        w = _put_bits(w, 121, 121, 1 if ".block" in fset else 0)
        if len(args) >= 4:
            # RSDK 4-word format: dsp [.block], bits_120_96, bits_95_64, bits_63_32, bits_31_0
            w = _put_bits(w, 120, 96, ev(args[0]))
            w = _put_bits(w, 95, 64, ev(args[1]))
            w = _put_bits(w, 63, 32, ev(args[2]))
            w = _put_bits(w, 31, 0, ev(args[3]))
        elif args:
            w = _put_bits(w, 62, 0, ev(args[0]))
        return w

    if mn == "thread":
        w = _put_bits(w, 127, 122, 0x10)
        w = _put_bits(w, 3, 0, ev(args[0]) if args else 0)
        return w

    if mn == "watchdog":
        w = _put_bits(w, 127, 122, 0x0A)
        for k, v in _WDOG_TR_ENC.items():
            if k in fset:
                w = _put_bits(w, 121, 120, v)
        for k, v in _WDOG_OP_ENC.items():
            if k in fset:
                w = _put_bits(w, 117, 116, v)
        for k, v in _WDOG_EV_ENC.items():
            if k in fset:
                w = _put_bits(w, 114, 112, v)
        if args:
            w = _put_bits(w, 23, 0, ev(args[0]))
        return w

    if mn in ("rdx4", "irdx4"):
        w = _put_bits(w, 127, 122, 0x22 if mn == "rdx4" else 0x2B)
        w = _put_bits(w, 121, 121, 1 if ".cmplx" in fset else 0)
        wt = 0
        for k, v in _WIN_TYPE_ENC.items():
            if k in fset:
                wt = v
        w = _put_bits(w, 120, 119, wt)
        rnd = 0
        for fl in flags:
            if fl.startswith(".round"):
                rnd = int(fl[6:])
        w = _put_bits(w, 118, 116, rnd)
        w = _put_bits(w, 114, 114, 1 if ".adptv" in fset else 0)
        w = _put_bits(w, 113, 113, 1 if ".23down" in fset else 0)
        w = _put_bits(w, 112, 112, 1 if ".qext" in fset else 0)
        for k, v in _FFT_REPEAT_ENC.items():
            if k in fset:
                w = _put_bits(w, 111, 110, v)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        mm = 0 if ".immed" in fset else (1 if ".const" in fset else 2)
        w = _put_bits(w, 9, 8, mm)
        w = _put_bits(w, 7, 7, 1 if ".shift_wr" in fset else 0)
        sh = 0
        for k, v in _SHFT_ENC.items():
            if k in fset:
                sh = v
        w = _put_bits(w, 6, 4, sh)
        for k, v in _OVS_ENC.items():
            if k in fset:
                w = _put_bits(w, 3, 0, v)
        # Support leading adptv_wr/shft_wr before first comma (RSDK style) as well as trailing
        min_tail = 5 if ind else 6
        if len(head_ops) == 1 and len(comma_ops) >= min_tail:
            w = _put_bits(w, 15, 10, ev(head_ops[0]))
            vargs = comma_ops
        else:
            vargs = args
        # Direct:   vec, src, dst, src_inc, dst_inc, coef [, mca_inc [, adptv_wr]] (or [, cc_re] for .immed)
        # Indirect: vec, WR_x,     src_inc, dst_inc, coef [, mca_inc [, adptv_wr]]
        w = _put_bits(w, 108, 96, ev(vargs[0]))
        w = _put_bits(w, 95, 80, ev(vargs[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(vargs[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(vargs[k]))
        w = _put_bits(w, 39, 32, ev(vargs[k + 1]))
        w = _put_bits(w, 63, 48, ev(vargs[k + 2]))
        if mm == 0:
            if len(vargs) > k + 3:
                w = _put_bits(w, 31, 16, ev(vargs[k + 3]))
        else:
            for fk, fv in _MCA_MOD_ENC.items():
                if fk in fset:
                    w = _put_bits(w, 31, 28, fv)
            for fk, fv in _ADPTV_OFST_ENC.items():
                if fk in fset:
                    w = _put_bits(w, 27, 25, fv)
            if len(vargs) > k + 3:
                w = _put_bits(w, 24, 16, ev(vargs[k + 3]))
            if len(vargs) > k + 4:
                w = _put_bits(w, 15, 10, ev(vargs[k + 4]))
        return w

    if mn in ("rdx2", "irdx2"):
        w = _put_bits(w, 127, 122, 0x23 if mn == "rdx2" else 0x2C)
        w = _put_bits(w, 121, 121, 1 if ".cmplx" in fset else 0)
        rnd = 0
        for fl in flags:
            if fl.startswith(".round"):
                rnd = int(fl[6:])
        w = _put_bits(w, 118, 116, rnd)
        w = _put_bits(w, 115, 115, 1 if ".opsplit" in fset else 0)
        w = _put_bits(w, 114, 114, 1 if ".adptv" in fset else 0)
        w = _put_bits(w, 113, 113, 1 if ".23down" in fset else 0)
        w = _put_bits(w, 112, 112, 1 if ".qext" in fset else 0)
        for k, v in _FFT_REPEAT_ENC.items():
            if k in fset:
                w = _put_bits(w, 111, 110, v)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        w = _put_bits(w, 7, 7, 1 if ".shift_wr" in fset else 0)
        sh = 0
        for k, v in _SHFT_ENC.items():
            if k in fset:
                sh = v
        w = _put_bits(w, 6, 4, sh)
        for k, v in _OVS_ENC.items():
            if k in fset:
                w = _put_bits(w, 3, 0, v)
        for k, v in _ADPTV_OFST_ENC.items():
            if k in fset:
                w = _put_bits(w, 27, 25, v)
        min_tail = 5 if ind else 6
        if len(head_ops) == 1 and len(comma_ops) >= min_tail:
            w = _put_bits(w, 15, 10, ev(head_ops[0]))
            vargs = comma_ops
        else:
            vargs = args
        w = _put_bits(w, 108, 96, ev(vargs[0]))
        w = _put_bits(w, 95, 80, ev(vargs[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(vargs[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(vargs[k]))
        w = _put_bits(w, 39, 32, ev(vargs[k + 1]))
        if len(vargs) > k + 2:
            w = _put_bits(w, 63, 48, ev(vargs[k + 2]))
        if len(vargs) > k + 3:
            w = _put_bits(w, 15, 10, ev(vargs[k + 3]))
        return w

    if mn == "win":
        w = _put_bits(w, 127, 122, 0x21)
        w = _put_bits(w, 121, 121, 1 if ".cmplx" in fset else 0)
        wt = 3
        for k, v in _WIN_TYPE_ENC.items():
            if k in fset:
                wt = v
        w = _put_bits(w, 120, 119, wt)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        mm = 2
        if ".immed" in fset: mm = 0
        elif ".const" in fset: mm = 1
        elif ".caddr" in fset: mm = 2
        w = _put_bits(w, 9, 8, mm)
        w = _put_bits(w, 7, 7, 1 if ".shift_wr" in fset else 0)
        sh = 0
        for k, v in _SHFT_ENC.items():
            if k in fset:
                sh = v
        w = _put_bits(w, 6, 4, sh)
        min_tail = 5 if ind else 6
        if len(head_ops) == 1 and len(comma_ops) >= min_tail:
            w = _put_bits(w, 15, 10, ev(head_ops[0]))
            vargs = comma_ops
        else:
            vargs = args
        w = _put_bits(w, 108, 96, ev(vargs[0]))
        w = _put_bits(w, 95, 80, ev(vargs[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(vargs[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(vargs[k]))
        w = _put_bits(w, 39, 32, ev(vargs[k + 1]))
        w = _put_bits(w, 63, 48, ev(vargs[k + 2]))
        if mm == 0:
            if len(vargs) > k + 3:
                w = _put_bits(w, 31, 16, ev(vargs[k + 3]))
        else:
            for fk, fv in _MCA_MOD_ENC.items():
                if fk in fset:
                    w = _put_bits(w, 31, 28, fv)
            for fk, fv in _ADPTV_OFST_ENC.items():
                if fk in fset:
                    w = _put_bits(w, 27, 25, fv)
            if len(vargs) > k + 3:
                w = _put_bits(w, 24, 16, ev(vargs[k + 3]))
            if len(vargs) > k + 4:
                w = _put_bits(w, 15, 10, ev(vargs[k + 4]))
        return w

    if mn == "copy":
        w = _put_bits(w, 127, 122, 0x25)
        dt = 2 if ".log2" in fset else (1 if ".cmplx" in fset else 0)
        w = _put_bits(w, 121, 120, dt)
        ct = 0
        for fl in flags:
            nm = fl[1:]
            if nm in _COPY_TYPE_ENC:
                ct = _COPY_TYPE_ENC[nm]
        w = _put_bits(w, 116, 112, ct)
        w = _put_bits(w, 117, 117, 1 if ".rst_wr" in fset else 0)
        w = _put_bits(w, 111, 111, 1 if ".reset_values" in fset else 0)
        w = _put_bits(w, 110, 110, 1 if ".mask" in fset else 0)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        if ".abs_abs" in fset or ".abs_abs_proc" in fset:
            w = _put_bits(w, 119, 118, 1)
        elif ".abs_mag" in fset or ".abs_mag_proc" in fset:
            w = _put_bits(w, 119, 118, 2)

        if ct == 11:
            # 4 args (standard): vec, dst, dst_inc, cp_mask
            # 5 args (with src): vec, src, dst, dst_inc, cp_mask
            # 6 args (full):     vec, src, dst, src_inc, dst_inc, cp_mask
            w = _put_bits(w, 108, 96, ev(args[0]))
            if len(args) >= 6:
                w = _put_bits(w, 95, 80, ev(args[1]))
                w = _put_bits(w, 79, 64, ev(args[2]))
                w = _put_bits(w, 47, 40, ev(args[3]))
                w = _put_bits(w, 39, 32, ev(args[4]))
                w = _put_bits(w, 31, 0, ev(args[5]))
            elif len(args) == 5:
                w = _put_bits(w, 95, 80, ev(args[1]))
                w = _put_bits(w, 79, 64, ev(args[2]))
                w = _put_bits(w, 39, 32, ev(args[3]))
                w = _put_bits(w, 31, 0, ev(args[4]))
            else:
                w = _put_bits(w, 79, 64, ev(args[1]))
                w = _put_bits(w, 39, 32, ev(args[2]))
                if len(args) > 3:
                    w = _put_bits(w, 31, 0, ev(args[3]))
        else:
            # Direct:   copy.<type> vec, src, dst, src_inc, dst_inc [, blk_src, blk_dst] | [, cp_mask]
            # Indirect: copy.<type>.ind vec, WR_x, src_inc, dst_inc [, ...]
            w = _put_bits(w, 108, 96, ev(args[0]))
            w = _put_bits(w, 95, 80, ev(args[1]))
            if not ind:
                w = _put_bits(w, 79, 64, ev(args[2]))
            k = 2 if ind else 3
            w = _put_bits(w, 47, 40, ev(args[k]))
            w = _put_bits(w, 39, 32, ev(args[k + 1]))
            if ct in (3, 13, 14, 15, 16) and len(args) >= k + 4:
                w = _put_bits(w, 63, 56, ev(args[k + 2]))
                w = _put_bits(w, 54, 48, ev(args[k + 3]))
                if len(args) >= k + 5:
                    w = _put_bits(w, 31, 0, ev(args[k + 4]))
            elif ct in (1, 2, 17, 18, 19, 20) and len(args) >= k + 3:
                if len(args) == k + 3:
                    w = _put_bits(w, 31, 0, ev(args[k + 2]))
                else:
                    w = _put_bits(w, 15, 0, ev(args[k + 2]))
                    w = _put_bits(w, 31, 16, ev(args[k + 3]))
            elif ct == 21 and len(args) >= k + 3:
                w = _put_bits(w, 63, 48, ev(args[k + 2]))
                if len(args) >= k + 4:
                    w = _put_bits(w, 31, 0, ev(args[k + 3]))
            elif len(args) >= k + 3:
                w = _put_bits(w, 31, 0, ev(args[k + 2]))
        return w

    if mn == "vmt":
        w = _put_bits(w, 127, 122, 0x26)
        w = _put_bits(w, 121, 121, 1 if ".rst_sum" in fset else 0)
        w = _put_bits(w, 120, 120, 1 if ".cmplx" in fset else 0)
        sq1 = 1 if ".sq1" in fset else 0
        w = _put_bits(w, 119, 119, sq1)
        s1 = 0
        if ".abs_sq2s1" in fset: s1 = 1
        elif ".mag_sq2s1" in fset: s1 = 2
        elif ".conj_sq2s1" in fset: s1 = 3
        w = _put_bits(w, 118, 117, s1)
        s2 = 0
        if ".shift_sq2s2" in fset or ".shft_sq2s2" in fset: s2 = 1
        elif ".wr_off_sq2s2" in fset or ".off_sq2s2" in fset: s2 = 2
        elif ".imm_off_sq2s2" in fset or ".imm_off_sqs2" in fset: s2 = 3
        elif ".vec_sq2s2" in fset: s2 = 4
        elif ".vec_shift_sq2s2" in fset: s2 = 5
        elif ".atan2_sq2s2" in fset: s2 = 6
        elif ".vec_sub_sq2s2" in fset: s2 = 7
        w = _put_bits(w, 116, 114, s2)
        s3 = 1 if ".sum_sq2s3" in fset else 0
        w = _put_bits(w, 113, 113, s3)
        w = _put_bits(w, 112, 112, 1 if ".op_on" in fset else 0)
        ip = 2 if (".in_48" in fset or ".in_48packed" in fset) else (1 if ".in_24im" in fset else 0)
        w = _put_bits(w, 111, 110, ip)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)

        # Head tokens before the first comma may carry s2 WR/imm (and imdt for s2==3, or s3 WR)
        tail_min = 4 if ind else 5
        if s2 in (1, 2, 3, 4, 5, 6, 7) and head_ops and len(comma_ops) >= tail_min:
            w = _put_bits(w, 15, 0, ev(head_ops[0]))
            if len(head_ops) >= 2:
                if s2 == 3:
                    w = _put_bits(w, 31, 16, ev(head_ops[1]))
                else:
                    w = _put_bits(w, 63, 48, ev(head_ops[1]))
            vargs = comma_ops
        else:
            idx = 0
            if s2 in (1, 2, 3, 4, 5, 6, 7) and len(args) > tail_min:
                w = _put_bits(w, 15, 0, ev(args[0]))
                idx = 1
                if len(args) - idx > tail_min:
                    if s2 == 3:
                        w = _put_bits(w, 31, 16, ev(args[1]))
                    else:
                        w = _put_bits(w, 63, 48, ev(args[1]))
                    idx = 2
            vargs = args[idx:]
        w = _put_bits(w, 108, 96, ev(vargs[0]))
        w = _put_bits(w, 95, 80, ev(vargs[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(vargs[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(vargs[k]))
        w = _put_bits(w, 39, 32, ev(vargs[k + 1]))
        if len(vargs) > k + 2:
            w = _put_bits(w, 63, 48, ev(vargs[k + 2]))
        return w

    if mn in ("scp", "fir"):
        w = _put_bits(w, 127, 122, 0x2A if mn == "scp" else 0x29)
        w = _put_bits(w, 121, 121, 1 if ".cmplx" in fset else 0)
        cm = 0
        if ".cmplx_win" in fset: cm = 1
        elif ".coef_im" in fset or ".real_win_im_tram" in fset: cm = 2
        elif ".coef_re" in fset or ".real_win_real_tram" in fset: cm = 3
        w = _put_bits(w, 120, 119, cm)
        if mn == "fir":
            w = _put_bits(w, 116, 116, 1 if ".const_init" in fset else 0)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        w = _put_bits(w, 7, 7, 1 if ".shift_wr" in fset else 0)
        sh = 0
        for k, v in _SHFT_ENC.items():
            if k in fset:
                sh = v
        w = _put_bits(w, 6, 4, sh)
        for k, v in _ADPTV_OFST_ENC.items():
            if k in fset:
                w = _put_bits(w, 27, 25, v)
        taps = ev(args[0])
        w = _put_bits(w, 115, 112, taps & 0xF)
        w = _put_bits(w, 108, 96, ev(args[1]))
        w = _put_bits(w, 95, 80, ev(args[2]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(args[3]))
        k = 3 if ind else 4
        w = _put_bits(w, 47, 40, ev(args[k]))
        w = _put_bits(w, 39, 32, ev(args[k + 1]))
        w = _put_bits(w, 63, 48, ev(args[k + 2]))
        if len(args) > k + 3:
            w = _put_bits(w, 15, 10, ev(args[k + 3]))
        return w

    if mn == "hist":
        w = _put_bits(w, 127, 122, 0x24)
        dt = 2 if ".log2" in fset else (1 if ".cmplx" in fset else 0)
        w = _put_bits(w, 121, 120, dt)
        pre = 1 if (".abs_abs" in fset or ".abs_abs_proc" in fset) else (
              2 if (".abs_mag" in fset or ".abs_mag_proc" in fset) else 0)
        w = _put_bits(w, 119, 118, pre)
        hm = 0
        if ".read" in fset: hm = 1
        elif ".acc" in fset: hm = 2
        elif ".store" in fset: hm = 3
        w = _put_bits(w, 117, 116, hm)
        bs = 2 if ".64bins" in fset else (1 if ".32bins" in fset else 0)
        w = _put_bits(w, 115, 114, bs)
        pk = 2 if ".pack" in fset else (1 if ".no_pack_im" in fset else 0)
        w = _put_bits(w, 111, 110, pk)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        w = _put_bits(w, 0, 0, 1 if ".24bits" in fset else 0)
        w = _put_bits(w, 108, 96, ev(args[0]))
        w = _put_bits(w, 95, 80, ev(args[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(args[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(args[k]))
        w = _put_bits(w, 39, 32, ev(args[k + 1]))
        if len(args) > k + 2:
            w = _put_bits(w, 15, 10, ev(args[k + 2]))
        return w

    if mn == "maxs":
        w = _put_bits(w, 127, 122, 0x27)
        dt = 2 if ".log2" in fset else (1 if ".cmplx" in fset else 0)
        w = _put_bits(w, 121, 120, dt)
        pre = 1 if (".abs_abs" in fset or ".abs_abs_proc" in fset) else (
              2 if (".abs_mag" in fset or ".abs_mag_proc" in fset) else 0)
        w = _put_bits(w, 119, 118, pre)
        w = _put_bits(w, 116, 116, 1 if ".tag_in" in fset else 0)
        mode = 0
        if ".lm" in fset: mode = 1
        elif ".lmth" in fset: mode = 2
        elif ".th" in fset: mode = 3
        w = _put_bits(w, 115, 114, mode)
        w = _put_bits(w, 113, 113, 1 if ".cyc_ext" in fset else 0)
        ip = 2 if (".in_48" in fset or ".in_48packed" in fset) else (1 if ".in_24im" in fset else 0)
        w = _put_bits(w, 111, 110, ip)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        w = _put_bits(w, 23, 23, 1 if ".preload" in fset else 0)
        w = _put_bits(w, 22, 22, 1 if ".ge_thld" in fset else 0)
        om = 1 if ".tag" in fset else (2 if ".idx" in fset else 0)
        w = _put_bits(w, 21, 20, om)
        bf = 1 if ".16bits" in fset else (2 if ".24bits" in fset else 0)
        w = _put_bits(w, 19, 18, bf)
        mxn = 1 if ".maxsn_16" in fset else (2 if ".maxsn_8" in fset else (3 if ".maxsn_4" in fset else 0))
        w = _put_bits(w, 17, 16, mxn)
        w = _put_bits(w, 108, 96, ev(args[0]))
        w = _put_bits(w, 95, 80, ev(args[1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(args[2]))
        k = 2 if ind else 3
        w = _put_bits(w, 47, 40, ev(args[k]))
        w = _put_bits(w, 39, 32, ev(args[k + 1]))
        if len(args) > k + 2:
            w = _put_bits(w, 15, 0, ev(args[k + 2]))
        return w

    if mn == "pdma":
        w = _put_bits(w, 127, 122, 0x28)
        w = _put_bits(w, 121, 121, 1 if ".ind" in fset else 0)
        w = _put_bits(w, 120, 120, 1 if ".signext" in fset else 0)
        pk = 0
        for fl in flags:
            if fl in _PDMA_PACK_ENC:
                pk = _PDMA_PACK_ENC[fl]
            elif fl.startswith(".pack") and fl[5:].isdigit():
                pk = int(fl[5:]) & 0x3F
        w = _put_bits(w, 119, 114, pk)
        w = _put_bits(w, 113, 113, 1 if ".opram2sysram" in fset else 0)
        w = _put_bits(w, 112, 112, 1 if ".sync" in fset else 0)
        w = _put_bits(w, 111, 96, ev(args[0]))
        w = _put_bits(w, 95, 64, ev(args[1]))
        w = _put_bits(w, 63, 48, ev(args[2]))
        w = _put_bits(w, 47, 36, ev(args[3]))
        w = _put_bits(w, 35, 24, ev(args[4]))
        w = _put_bits(w, 23, 12, ev(args[5]))
        w = _put_bits(w, 11, 0,  ev(args[6]))
        return w

    if mn == "sort":
        w = _put_bits(w, 127, 122, 0x2D)
        dt = 2 if ".log2" in fset else (1 if ".cmplx" in fset else 0)
        w = _put_bits(w, 121, 120, dt)
        pre = 1 if (".abs_abs" in fset or ".abs_abs_proc" in fset) else (
              2 if (".abs_mag" in fset or ".abs_mag_proc" in fset) else 0)
        w = _put_bits(w, 119, 118, pre)
        for fl in flags:
            if fl.startswith(".rank") and fl[5:].isdigit():
                w = _put_bits(w, 21, 18, int(fl[5:]))
        ss = 2 if ".ss16" in fset else (1 if ".ss8" in fset else 0)
        w = _put_bits(w, 17, 16, ss)
        ip = 2 if (".in_48" in fset or ".in_48packed" in fset) else (1 if ".in_24im" in fset else 0)
        w = _put_bits(w, 111, 110, ip)
        ind = 1 if ".ind" in fset else 0
        w = _put_bits(w, 109, 109, ind)
        # RSDK syntax: sort ... THR_INDEX, vec, src, dst, si, di (or without THR_INDEX)
        tail_min = 4 if ind else 5
        idx = 0
        if len(args) > tail_min:
            w = _put_bits(w, 115, 112, ev(args[0]))
            idx = 1
        w = _put_bits(w, 108, 96, ev(args[idx]))
        w = _put_bits(w, 95, 80, ev(args[idx + 1]))
        if not ind:
            w = _put_bits(w, 79, 64, ev(args[idx + 2]))
        k = idx + (2 if ind else 3)
        w = _put_bits(w, 47, 40, ev(args[k]))
        w = _put_bits(w, 39, 32, ev(args[k + 1]))
        return w

    raise ValueError(f"Unsupported SPT 3.x mnemonic '{mn}' in statement: {stmt}")


def _preprocess_lines(
    source: str,
    *,
    include_dirs: list[Path],
    syms: dict[str, int],
    base_va: int,
) -> list[tuple[int, str]]:
    """Preprocess `.include`, `.set`, `.if/.elseif/.else/.endif`, `.ifdef`, and labels."""
    cleaned = _strip_comments(source)
    raw_lines = cleaned.splitlines()

    # Conditional stack entries: [parent_active, branch_taken, cur_active]
    cond_stack: list[list[bool]] = []
    # C preprocessor macros: name -> (param_list_or_None, body)
    macros: dict[str, tuple[list[str] | None, str]] = {}
    stmts: list[tuple[int, str]] = []
    pc = base_va

    def _is_active() -> bool:
        return all(frame[2] for frame in cond_stack)

    def _expand_macros(text: str) -> str:
        if not macros:
            return text
        for _ in range(12):
            changed = False
            # 1) Function-like macros: NAME(arg0, arg1, ...)
            for mname, (params, body) in macros.items():
                if params is None or (mname + "(") not in text:
                    continue
                out_parts: list[str] = []
                i = 0
                n = len(text)
                mlen = len(mname)
                while i < n:
                    idx = text.find(mname, i)
                    if idx < 0:
                        out_parts.append(text[i:])
                        break
                    prev_ok = (idx == 0) or not (text[idx - 1].isalnum() or text[idx - 1] == "_")
                    j = idx + mlen
                    if prev_ok and j < n and text[j] == "(":
                        depth = 0
                        k = j
                        while k < n:
                            if text[k] == "(":
                                depth += 1
                            elif text[k] == ")":
                                depth -= 1
                                if depth == 0:
                                    break
                            k += 1
                        if depth == 0:
                            call_args = _split_args(text[j + 1 : k])
                            if len(call_args) == len(params):
                                rep = body
                                for pname, aval in zip(params, call_args):
                                    rep = re.sub(rf"\b{re.escape(pname)}\b", f"({aval})", rep)
                                out_parts.append(text[i:idx])
                                out_parts.append(rep)
                                i = k + 1
                                changed = True
                                continue
                    out_parts.append(text[i : idx + 1])
                    i = idx + 1
                text = "".join(out_parts)
            # 2) Object-like macros
            for mname, (params, body) in macros.items():
                if params is not None or mname not in text:
                    continue
                new_text = re.sub(rf"\b{re.escape(mname)}\b", body, text)
                if new_text != text:
                    text = new_text
                    changed = True
            if not changed:
                break
        return text

    def _process(lines: list[str]) -> None:
        nonlocal pc
        for raw in lines:
            line = raw.strip()
            if not line:
                continue

            # Conditional directives (always evaluated)
            if line.startswith(".ifdef "):
                sym = line[7:].strip()
                parent = _is_active()
                cond = parent and (sym in syms or sym in macros or resolve_builtin_sym(sym) is not None)
                cond_stack.append([parent, cond, cond])
                continue
            if line.startswith(".ifndef "):
                sym = line[8:].strip()
                parent = _is_active()
                cond = parent and (sym not in syms and sym not in macros and resolve_builtin_sym(sym) is None)
                cond_stack.append([parent, cond, cond])
                continue
            if line.startswith(".if "):
                parent = _is_active()
                cond = parent and (eval_expr(_expand_macros(line[4:]), syms, pc) != 0)
                cond_stack.append([parent, cond, cond])
                continue
            if line.startswith(".elseif "):
                frame = cond_stack[-1]
                if frame[0] and not frame[1]:
                    cond = eval_expr(_expand_macros(line[8:]), syms, pc) != 0
                    frame[1] = cond
                    frame[2] = cond
                else:
                    frame[2] = False
                continue
            if line == ".else":
                frame = cond_stack[-1]
                if frame[0] and not frame[1]:
                    frame[1] = True
                    frame[2] = True
                else:
                    frame[2] = False
                continue
            if line == ".endif":
                cond_stack.pop()
                continue

            if not _is_active():
                continue

            # C preprocessor `#include` and `#define`
            if line.startswith("#include "):
                inc_name = line[9:].strip().strip('"').strip("'").strip("<>")
                for d in include_dirs:
                    cand = d / inc_name
                    if cand.exists():
                        _process(_strip_comments(cand.read_text(errors="ignore")).splitlines())
                        break
                continue
            if line.startswith("#define "):
                rest = line[8:].strip()
                m_fn = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)\s*(.*)$", rest)
                if m_fn:
                    p_list = [p.strip() for p in m_fn.group(2).split(",") if p.strip()]
                    macros[m_fn.group(1)] = (p_list, m_fn.group(3).strip())
                else:
                    m_obj = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$", rest)
                    if m_obj:
                        macros[m_obj.group(1)] = (None, m_obj.group(2).strip() or "1")
                continue

            if line.startswith(".include "):
                inc_name = line[9:].strip().strip('"').strip("'")
                if inc_name in ("oram.inc", "tram.inc", "wr.inc", "oram3.inc", "tram3.inc", "wr3.inc"):
                    continue  # Built-in S32R41 address resolution
                found = None
                for d in include_dirs:
                    cand = d / inc_name
                    if cand.exists():
                        found = cand
                        break
                if found is not None:
                    _process(_strip_comments(found.read_text(errors="ignore")).splitlines())
                continue

            if line.startswith((".section", ".global", ".extern")):
                continue
            if line.startswith(".error"):
                raise RuntimeError(f"SPT assembler .error: {line}")

            line = _expand_macros(line)

            if line.startswith(".set "):
                rest = line[5:].strip()
                parts = _split_args(rest)
                if len(parts) >= 2:
                    name = parts[0].strip()
                    syms[name] = eval_expr(parts[1], syms, pc)
                continue

            # Labels (may be followed by an instruction on the same line)
            while ":" in line:
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", line)
                if not m:
                    break
                syms[m.group(1)] = pc
                line = m.group(2).strip()
            if not line:
                continue

            stmts.append((pc, line))
            pc += 16

    _process(raw_lines)
    return stmts


def assemble_pspt(
    source: str,
    *,
    base_va: int = 0x0,
    defines: Mapping[str, int] | None = None,
    include_dirs: list[Path | str] | None = None,
) -> tuple[bytes, dict[str, int]]:
    """Assemble SPT 3.5 `.pspt` text into 128-bit little-endian machine code."""
    syms: dict[str, int] = dict(_BUILTIN_SYMS)
    if defines:
        syms.update({k: int(v) for k, v in defines.items()})
    inc_paths = [Path(d) for d in (include_dirs or [])]

    stmts = _preprocess_lines(source, include_dirs=inc_paths, syms=syms, base_va=base_va)
    out = bytearray()
    for pc, stmt in stmts:
        word = _encode_insn(stmt, pc, syms)
        out.extend(word.to_bytes(16, "little"))
    return bytes(out), syms


def assemble_pspt_file(
    path: Path | str,
    *,
    base_va: int = 0x0,
    defines: Mapping[str, int] | None = None,
    include_dirs: list[Path | str] | None = None,
) -> tuple[bytes, dict[str, int]]:
    p = Path(path)
    incs: list[Path | str] = [p.parent]
    if include_dirs:
        incs.extend(include_dirs)
    return assemble_pspt(p.read_text(errors="ignore"), base_va=base_va, defines=defines, include_dirs=incs)
