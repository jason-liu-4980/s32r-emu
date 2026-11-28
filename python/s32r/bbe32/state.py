# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Architectural state and integer/float bit helpers for ConnX BBE32EP + NXP BBX."""

from __future__ import annotations

import copy
import math
import struct
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Fixed-width bit helpers
# ---------------------------------------------------------------------------

def u32(x: int) -> int:
    return x & 0xFFFFFFFF


def s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def u16(x: int) -> int:
    return x & 0xFFFF


def s16(x: int) -> int:
    x &= 0xFFFF
    return x - 0x10000 if (x & 0x8000) else x


def s8(x: int) -> int:
    x &= 0xFF
    return x - 0x100 if (x & 0x80) else x


def s24(x: int) -> int:
    x &= 0xFFFFFF
    return x - 0x1000000 if (x & 0x800000) else x


def sat24(x: int) -> int:
    if x > 0x7FFFFF:
        return 0x7FFFFF
    if x < -0x800000:
        return -0x800000
    return x


def sat16(x: int) -> int:
    if x > 0x7FFF:
        return 0x7FFF
    if x < -0x8000:
        return -0x8000
    return x


def sat_u16(x: int) -> int:
    if x > 0xFFFF:
        return 0xFFFF
    if x < 0:
        return 0
    return x


def s40(x: int) -> int:
    x &= 0xFFFFFFFFFF
    return x - 0x10000000000 if (x & 0x8000000000) else x


def sat40(x: int) -> int:
    if x > 0x7FFFFFFFFF:
        return 0x7FFFFFFFFF
    if x < -0x8000000000:
        return -0x8000000000
    return x


def s56(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFF
    return x - 0x100000000000000 if (x & 0x80000000000000) else x


def sat56(x: int) -> int:
    if x > 0x7FFFFFFFFFFFFF:
        return 0x7FFFFFFFFFFFFF
    if x < -0x80000000000000:
        return -0x80000000000000
    return x


_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack
_PACK_U32 = struct.Struct("<I").pack
_UNPACK_U32 = struct.Struct("<I").unpack


def f32_to_u32(val: float) -> int:
    try:
        return _UNPACK_U32(_PACK_F32(val))[0]
    except OverflowError:
        return 0xFF800000 if val < 0.0 else 0x7F800000


def u32_to_f32(bits: int) -> float:
    return _UNPACK_F32(_PACK_U32(bits & 0xFFFFFFFF))[0]


def round_f32(val: float) -> float:
    """Round Python float (f64) to IEEE-754 binary32 (round-to-nearest-even)."""
    try:
        return _UNPACK_F32(_PACK_F32(val))[0]
    except OverflowError:
        return -math.inf if val < 0.0 else math.inf


# ---------------------------------------------------------------------------
# Architectural State
# ---------------------------------------------------------------------------

# Virtual physical AR depth: 64 windows (256 registers) so deep bare-metal
# call8/call12 stacks execute without needing WindowOverflow exception handlers.
NUM_PHYS_WINDOWS = 64
NUM_PHYS_AR = NUM_PHYS_WINDOWS * 4


@dataclass
class Bbe32State:
    """Complete functional register & control state for S32R41 ConnX BBE32EP + BBX."""

    # Program counter & execution counters
    pc: int = 0
    steps: int = 0
    ccount: int = 0

    # Windowed integer register file (logical a0..a15 = ar[(windowbase*4 + i) % NUM_PHYS_AR])
    ar: list[int] = field(default_factory=lambda: [0] * NUM_PHYS_AR)
    windowbase: int = 0
    windowstart: int = 1
    ps: int = 0x00040000  # WOE=1 (bit 18)

    # Zero-overhead loop registers
    lbeg: int = 0
    lend: int = 0
    lcount: int = 0

    # Shift amount & circular buffer registers
    sar: int = 0
    cbegin: int = 0
    cend: int = 0

    # Scalar 16-bit boolean register file (b0..b15)
    br: int = 0

    # 16 x 256-bit vector registers v0..v15 (also host scalar VFPU in lane 0 bytes [0:4])
    v: list[bytearray] = field(default_factory=lambda: [bytearray(32) for _ in range(16)])

    # 8 x 16-bit vector boolean registers vb0..vb7
    vb: list[int] = field(default_factory=lambda: [0] * 8)

    # 8 x 112-bit vector select registers s0..s7 (stored as 16 x 7-bit lane indices)
    s: list[list[int]] = field(default_factory=lambda: [[0] * 16 for _ in range(8)])

    # 4 x 256-bit vector alignment registers u0..u3 (+ byte offset mod 32 for unaligned streams)
    u: list[bytearray] = field(default_factory=lambda: [bytearray(32) for _ in range(4)])
    u_off: list[int] = field(default_factory=lambda: [0] * 4)

    # 4 x 640-bit wide accumulators wv0..wv3 (16 x signed 40-bit lanes)
    wv: list[list[int]] = field(default_factory=lambda: [[0] * 16 for _ in range(4)])

    # NXP BBX radar extension register files:
    # 16 x 384-bit lvec0..lvec15 (16 x signed 24-bit lanes)
    lvec: list[list[int]] = field(default_factory=lambda: [[0] * 16 for _ in range(16)])
    # 4 x 896-bit wwv0..wwv3 (16 x signed 56-bit lanes)
    wwv: list[list[int]] = field(default_factory=lambda: [[0] * 16 for _ in range(4)])
    # 4 x 512-bit walign wl0..wl3
    wl: list[bytearray] = field(default_factory=lambda: [bytearray(64) for _ in range(4)])
    wl_off: list[int] = field(default_factory=lambda: [0] * 4)

    # NXP BBX states & user registers
    bbx_state_a: list[int] = field(default_factory=lambda: [0] * 16)
    bbx_state_b: list[int] = field(default_factory=lambda: [0] * 16)
    bbx_state_c: list[int] = field(default_factory=lambda: [0] * 16)
    bbx_state_d: list[int] = field(default_factory=lambda: [0] * 16)
    bbx_state0: bytearray = field(default_factory=lambda: bytearray(16))
    bbx_selects0: int = 0
    bbx_selects1: int = 0
    bbx_opbr0: int = 0
    bbx_opbr1: int = 0
    bbx_opbw0: int = 0
    bbx_ur_fft_states: int = 0
    bbx_ur_opreg: int = 0

    # Floating-point control/status & scalar control flags
    fcr: int = 0
    fsr: int = 0
    scf: int = 0  # 256-bit or 32-bit SCF register saved/restored by bbe_movvscf/bbe_movscfv

    # Special registers dictionary (for rsr.*/wsr.*/xsr.* fallback)
    sregs: dict[str, int] = field(default_factory=lambda: {
        "cpenable": 0x7,
        "memctl": 0,
        "prefctl": 0,
        "vecbase": 0x24140800,
        "intenable": 0,
        "interrupt": 0,
        "prid": 0,
    })

    # CRLU (SPT <-> BBE32 mailbox/register) storage for bbx_scrlu / bbx_lcrlu
    crlu: dict[int, int] = field(default_factory=dict)

    # NXP BBX ORAM banks (bank_id, col_idx) -> 32B/64B vector, SPT W-regs, and SPT command/resp queues
    oram: dict[tuple[int, int], bytearray] = field(default_factory=dict)
    spt_wregs: dict[int, list[int]] = field(default_factory=dict)
    spt_cmd_queue: list[bytes] = field(default_factory=list)
    spt_resp_queue: list[int] = field(default_factory=list)

    # --- Logical AR accessors ---
    def get_a(self, idx: int) -> int:
        return self.ar[(self.windowbase * 4 + idx) % NUM_PHYS_AR]

    def set_a(self, idx: int, val: int) -> None:
        self.ar[(self.windowbase * 4 + idx) % NUM_PHYS_AR] = val & 0xFFFFFFFF

    @property
    def ps_callinc(self) -> int:
        return (self.ps >> 16) & 0x3

    @ps_callinc.setter
    def ps_callinc(self, inc: int) -> None:
        self.ps = (self.ps & ~(0x3 << 16)) | ((inc & 0x3) << 16)

    # --- Scalar FP (lane 0 of v[idx]) ---
    def get_f32_bits(self, idx: int) -> int:
        return struct.unpack_from("<I", self.v[idx], 0)[0]

    def set_f32_bits(self, idx: int, bits: int) -> None:
        struct.pack_into("<I", self.v[idx], 0, bits & 0xFFFFFFFF)

    def get_f32(self, idx: int) -> float:
        return struct.unpack_from("<f", self.v[idx], 0)[0]

    def set_f32(self, idx: int, val: float) -> None:
        struct.pack_into("<I", self.v[idx], 0, f32_to_u32(val))

    # --- Vector views ---
    def get_v_i16(self, idx: int) -> list[int]:
        return list(struct.unpack("<16h", self.v[idx]))

    def get_v_u16(self, idx: int) -> list[int]:
        return list(struct.unpack("<16H", self.v[idx]))

    def set_v_i16(self, idx: int, lanes: list[int]) -> None:
        self.v[idx][:] = struct.pack("<16h", *(s16(x) for x in lanes))

    def set_v_u16(self, idx: int, lanes: list[int]) -> None:
        self.v[idx][:] = struct.pack("<16H", *(x & 0xFFFF for x in lanes))

    def get_v_f32(self, idx: int) -> list[float]:
        return list(struct.unpack("<8f", self.v[idx]))

    def get_v_u32(self, idx: int) -> list[int]:
        return list(struct.unpack("<8I", self.v[idx]))

    def get_v_i32(self, idx: int) -> list[int]:
        return list(struct.unpack("<8i", self.v[idx]))

    def set_v_f32(self, idx: int, lanes: list[float]) -> None:
        self.v[idx][:] = struct.pack("<8I", *(f32_to_u32(x) for x in lanes))

    def set_v_u32(self, idx: int, lanes: list[int]) -> None:
        self.v[idx][:] = struct.pack("<8I", *(x & 0xFFFFFFFF for x in lanes))

    def set_v_i32(self, idx: int, lanes: list[int]) -> None:
        self.v[idx][:] = struct.pack("<8i", *(s32(x) for x in lanes))

    def get_v_u64(self, idx: int) -> list[int]:
        return list(struct.unpack("<4Q", self.v[idx]))

    def set_v_u64(self, idx: int, lanes: list[int]) -> None:
        self.v[idx][:] = struct.pack("<4Q", *(x & 0xFFFFFFFFFFFFFFFF for x in lanes))

    def snapshot(self) -> "Bbe32State":
        return copy.deepcopy(self)
