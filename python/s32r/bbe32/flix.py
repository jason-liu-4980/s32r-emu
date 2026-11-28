# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""FLIX parallel bundle transaction & commit engine.

In Xtensa FLIX, all slots in a bundle read architectural state from BEFORE the bundle
executes and commit all register/memory/PC updates atomically at the end of the cycle.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, Callable

from .memory import Memory
from .state import Bbe32State, NUM_PHYS_AR, f32_to_u32, s16, s32, u32


@dataclass
class BundleTx:
    """Deferred side-effect buffer for one scalar instruction or FLIX bundle."""

    next_pc_override: int | None = None
    branch_taken: bool = False
    windowbase_delta: int = 0
    callinc_set: int | None = None
    # Pending architectural register writes
    ar_writes: list[tuple[int, int]] = field(default_factory=list)  # (logical_idx, val)
    ar_phys_writes: list[tuple[int, int]] = field(default_factory=list)  # (phys_idx, val)
    v_writes: list[tuple[int, bytes]] = field(default_factory=list)  # (v_idx, 32B)
    v_lane0_writes: list[tuple[int, int]] = field(default_factory=list)  # (v_idx, u32 bits)
    vb_writes: list[tuple[int, int]] = field(default_factory=list)  # (vb_idx, u16)
    s_writes: list[tuple[int, list[int]]] = field(default_factory=list)
    u_writes: list[tuple[int, bytes, int]] = field(default_factory=list)  # (u_idx, 32B, off)
    wv_writes: list[tuple[int, list[int]]] = field(default_factory=list)
    lvec_writes: list[tuple[int, list[int]]] = field(default_factory=list)
    wwv_writes: list[tuple[int, list[int]]] = field(default_factory=list)
    wl_writes: list[tuple[int, bytes, int]] = field(default_factory=list)
    br_bit_writes: list[tuple[int, int]] = field(default_factory=list)  # (bit_idx, 0/1)
    br_full_write: int | None = None
    attr_writes: list[tuple[str, Any]] = field(default_factory=list)
    sreg_writes: list[tuple[str, int]] = field(default_factory=list)
    crlu_writes: list[tuple[int, int]] = field(default_factory=list)
    oram_writes: list[tuple[int, int, bytes]] = field(default_factory=list)  # (bank, col, data)
    wreg_writes: list[tuple[int, list[int]]] = field(default_factory=list)  # (wreg_idx, 16x24b)
    spt_resp_pushes: list[int] = field(default_factory=list)
    spt_cmd_pops: int = 0
    mem_writes: list[tuple[int, bytes]] = field(default_factory=list)
    trap: tuple[str, str] | None = None

    # Helper write methods (called by opcode handlers)
    def set_a(self, idx: int, val: int) -> None:
        self.ar_writes.append((idx, val & 0xFFFFFFFF))

    def set_a_abs(self, phys_idx: int, val: int) -> None:
        self.ar_phys_writes.append((phys_idx % NUM_PHYS_AR, val & 0xFFFFFFFF))

    def set_v_bytes(self, idx: int, data: bytes | bytearray) -> None:
        assert len(data) == 32
        self.v_writes.append((idx, bytes(data)))

    def set_v_i16(self, idx: int, lanes: list[int]) -> None:
        self.v_writes.append((idx, struct.pack("<16h", *(s16(x) for x in lanes))))

    def set_v_u16(self, idx: int, lanes: list[int]) -> None:
        self.v_writes.append((idx, struct.pack("<16H", *(x & 0xFFFF for x in lanes))))

    def set_v_f32(self, idx: int, lanes: list[float]) -> None:
        self.v_writes.append((idx, struct.pack("<8I", *(f32_to_u32(x) for x in lanes))))

    def set_v_u32(self, idx: int, lanes: list[int]) -> None:
        self.v_writes.append((idx, struct.pack("<8I", *(x & 0xFFFFFFFF for x in lanes))))

    def set_v_i32(self, idx: int, lanes: list[int]) -> None:
        self.v_writes.append((idx, struct.pack("<8i", *(s32(x) for x in lanes))))

    def set_v_u64(self, idx: int, lanes: list[int]) -> None:
        self.v_writes.append((idx, struct.pack("<4Q", *(x & 0xFFFFFFFFFFFFFFFF for x in lanes))))

    def set_f32_bits(self, idx: int, bits: int) -> None:
        self.v_lane0_writes.append((idx, bits & 0xFFFFFFFF))

    def set_f32(self, idx: int, val: float) -> None:
        self.v_lane0_writes.append((idx, f32_to_u32(val)))

    def set_vb(self, idx: int, val: int) -> None:
        self.vb_writes.append((idx, val & 0xFFFF))

    def set_s(self, idx: int, lanes: list[int]) -> None:
        self.s_writes.append((idx, [x & 0x7F for x in lanes]))

    def set_u(self, idx: int, data: bytes | bytearray, off: int) -> None:
        assert len(data) == 32
        self.u_writes.append((idx, bytes(data), off & 31))

    def set_wv(self, idx: int, lanes: list[int]) -> None:
        self.wv_writes.append((idx, list(lanes)))

    def set_lvec(self, idx: int, lanes: list[int]) -> None:
        self.lvec_writes.append((idx, list(lanes)))

    def set_wwv(self, idx: int, lanes: list[int]) -> None:
        self.wwv_writes.append((idx, list(lanes)))

    def set_wl(self, idx: int, data: bytes | bytearray, off: int) -> None:
        assert len(data) == 64
        self.wl_writes.append((idx, bytes(data), off & 63))

    def set_br_bit(self, idx: int, bit: int) -> None:
        self.br_bit_writes.append((idx, 1 if bit else 0))

    def set_attr(self, name: str, val: Any) -> None:
        self.attr_writes.append((name, val))

    def write_mem(self, addr: int, data: bytes) -> None:
        self.mem_writes.append((addr & 0xFFFFFFFF, data))

    def jump(self, target: int) -> None:
        self.next_pc_override = target & 0xFFFFFFFF
        self.branch_taken = True

    def commit(
        self,
        st: Bbe32State,
        mem: Memory,
        fallthrough_pc: int,
        *,
        crlu_cb: Callable[[int, int], None] | None = None,
    ) -> None:
        """Apply all deferred updates atomically and advance PC (including loop check)."""
        # 1. Logical AR writes (using pre-rotation windowbase)
        for idx, val in self.ar_writes:
            st.set_a(idx, val)
        for pidx, val in self.ar_phys_writes:
            st.ar[pidx] = val

        # 2. Vector, boolean, alignment, accumulator writes
        for idx, data in self.v_writes:
            st.v[idx][:] = data
        for idx, bits in self.v_lane0_writes:
            # ConnX BBE32EP scalar VFPU / 32-bit lane-0 writes zero upper lanes [4:32]
            st.v[idx][:] = b"\x00" * 32
            struct.pack_into("<I", st.v[idx], 0, bits)
        for idx, val in self.vb_writes:
            st.vb[idx] = val
        for idx, lanes in self.s_writes:
            st.s[idx] = lanes
        for idx, data, off in self.u_writes:
            st.u[idx][:] = data
            st.u_off[idx] = off
        for idx, lanes in self.wv_writes:
            st.wv[idx] = lanes
        for idx, lanes in self.lvec_writes:
            st.lvec[idx] = lanes
        for idx, lanes in self.wwv_writes:
            st.wwv[idx] = lanes
        for idx, data, off in self.wl_writes:
            st.wl[idx][:] = data
            st.wl_off[idx] = off

        # 3. Scalar booleans, attributes, special regs, CRLU
        if self.br_full_write is not None:
            st.br = self.br_full_write & 0xFFFF
        for bidx, bit in self.br_bit_writes:
            if bit:
                st.br |= 1 << bidx
            else:
                st.br &= ~(1 << bidx)
        for name, val in self.attr_writes:
            setattr(st, name, val)
        for name, val in self.sreg_writes:
            st.sregs[name] = val & 0xFFFFFFFF
        for reg, val in self.crlu_writes:
            uval = val & 0xFFFFFFFF
            st.crlu[reg] = uval
            if crlu_cb is not None:
                crlu_cb(reg, uval)
        for bank, col, data in self.oram_writes:
            st.oram[(bank, col)] = bytearray(data)
        for widx, lanes in self.wreg_writes:
            st.spt_wregs[widx] = list(lanes)
        for _ in range(self.spt_cmd_pops):
            if st.spt_cmd_queue:
                st.spt_cmd_queue.pop(0)
        for val in self.spt_resp_pushes:
            st.spt_resp_queue.append(val & 0xFFFFFFFF)

        # 4. Memory writes
        for addr, data in self.mem_writes:
            mem.write_bytes(addr, data)

        # 5. Window rotation / CALLINC
        if self.windowbase_delta != 0:
            st.windowbase = (st.windowbase + self.windowbase_delta) % (NUM_PHYS_AR // 4)
        if self.callinc_set is not None:
            st.ps_callinc = self.callinc_set

        # 6. Next PC + Xtensa zero-overhead loop check
        if self.next_pc_override is not None:
            st.pc = self.next_pc_override
        elif fallthrough_pc == st.lend and st.lcount != 0:
            st.lcount = u32(st.lcount - 1)
            st.pc = st.lbeg
        else:
            st.pc = fallthrough_pc

        st.steps += 1
        st.ccount = u32(st.ccount + 1)
