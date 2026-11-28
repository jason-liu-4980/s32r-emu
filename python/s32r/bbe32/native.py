# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""In-process ctypes wrapper around the native C11 `libbbe32` execution core."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Iterator, MutableMapping, Sequence
from enum import IntEnum
from typing import Callable

from ..bus import S32rBus, S32rBusC, find_native_lib
from .state import f32_to_u32, s16, s32, u32, u32_to_f32


class Bbe32Stop(IntEnum):
    OK     = 0
    BUDGET = 1
    UNDEF  = 2
    HOOK   = 3
    TRAP   = 4
    FAULT  = 5


class Bbe32TrapKind(IntEnum):
    NONE    = 0
    BREAK   = 1
    ILL     = 2
    SIMCALL = 3
    UNIMPL  = 4
    NO_INSN = 5
    MEM     = 6


class Bbe32StatsC(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_uint64),
        ("bundles", ctypes.c_uint64),
        ("slots", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
    ]


_HOOK_CB  = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_WATCH_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t)
_TRACE_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
_CRLU_CB  = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32)

_LIB_CACHE: ctypes.CDLL | None = None


def _load_libbbe32() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(find_native_lib("libbbe32")))
    vp   = ctypes.c_void_p
    u8p  = ctypes.POINTER(ctypes.c_uint8)
    u32t = ctypes.c_uint32
    u64t = ctypes.c_uint64
    i32t = ctypes.c_int32
    i32p = ctypes.POINTER(ctypes.c_int32)
    i64p = ctypes.POINTER(ctypes.c_int64)
    u32p = ctypes.POINTER(ctypes.c_uint32)

    lib.bbe32_new.argtypes = [ctypes.POINTER(S32rBusC)]
    lib.bbe32_new.restype  = vp
    lib.bbe32_free.argtypes = [vp]
    lib.bbe32_reset.argtypes = [vp, u32t]
    lib.bbe32_set_strict_mem.argtypes = [vp, ctypes.c_int]
    lib.bbe32_map_ram.argtypes = [vp, u32t, u32t, u8p]
    lib.bbe32_map_ram.restype  = ctypes.c_int
    lib.bbe32_mem_read.argtypes = [vp, u32t, u8p, ctypes.c_size_t]
    lib.bbe32_mem_read.restype  = ctypes.c_int
    lib.bbe32_mem_write.argtypes = [vp, u32t, u8p, ctypes.c_size_t]
    lib.bbe32_mem_write.restype  = ctypes.c_int
    lib.bbe32_invalidate.argtypes = [vp]

    lib.bbe32_step.argtypes = [vp, u64t, ctypes.POINTER(u64t)]
    lib.bbe32_step.restype  = ctypes.c_int
    lib.bbe32_run_until.argtypes = [vp, u32p, ctypes.c_size_t, u64t, ctypes.POINTER(u64t)]
    lib.bbe32_run_until.restype  = ctypes.c_int
    lib.bbe32_call.argtypes = [
        vp, u32t, u32p, ctypes.c_size_t, ctypes.c_int, u32t, u32t,
        u64t, ctypes.POINTER(u64t), u32p,
    ]
    lib.bbe32_call.restype = ctypes.c_int

    lib.bbe32_hook_pc.argtypes = [vp, u32t, _HOOK_CB, vp]
    lib.bbe32_hook_pc.restype  = ctypes.c_int
    lib.bbe32_unhook_pc.argtypes = [vp, u32t]
    lib.bbe32_watch_writes.argtypes = [vp, u32t, u32t, _WATCH_CB, vp]
    lib.bbe32_watch_writes.restype  = ctypes.c_int
    lib.bbe32_clear_watches.argtypes = [vp]
    lib.bbe32_set_trace.argtypes = [vp, _TRACE_CB, vp]
    lib.bbe32_set_crlu_cb.argtypes = [vp, _CRLU_CB, vp]

    for fn in (
        "bbe32_get_pc", "bbe32_trap_pc", "bbe32_get_ccount",
        "bbe32_get_windowbase", "bbe32_get_windowstart", "bbe32_get_ps",
        "bbe32_get_lbeg", "bbe32_get_lend", "bbe32_get_lcount",
        "bbe32_get_sar", "bbe32_get_fcr", "bbe32_get_fsr", "bbe32_get_scf",
    ):
        getattr(lib, fn).argtypes = [vp]
        getattr(lib, fn).restype  = u32t

    for fn in (
        "bbe32_set_pc", "bbe32_set_ccount", "bbe32_set_windowbase", "bbe32_set_windowstart",
        "bbe32_set_ps", "bbe32_set_lbeg", "bbe32_set_lend", "bbe32_set_lcount",
        "bbe32_set_sar", "bbe32_set_fcr", "bbe32_set_fsr", "bbe32_set_scf",
    ):
        getattr(lib, fn).argtypes = [vp, u32t]

    lib.bbe32_get_trap_kind.argtypes = [vp]
    lib.bbe32_get_trap_kind.restype  = ctypes.c_int
    lib.bbe32_get_trap_info.argtypes = [vp]
    lib.bbe32_get_trap_info.restype  = ctypes.c_char_p
    lib.bbe32_get_steps.argtypes = [vp]
    lib.bbe32_get_steps.restype  = u64t
    lib.bbe32_get_br.argtypes = [vp]
    lib.bbe32_get_br.restype  = ctypes.c_uint16
    lib.bbe32_set_br.argtypes = [vp, ctypes.c_uint16]

    lib.bbe32_get_a.argtypes = [vp, ctypes.c_uint]
    lib.bbe32_get_a.restype  = u32t
    lib.bbe32_set_a.argtypes = [vp, ctypes.c_uint, u32t]
    lib.bbe32_get_ar_phys.argtypes = [vp, ctypes.c_uint]
    lib.bbe32_get_ar_phys.restype  = u32t
    lib.bbe32_set_ar_phys.argtypes = [vp, ctypes.c_uint, u32t]

    lib.bbe32_get_v.argtypes = [vp, ctypes.c_uint, u8p]
    lib.bbe32_set_v.argtypes = [vp, ctypes.c_uint, u8p]
    lib.bbe32_get_f32_bits.argtypes = [vp, ctypes.c_uint]
    lib.bbe32_get_f32_bits.restype  = u32t
    lib.bbe32_set_f32_bits.argtypes = [vp, ctypes.c_uint, u32t]
    lib.bbe32_get_vb.argtypes = [vp, ctypes.c_uint]
    lib.bbe32_get_vb.restype  = ctypes.c_uint16
    lib.bbe32_set_vb.argtypes = [vp, ctypes.c_uint, ctypes.c_uint16]
    lib.bbe32_get_wv.argtypes = [vp, ctypes.c_uint, i64p]
    lib.bbe32_set_wv.argtypes = [vp, ctypes.c_uint, i64p]
    lib.bbe32_get_lvec.argtypes = [vp, ctypes.c_uint, i32p]
    lib.bbe32_set_lvec.argtypes = [vp, ctypes.c_uint, i32p]
    lib.bbe32_get_wwv.argtypes = [vp, ctypes.c_uint, i64p]
    lib.bbe32_set_wwv.argtypes = [vp, ctypes.c_uint, i64p]

    lib.bbe32_oram_read.argtypes  = [vp, i32t, i32t, u8p, ctypes.c_size_t]
    lib.bbe32_oram_write.argtypes = [vp, i32t, i32t, u8p, ctypes.c_size_t]
    lib.bbe32_wreg_read.argtypes  = [vp, i32t, i32p]
    lib.bbe32_wreg_write.argtypes = [vp, i32t, i32p]
    lib.bbe32_wreg_has.argtypes   = [vp, i32t]
    lib.bbe32_wreg_has.restype    = ctypes.c_int
    lib.bbe32_wreg_count.argtypes = [vp]
    lib.bbe32_wreg_count.restype  = ctypes.c_size_t
    lib.bbe32_wreg_entry_at.argtypes = [vp, ctypes.c_size_t, i32p, i32p]
    lib.bbe32_wreg_entry_at.restype  = ctypes.c_int
    lib.bbe32_wreg_del.argtypes   = [vp, i32t]
    lib.bbe32_wreg_del.restype    = ctypes.c_int
    lib.bbe32_wreg_clear.argtypes = [vp]
    lib.bbe32_crlu_read.argtypes  = [vp, u32t]
    lib.bbe32_crlu_read.restype   = u32t
    lib.bbe32_crlu_write.argtypes = [vp, u32t, u32t]
    lib.bbe32_crlu_has.argtypes   = [vp, u32t]
    lib.bbe32_crlu_has.restype    = ctypes.c_int
    lib.bbe32_crlu_count.argtypes = [vp]
    lib.bbe32_crlu_count.restype  = ctypes.c_size_t
    lib.bbe32_crlu_entry_at.argtypes = [vp, ctypes.c_size_t, u32p, u32p]
    lib.bbe32_crlu_entry_at.restype  = ctypes.c_int
    lib.bbe32_crlu_del.argtypes   = [vp, u32t]
    lib.bbe32_crlu_del.restype    = ctypes.c_int
    lib.bbe32_crlu_clear.argtypes = [vp]
    lib.bbe32_spt_cmd_push.argtypes = [vp, u8p]
    lib.bbe32_spt_cmd_push.restype  = ctypes.c_int
    lib.bbe32_spt_resp_pop.argtypes = [vp, u32p]
    lib.bbe32_spt_resp_pop.restype  = ctypes.c_int

    lib.bbe32_disasm_at.argtypes = [vp, u32t, ctypes.c_char_p, ctypes.c_size_t]
    lib.bbe32_disasm_at.restype  = ctypes.c_int
    lib.bbe32_apply_slot_reloc.argtypes = [u8p, ctypes.c_size_t, u32t, ctypes.c_int, ctypes.c_int, u32t]
    lib.bbe32_apply_slot_reloc.restype  = ctypes.c_int
    lib.bbe32_get_stats.argtypes = [vp, ctypes.POINTER(Bbe32StatsC)]
    lib.bbe32_save.argtypes = [vp, u8p]
    lib.bbe32_save.restype  = ctypes.c_size_t
    lib.bbe32_load.argtypes = [vp, u8p, ctypes.c_size_t]
    lib.bbe32_load.restype  = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def apply_slot_reloc(buf: bytearray, offset: int, pc: int, slot_num: int, is_alt: bool, target: int) -> None:
    """Patch one `R_XTENSA_SLOT*` relocation directly into `buf[offset:]` via C11 `libbbe32`."""
    lib = _load_libbbe32()
    avail = min(16, len(buf) - offset)
    if avail <= 0:
        raise ValueError(f"Relocation offset {offset} out of bounds (len={len(buf)})")
    tmp = (ctypes.c_uint8 * avail).from_buffer_copy(buf[offset : offset + avail])
    rc = int(lib.bbe32_apply_slot_reloc(tmp, avail, pc & 0xFFFFFFFF, slot_num, 1 if is_alt else 0, target & 0xFFFFFFFF))
    if rc != 0:
        raise ValueError(
            f"bbe32_apply_slot_reloc failed at pc=0x{pc:08X} slot={slot_num} alt={is_alt} target=0x{target:08X}"
        )
    buf[offset : offset + avail] = bytes(tmp)


# ---------------------------------------------------------------------------
# Proxy views exposing live C11 bbe32_core state with exact Bbe32State / Memory API
# ---------------------------------------------------------------------------

class _NativeOramProxy:
    """Dict-like view of C11 BBX ORAM `(bank, col) -> bytearray`."""

    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native
        self._lens: dict[tuple[int, int], int] = {}

    def __getitem__(self, key: tuple[int, int]) -> bytearray:
        bank, col = int(key[0]), int(key[1])
        length = self._lens.get((bank, col), 32)
        return bytearray(self._native.oram_read(bank, col, length))

    def __setitem__(self, key: tuple[int, int], value: bytes | bytearray) -> None:
        bank, col = int(key[0]), int(key[1])
        raw = bytes(value)
        self._lens[(bank, col)] = len(raw)
        self._native.oram_write(bank, col, raw)

    def get(self, key: tuple[int, int], default=None):
        bank, col = int(key[0]), int(key[1])
        if (bank, col) in self._lens:
            return self[key]
        raw = self._native.oram_read(bank, col, 32)
        if any(raw):
            return bytearray(raw)
        return default

    def keys(self):
        return self._lens.keys()


class _NativeVSlotView:
    """Mutable 32-byte slice proxy so `vm.state.v[idx][:] = data` writes through to C11."""

    def __init__(self, native: "Bbe32NativeCore", idx: int) -> None:
        self._native = native
        self._idx = idx

    def __getitem__(self, item):
        return bytearray(self._native.get_v(self._idx))[item]

    def __setitem__(self, item, value) -> None:
        buf = bytearray(self._native.get_v(self._idx))
        buf[item] = value
        self._native.set_v(self._idx, bytes(buf))

    def __bytes__(self) -> bytes:
        return self._native.get_v(self._idx)

    def __len__(self) -> int:
        return 32


class _NativeVListProxy:
    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native

    def __getitem__(self, idx: int) -> _NativeVSlotView:
        return _NativeVSlotView(self._native, idx)

    def __setitem__(self, idx: int, data: bytes | bytearray) -> None:
        self._native.set_v(idx, bytes(data))


class _NativeVbListProxy:
    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native

    def __getitem__(self, idx: int) -> int:
        return self._native.get_vb(idx)

    def __setitem__(self, idx: int, val: int) -> None:
        self._native.set_vb(idx, val)


class _NativeLvecListProxy:
    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native

    def __getitem__(self, idx: int) -> list[int]:
        return self._native.get_lvec(idx)

    def __setitem__(self, idx: int, lanes: list[int]) -> None:
        self._native.set_lvec(idx, lanes)


class _NativeCrluProxy(MutableMapping[int, int]):
    """Live dict-like view of C11 CRLU mailbox `reg_id -> u32` matching `Bbe32State.crlu`."""

    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native

    def __getitem__(self, reg_id: int) -> int:
        if not isinstance(reg_id, int):
            raise KeyError(reg_id)
        rid = reg_id & 0xFFFFFFFF
        if not self._native.crlu_has(rid):
            raise KeyError(reg_id)
        return self._native.crlu_read(rid)

    def __setitem__(self, reg_id: int, val: int) -> None:
        self._native.crlu_write(int(reg_id) & 0xFFFFFFFF, int(val) & 0xFFFFFFFF)

    def __delitem__(self, reg_id: int) -> None:
        if not isinstance(reg_id, int) or not self._native.crlu_del(reg_id & 0xFFFFFFFF):
            raise KeyError(reg_id)

    def __contains__(self, reg_id: object) -> bool:
        return isinstance(reg_id, int) and self._native.crlu_has(reg_id & 0xFFFFFFFF)

    def __len__(self) -> int:
        return self._native.crlu_count()

    def __iter__(self) -> Iterator[int]:
        return iter([reg_id for reg_id, _ in self._native.crlu_entries()])

    def clear(self) -> None:
        self._native.crlu_clear()

    def __repr__(self) -> str:
        return repr(dict(self._native.crlu_entries()))


class _NativeWregProxy(MutableMapping[int, list[int]]):
    """Live dict-like view of C11 SPT W-registers `idx -> list[int]` (16 int32 lanes)."""

    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native

    def __getitem__(self, idx: int) -> list[int]:
        if not isinstance(idx, int):
            raise KeyError(idx)
        key = s32(idx)
        if not self._native.wreg_has(key):
            raise KeyError(idx)
        return self._native.wreg_read(key)

    def __setitem__(self, idx: int, lanes: Sequence[int]) -> None:
        self._native.wreg_write(s32(int(idx)), lanes)

    def __delitem__(self, idx: int) -> None:
        if not isinstance(idx, int) or not self._native.wreg_del(s32(idx)):
            raise KeyError(idx)

    def __contains__(self, idx: object) -> bool:
        return isinstance(idx, int) and self._native.wreg_has(s32(idx))

    def __len__(self) -> int:
        return self._native.wreg_count()

    def __iter__(self) -> Iterator[int]:
        return iter([idx for idx, _ in self._native.wreg_entries()])

    def clear(self) -> None:
        self._native.wreg_clear()

    def __repr__(self) -> str:
        return repr(dict(self._native.wreg_entries()))


class NativeStateProxy:
    """Live view over a C11 `bbe32_core` matching the `Bbe32State` interface."""

    def __init__(self, native: "Bbe32NativeCore") -> None:
        self._native = native
        self.v = _NativeVListProxy(native)
        self.vb = _NativeVbListProxy(native)
        self.lvec = _NativeLvecListProxy(native)
        self.oram = _NativeOramProxy(native)
        self.crlu = _NativeCrluProxy(native)
        self.spt_wregs = _NativeWregProxy(native)

    @property
    def pc(self) -> int:
        return self._native.pc

    @pc.setter
    def pc(self, val: int) -> None:
        self._native.pc = val

    @property
    def steps(self) -> int:
        return self._native.steps

    @property
    def ccount(self) -> int:
        return self._native.ccount

    @ccount.setter
    def ccount(self, val: int) -> None:
        self._native.ccount = val

    @property
    def windowbase(self) -> int:
        return self._native.windowbase

    @windowbase.setter
    def windowbase(self, val: int) -> None:
        self._native.windowbase = val

    @property
    def ps(self) -> int:
        return self._native.ps

    @ps.setter
    def ps(self, val: int) -> None:
        self._native.ps = val

    @property
    def ps_callinc(self) -> int:
        return (self._native.ps >> 16) & 0x3

    @ps_callinc.setter
    def ps_callinc(self, inc: int) -> None:
        self._native.ps = (self._native.ps & ~(0x3 << 16)) | ((inc & 0x3) << 16)

    @property
    def lbeg(self) -> int:
        return int(self._native._lib.bbe32_get_lbeg(self._native._core))

    @lbeg.setter
    def lbeg(self, v: int) -> None:
        self._native._lib.bbe32_set_lbeg(self._native._core, v & 0xFFFFFFFF)

    @property
    def lend(self) -> int:
        return int(self._native._lib.bbe32_get_lend(self._native._core))

    @lend.setter
    def lend(self, v: int) -> None:
        self._native._lib.bbe32_set_lend(self._native._core, v & 0xFFFFFFFF)

    @property
    def lcount(self) -> int:
        return int(self._native._lib.bbe32_get_lcount(self._native._core))

    @lcount.setter
    def lcount(self, v: int) -> None:
        self._native._lib.bbe32_set_lcount(self._native._core, v & 0xFFFFFFFF)

    @property
    def sar(self) -> int:
        return int(self._native._lib.bbe32_get_sar(self._native._core))

    @sar.setter
    def sar(self, v: int) -> None:
        self._native._lib.bbe32_set_sar(self._native._core, v & 0x3F)

    @property
    def br(self) -> int:
        return int(self._native._lib.bbe32_get_br(self._native._core))

    @br.setter
    def br(self, v: int) -> None:
        self._native._lib.bbe32_set_br(self._native._core, v & 0xFFFF)

    def get_a(self, idx: int) -> int:
        return self._native.get_a(idx)

    def set_a(self, idx: int, val: int) -> None:
        self._native.set_a(idx, val)

    def get_f32_bits(self, idx: int) -> int:
        return self._native.get_f32_bits(idx)

    def set_f32_bits(self, idx: int, bits: int) -> None:
        self._native.set_f32_bits(idx, bits)

    def get_f32(self, idx: int) -> float:
        return u32_to_f32(self._native.get_f32_bits(idx))

    def set_f32(self, idx: int, val: float) -> None:
        self._native.set_f32_bits(idx, f32_to_u32(val))

    def get_v_i16(self, idx: int) -> list[int]:
        return list(struct.unpack("<16h", self._native.get_v(idx)))

    def get_v_u16(self, idx: int) -> list[int]:
        return list(struct.unpack("<16H", self._native.get_v(idx)))

    def get_v_f32(self, idx: int) -> list[float]:
        return list(struct.unpack("<8f", self._native.get_v(idx)))

    def get_v_u32(self, idx: int) -> list[int]:
        return list(struct.unpack("<8I", self._native.get_v(idx)))

    def get_v_i32(self, idx: int) -> list[int]:
        return list(struct.unpack("<8i", self._native.get_v(idx)))

    def set_v_i16(self, idx: int, lanes: list[int]) -> None:
        self._native.set_v(idx, struct.pack("<16h", *(s16(x) for x in lanes)))

    def set_v_u16(self, idx: int, lanes: list[int]) -> None:
        self._native.set_v(idx, struct.pack("<16H", *(x & 0xFFFF for x in lanes)))

    def set_v_f32(self, idx: int, lanes: list[float]) -> None:
        self._native.set_v(idx, struct.pack("<8I", *(f32_to_u32(x) for x in lanes)))

    def set_v_u32(self, idx: int, lanes: list[int]) -> None:
        self._native.set_v(idx, struct.pack("<8I", *(x & 0xFFFFFFFF for x in lanes)))

    def set_v_i32(self, idx: int, lanes: list[int]) -> None:
        self._native.set_v(idx, struct.pack("<8i", *(s32(x) for x in lanes)))


class NativeMemoryProxy:
    """Memory proxy matching `s32r.bbe32.Memory` backed directly by C11 `bbe32_core`."""

    def __init__(self, native: "Bbe32NativeCore", bus: S32rBus | None = None) -> None:
        self._native = native
        self._bus = bus
        self._regions: list[tuple[int, int, str]] = []

    def map_ram(self, base: int, size: int, name: str = "ram", fill: int = 0) -> None:
        base &= 0xFFFFFFFF
        self._regions.append((base, base + size, name))
        self._native.map_ram(base, size)
        if fill != 0 and size > 0:
            self.write_bytes(base, bytes([fill & 0xFF]) * size)

    def add_write_watchpoint(
        self, start: int, end_excl: int, cb: Callable[[int, bytes], None]
    ) -> None:
        hi = max(start & 0xFFFFFFFF, ((end_excl & 0xFFFFFFFF) - 1) & 0xFFFFFFFF)
        self._native.watch_writes(
            start & 0xFFFFFFFF,
            hi,
            lambda addr, sz: cb(addr, self.read_bytes(addr, sz)),
        )

    def read_bytes(self, addr: int, size: int) -> bytes:
        return self._native.mem_read(addr, size)

    def write_bytes(self, addr: int, data: bytes | bytearray | memoryview) -> None:
        self._native.mem_write(addr, bytes(data))

    def read_u8(self, addr: int) -> int:
        return self.read_bytes(addr, 1)[0]

    def read_s8(self, addr: int) -> int:
        v = self.read_u8(addr)
        return v - 256 if v & 0x80 else v

    def read_u16(self, addr: int) -> int:
        return struct.unpack("<H", self.read_bytes(addr, 2))[0]

    def read_s16(self, addr: int) -> int:
        return struct.unpack("<h", self.read_bytes(addr, 2))[0]

    def read_u32(self, addr: int) -> int:
        return struct.unpack("<I", self.read_bytes(addr, 4))[0]

    def read_s32(self, addr: int) -> int:
        return struct.unpack("<i", self.read_bytes(addr, 4))[0]

    def read_f32(self, addr: int) -> float:
        return struct.unpack("<f", self.read_bytes(addr, 4))[0]

    def write_u8(self, addr: int, val: int) -> None:
        self.write_bytes(addr, bytes([val & 0xFF]))

    def write_u16(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<H", val & 0xFFFF))

    def write_u32(self, addr: int, val: int) -> None:
        self.write_bytes(addr, struct.pack("<I", val & 0xFFFFFFFF))

    def write_f32(self, addr: int, val: float) -> None:
        self.write_bytes(addr, struct.pack("<f", val))


class Bbe32NativeCore:
    """Thin owner of a C11 `bbe32_core *` instance."""

    def __init__(self, *, bus: S32rBus | None = None, strict_mem: bool = False) -> None:
        self._lib = _load_libbbe32()
        self.bus = bus
        bus_ptr = ctypes.byref(bus.c_bus) if bus is not None else None
        self._core = self._lib.bbe32_new(bus_ptr)
        if not self._core:
            raise MemoryError("bbe32_new failed")
        if strict_mem:
            self._lib.bbe32_set_strict_mem(self._core, 1)
        self._hooks_keep: dict[int, _HOOK_CB] = {}
        self._watches_keep: list[_WATCH_CB] = []
        self._trace_keep: _TRACE_CB | None = None
        self._crlu_cb_keep: _CRLU_CB | None = None

    def close(self) -> None:
        if getattr(self, "_core", None):
            self._lib.bbe32_free(self._core)
            self._core = None

    def __del__(self) -> None:
        self.close()

    def map_ram(self, base: int, size: int) -> None:
        rc = self._lib.bbe32_map_ram(self._core, base & 0xFFFFFFFF, size & 0xFFFFFFFF, None)
        if rc != 0:
            raise MemoryError(f"bbe32_map_ram(0x{base:08X}, {size}) failed")

    def mem_read(self, addr: int, size: int) -> bytes:
        if size <= 0:
            return b""
        buf = (ctypes.c_uint8 * size)()
        rc = self._lib.bbe32_mem_read(self._core, addr & 0xFFFFFFFF, buf, size)
        if rc != 0:
            raise RuntimeError(f"Unmapped BBE32 read @ 0x{addr:08X} ({size} B)")
        return bytes(buf)

    def mem_write(self, addr: int, data: bytes) -> None:
        if not data:
            return
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        rc = self._lib.bbe32_mem_write(self._core, addr & 0xFFFFFFFF, buf, len(data))
        if rc != 0:
            raise RuntimeError(f"Unmapped BBE32 write @ 0x{addr:08X} ({len(data)} B)")

    @property
    def pc(self) -> int:
        return int(self._lib.bbe32_get_pc(self._core))

    @pc.setter
    def pc(self, val: int) -> None:
        self._lib.bbe32_set_pc(self._core, val & 0xFFFFFFFF)

    @property
    def steps(self) -> int:
        return int(self._lib.bbe32_get_steps(self._core))

    @property
    def ccount(self) -> int:
        return int(self._lib.bbe32_get_ccount(self._core))

    @ccount.setter
    def ccount(self, val: int) -> None:
        self._lib.bbe32_set_ccount(self._core, val & 0xFFFFFFFF)

    @property
    def windowbase(self) -> int:
        return int(self._lib.bbe32_get_windowbase(self._core))

    @windowbase.setter
    def windowbase(self, val: int) -> None:
        self._lib.bbe32_set_windowbase(self._core, val & 0xFFFFFFFF)

    @property
    def ps(self) -> int:
        return int(self._lib.bbe32_get_ps(self._core))

    @ps.setter
    def ps(self, val: int) -> None:
        self._lib.bbe32_set_ps(self._core, val & 0xFFFFFFFF)

    @property
    def trap_pc(self) -> int:
        return int(self._lib.bbe32_trap_pc(self._core))

    @property
    def trap_kind(self) -> Bbe32TrapKind:
        return Bbe32TrapKind(int(self._lib.bbe32_get_trap_kind(self._core)))

    @property
    def trap_info(self) -> str:
        raw = self._lib.bbe32_get_trap_info(self._core)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def get_a(self, idx: int) -> int:
        return int(self._lib.bbe32_get_a(self._core, idx & 15))

    def set_a(self, idx: int, val: int) -> None:
        self._lib.bbe32_set_a(self._core, idx & 15, val & 0xFFFFFFFF)

    def get_v(self, idx: int) -> bytes:
        buf = (ctypes.c_uint8 * 32)()
        self._lib.bbe32_get_v(self._core, idx & 15, buf)
        return bytes(buf)

    def set_v(self, idx: int, data: bytes) -> None:
        assert len(data) == 32
        buf = (ctypes.c_uint8 * 32).from_buffer_copy(data)
        self._lib.bbe32_set_v(self._core, idx & 15, buf)

    def get_f32_bits(self, idx: int) -> int:
        return int(self._lib.bbe32_get_f32_bits(self._core, idx & 15))

    def set_f32_bits(self, idx: int, bits: int) -> None:
        self._lib.bbe32_set_f32_bits(self._core, idx & 15, bits & 0xFFFFFFFF)

    def get_vb(self, idx: int) -> int:
        return int(self._lib.bbe32_get_vb(self._core, idx & 7))

    def set_vb(self, idx: int, val: int) -> None:
        self._lib.bbe32_set_vb(self._core, idx & 7, val & 0xFFFF)

    def get_lvec(self, idx: int) -> list[int]:
        buf = (ctypes.c_int32 * 16)()
        self._lib.bbe32_get_lvec(self._core, idx & 15, buf)
        return [int(x) for x in buf]

    def set_lvec(self, idx: int, lanes: list[int]) -> None:
        buf = (ctypes.c_int32 * 16)(*(int(x) for x in lanes[:16]))
        self._lib.bbe32_set_lvec(self._core, idx & 15, buf)

    def oram_read(self, bank: int, col: int, length: int = 32) -> bytes:
        buf = (ctypes.c_uint8 * length)()
        self._lib.bbe32_oram_read(self._core, bank, col, buf, length)
        return bytes(buf)

    def oram_write(self, bank: int, col: int, data: bytes) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        self._lib.bbe32_oram_write(self._core, bank, col, buf, len(data))

    def wreg_read(self, idx: int) -> list[int]:
        buf = (ctypes.c_int32 * 16)()
        self._lib.bbe32_wreg_read(self._core, s32(idx), buf)
        return [int(x) for x in buf]

    def wreg_write(self, idx: int, lanes: Sequence[int]) -> None:
        vals = [s32(int(x)) for x in lanes[:16]]
        if len(vals) < 16:
            vals.extend([0] * (16 - len(vals)))
        buf = (ctypes.c_int32 * 16)(*vals)
        self._lib.bbe32_wreg_write(self._core, s32(idx), buf)

    def wreg_has(self, idx: int) -> bool:
        return bool(self._lib.bbe32_wreg_has(self._core, s32(idx)))

    def wreg_count(self) -> int:
        return int(self._lib.bbe32_wreg_count(self._core))

    def wreg_entries(self) -> list[tuple[int, list[int]]]:
        n = self.wreg_count()
        out: list[tuple[int, list[int]]] = []
        idx_c = ctypes.c_int32(0)
        buf = (ctypes.c_int32 * 16)()
        for pos in range(n):
            if self._lib.bbe32_wreg_entry_at(self._core, pos, ctypes.byref(idx_c), buf) == 0:
                out.append((int(idx_c.value), [int(x) for x in buf]))
        return out

    def wreg_del(self, idx: int) -> bool:
        return self._lib.bbe32_wreg_del(self._core, s32(idx)) == 0

    def wreg_clear(self) -> None:
        self._lib.bbe32_wreg_clear(self._core)

    def crlu_read(self, reg_id: int) -> int:
        return int(self._lib.bbe32_crlu_read(self._core, reg_id & 0xFFFFFFFF))

    def crlu_write(self, reg_id: int, val: int) -> None:
        self._lib.bbe32_crlu_write(self._core, reg_id & 0xFFFFFFFF, val & 0xFFFFFFFF)

    def crlu_has(self, reg_id: int) -> bool:
        return bool(self._lib.bbe32_crlu_has(self._core, reg_id & 0xFFFFFFFF))

    def crlu_count(self) -> int:
        return int(self._lib.bbe32_crlu_count(self._core))

    def crlu_entries(self) -> list[tuple[int, int]]:
        n = self.crlu_count()
        out: list[tuple[int, int]] = []
        rid_c = ctypes.c_uint32(0)
        val_c = ctypes.c_uint32(0)
        for pos in range(n):
            if self._lib.bbe32_crlu_entry_at(self._core, pos, ctypes.byref(rid_c), ctypes.byref(val_c)) == 0:
                out.append((int(rid_c.value), int(val_c.value)))
        return out

    def crlu_del(self, reg_id: int) -> bool:
        return self._lib.bbe32_crlu_del(self._core, reg_id & 0xFFFFFFFF) == 0

    def crlu_clear(self) -> None:
        self._lib.bbe32_crlu_clear(self._core)

    def set_crlu_cb(self, fn: Callable[[int, int], None] | None) -> None:
        if fn is None:
            self._crlu_cb_keep = None
            self._lib.bbe32_set_crlu_cb(self._core, _CRLU_CB(), None)
        else:
            cb = _CRLU_CB(lambda _c, _op, reg_id, val: fn(int(reg_id), int(val)))
            self._crlu_cb_keep = cb
            self._lib.bbe32_set_crlu_cb(self._core, cb, None)

    def hook_pc(self, pc: int, fn: Callable[[], int]) -> None:
        cb = _HOOK_CB(lambda _c, _op: int(fn()))
        self._hooks_keep[pc & 0xFFFFFFFF] = cb
        if self._lib.bbe32_hook_pc(self._core, pc & 0xFFFFFFFF, cb, None) != 0:
            raise RuntimeError(f"bbe32_hook_pc failed @ 0x{pc:08X}")

    def unhook_pc(self, pc: int) -> None:
        self._lib.bbe32_unhook_pc(self._core, pc & 0xFFFFFFFF)
        self._hooks_keep.pop(pc & 0xFFFFFFFF, None)

    def watch_writes(self, lo: int, hi: int, fn: Callable[[int, int], None]) -> None:
        cb = _WATCH_CB(lambda _c, _op, addr, sz: fn(int(addr), int(sz)))
        self._watches_keep.append(cb)
        if self._lib.bbe32_watch_writes(self._core, lo & 0xFFFFFFFF, hi & 0xFFFFFFFF, cb, None) != 0:
            raise RuntimeError("bbe32_watch_writes failed")

    def set_trace(self, fn: Callable[[int], None] | None) -> None:
        if fn is None:
            self._trace_keep = None
            self._lib.bbe32_set_trace(self._core, _TRACE_CB(), None)
        else:
            cb = _TRACE_CB(lambda _c, _op, pc: fn(int(pc)))
            self._trace_keep = cb
            self._lib.bbe32_set_trace(self._core, cb, None)

    def disasm_at(self, addr: int) -> str:
        buf = ctypes.create_string_buffer(512)
        rc = self._lib.bbe32_disasm_at(self._core, addr & 0xFFFFFFFF, buf, len(buf))
        if rc <= 0:
            return f".byte 0x{self.mem_read(addr, 1)[0]:02x}"
        return buf.value.decode("utf-8", errors="replace")

    def step(self, budget: int = 1) -> tuple[Bbe32Stop, int]:
        ran = ctypes.c_uint64(0)
        rc = self._lib.bbe32_step(self._core, budget, ctypes.byref(ran))
        return Bbe32Stop(rc), int(ran.value)

    def run_until(self, stops: list[int], budget: int) -> tuple[Bbe32Stop, int]:
        arr = (ctypes.c_uint32 * len(stops))(*(p & 0xFFFFFFFF for p in stops)) if stops else None
        ran = ctypes.c_uint64(0)
        rc = self._lib.bbe32_run_until(self._core, arr, len(stops), budget, ctypes.byref(ran))
        return Bbe32Stop(rc), int(ran.value)

    def call(
        self,
        entry_pc: int,
        args: list[int] | tuple[int, ...],
        *,
        call_inc: int,
        stack_top: int,
        ret_sentinel: int,
        budget: int,
    ) -> tuple[Bbe32Stop, int, int]:
        c_args = (ctypes.c_uint32 * len(args))(*(u32(a) for a in args)) if args else None
        ran = ctypes.c_uint64(0)
        ret = ctypes.c_uint32(0)
        rc = self._lib.bbe32_call(
            self._core,
            entry_pc & 0xFFFFFFFF,
            c_args,
            len(args),
            call_inc,
            stack_top & 0xFFFFFFFF,
            ret_sentinel & 0xFFFFFFFF,
            budget,
            ctypes.byref(ran),
            ctypes.byref(ret),
        )
        return Bbe32Stop(rc), int(ran.value), int(ret.value)

    def stats(self) -> dict[str, int]:
        st = Bbe32StatsC()
        self._lib.bbe32_get_stats(self._core, ctypes.byref(st))
        return {
            "steps": int(st.steps),
            "bundles": int(st.bundles),
            "slots": int(st.slots),
            "cache_hits": int(st.cache_hits),
            "cache_misses": int(st.cache_misses),
        }

    def save(self) -> bytes:
        sz = int(self._lib.bbe32_save(self._core, None))
        buf = (ctypes.c_uint8 * sz)()
        self._lib.bbe32_save(self._core, buf)
        return bytes(buf)

    def load(self, data: bytes) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        if self._lib.bbe32_load(self._core, buf, len(data)) != 0:
            raise ValueError("Invalid BBE32 snapshot")
