# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""Python ctypes wrapper (`Spt35Vm`) around the native C11 `libspt35` core."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from .bus import S32rBus, S32rBusC, find_native_lib
from .spt35_asm import assemble_pspt, assemble_pspt_file
from .spt35_disasm import disasm_pspt, disasm_pspt_file, disasm_pspt_insn, format_spt_addr


class Spt35Stop(IntEnum):
    OK     = 0
    BUDGET = 1
    UNDEF  = 2
    HOOK   = 3
    FAULT  = 4
    WAIT   = 5


class Spt35StatsC(ctypes.Structure):
    _fields_ = [
        ("steps", ctypes.c_uint64),
        ("pdma_transfers", ctypes.c_uint64),
        ("pdma_bytes", ctypes.c_uint64),
        ("events", ctypes.c_uint64),
        ("waits", ctypes.c_uint64),
        ("dsp_calls", ctypes.c_uint64),
    ]


_EVT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint32)
_WAIT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32)
_DSP_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64)
_HOOK_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
_WATCH_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t)
_TRACE_CB = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)


class Spt35CallbacksC(ctypes.Structure):
    _fields_ = [
        ("opaque", ctypes.c_void_p),
        ("on_evt", _EVT_CB),
        ("on_wait", _WAIT_CB),
        ("on_dsp", _DSP_CB),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _load_libspt35() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = ctypes.CDLL(str(find_native_lib("libspt35")))
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    i32p = ctypes.POINTER(ctypes.c_int32)
    u8p = ctypes.POINTER(ctypes.c_uint8)

    lib.spt35_new.argtypes = [ctypes.POINTER(S32rBusC)]
    lib.spt35_new.restype = vp
    lib.spt35_free.argtypes = [vp]
    lib.spt35_load_code.argtypes = [vp, u32, ctypes.c_char_p, ctypes.c_size_t]
    lib.spt35_load_code.restype = ctypes.c_int
    lib.spt35_set_sysram_be.argtypes = [vp, ctypes.c_int]
    lib.spt35_set_callbacks.argtypes = [vp, ctypes.POINTER(Spt35CallbacksC)]
    lib.spt35_reset.argtypes = [vp, u32]
    lib.spt35_step.argtypes = [vp, u64, ctypes.POINTER(u64)]
    lib.spt35_step.restype = ctypes.c_int
    lib.spt35_hook_pc.argtypes = [vp, u32, _HOOK_CB, vp]
    lib.spt35_hook_pc.restype = ctypes.c_int
    lib.spt35_unhook_pc.argtypes = [vp, u32]
    lib.spt35_watch_writes.argtypes = [vp, u32, u32, _WATCH_CB, vp]
    lib.spt35_watch_writes.restype = ctypes.c_int
    lib.spt35_set_trace.argtypes = [vp, _TRACE_CB, vp]
    lib.spt35_get_pc.argtypes = [vp]
    lib.spt35_get_pc.restype = u32
    lib.spt35_set_pc.argtypes = [vp, u32]
    lib.spt35_trap_pc.argtypes = [vp]
    lib.spt35_trap_pc.restype = u32
    lib.spt35_get_wr.argtypes = [vp, ctypes.c_uint]
    lib.spt35_get_wr.restype = u64
    lib.spt35_set_wr.argtypes = [vp, ctypes.c_uint, u64]
    lib.spt35_get_spr_rej.argtypes = [vp]
    lib.spt35_get_spr_rej.restype = u32
    lib.spt35_set_spr_rej.argtypes = [vp, u32]
    lib.spt35_get_spr_maxs_cnt.argtypes = [vp]
    lib.spt35_get_spr_maxs_cnt.restype = u32
    lib.spt35_set_spr_maxs_cnt.argtypes = [vp, u32]
    lib.spt35_oram_re_ptr.argtypes = [vp]
    lib.spt35_oram_re_ptr.restype = i32p
    lib.spt35_oram_im_ptr.argtypes = [vp]
    lib.spt35_oram_im_ptr.restype = i32p
    lib.spt35_tram_re_ptr.argtypes = [vp]
    lib.spt35_tram_re_ptr.restype = i32p
    lib.spt35_tram_im_ptr.argtypes = [vp]
    lib.spt35_tram_im_ptr.restype = i32p
    lib.spt35_disasm_at.argtypes = [vp, u32, ctypes.c_char_p, ctypes.c_size_t]
    lib.spt35_disasm_at.restype = ctypes.c_int
    lib.spt35_disasm_pspt_at.argtypes = [vp, u32, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.spt35_disasm_pspt_at.restype = ctypes.c_int
    lib.spt35_get_fmtb_exp.argtypes = [vp, u32]
    lib.spt35_get_fmtb_exp.restype = ctypes.c_uint8
    lib.spt35_get_fmtb_exps.argtypes = [vp, u32, ctypes.c_size_t, u32, u8p]
    lib.spt35_set_fmtb_exp.argtypes = [vp, u32, ctypes.c_uint8]
    lib.spt35_set_fmtb_exps.argtypes = [vp, u32, ctypes.c_size_t, u32, u8p]
    lib.spt35_clear_fmtb_exp.argtypes = [vp]
    lib.spt35_get_stats.argtypes = [vp, ctypes.POINTER(Spt35StatsC)]
    lib.spt35_save.argtypes = [vp, u8p]
    lib.spt35_save.restype = ctypes.c_size_t
    lib.spt35_load.argtypes = [vp, u8p, ctypes.c_size_t]
    lib.spt35_load.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


class Spt35Vm:
    """High-level Python VM wrapping C11 `libspt35` (mirrors `tic6x.C6xVm`)."""

    ORAM_CELLS = 32768
    TRAM_CELLS = 8192

    def __init__(self, *, bus: S32rBus | None = None, sysram_be: bool = False) -> None:
        self._lib = _load_libspt35()
        self.bus = bus if bus is not None else S32rBus()
        self._core = self._lib.spt35_new(ctypes.byref(self.bus.c_bus))
        if not self._core:
            raise MemoryError("spt35_new failed")
        if sysram_be:
            self._lib.spt35_set_sysram_be(self._core, 1)

        # Zero-copy NumPy views into C11 ORAM / TRAM arrays
        self.oram_re = np.ctypeslib.as_array(self._lib.spt35_oram_re_ptr(self._core), shape=(self.ORAM_CELLS,))
        self.oram_im = np.ctypeslib.as_array(self._lib.spt35_oram_im_ptr(self._core), shape=(self.ORAM_CELLS,))
        self.tram_re = np.ctypeslib.as_array(self._lib.spt35_tram_re_ptr(self._core), shape=(self.TRAM_CELLS,))
        self.tram_im = np.ctypeslib.as_array(self._lib.spt35_tram_im_ptr(self._core), shape=(self.TRAM_CELLS,))

        self._hooks_keep: dict[int, _HOOK_CB] = {}
        self._watches_keep: list[_WATCH_CB] = []
        self._trace_keep: _TRACE_CB | None = None

        self.events: list[tuple[int, int, int]] = []
        self.waits: list[tuple[int, int]] = []
        self.dsp_calls: list[int] = []
        self.on_evt: Callable[[Spt35Vm, int, int, int], int | None] | None = None
        self.on_wait: Callable[[Spt35Vm, int, int], int | None] | None = None
        self.on_dsp: Callable[[Spt35Vm, int], int | None] | None = None

        self._c_evt = _EVT_CB(self._handle_evt)
        self._c_wait = _WAIT_CB(self._handle_wait)
        self._c_dsp = _DSP_CB(self._handle_dsp)
        self._c_cbs = Spt35CallbacksC(None, self._c_evt, self._c_wait, self._c_dsp)
        self._lib.spt35_set_callbacks(self._core, ctypes.byref(self._c_cbs))
        self.symbols: dict[str, int] = {}

    def close(self) -> None:
        if getattr(self, "_core", None):
            self._lib.spt35_free(self._core)
            self._core = None

    def __enter__(self) -> "Spt35Vm":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _handle_evt(self, _c: int, _op: int, ev_type: int, lvl: int, ev_id: int) -> int:
        self.events.append((int(ev_type), int(lvl), int(ev_id)))
        if self.on_evt is not None:
            r = self.on_evt(self, int(ev_type), int(lvl), int(ev_id))
            return int(r) if r else 0
        return 0

    def _handle_wait(self, _c: int, _op: int, ev_type: int, ev_id: int) -> int:
        self.waits.append((int(ev_type), int(ev_id)))
        if self.on_wait is not None:
            r = self.on_wait(self, int(ev_type), int(ev_id))
            return int(r) if r else 0
        return 0

    def _handle_dsp(self, _c: int, _op: int, cmd63: int) -> int:
        self.dsp_calls.append(int(cmd63))
        if self.on_dsp is not None:
            r = self.on_dsp(self, int(cmd63))
            return int(r) if r else 0
        return 0

    def set_sysram_be(self, is_be: bool) -> None:
        self._lib.spt35_set_sysram_be(self._core, 1 if is_be else 0)

    def load_code(self, code: bytes, base_va: int = 0x0) -> None:
        rc = self._lib.spt35_load_code(self._core, base_va, code, len(code))
        if rc != 0:
            raise RuntimeError(f"spt35_load_code failed ({rc})")

    def load_pspt(
        self,
        source_or_path: str | Path,
        *,
        base_va: int = 0x0,
        defines: Mapping[str, int] | None = None,
        include_dirs: list[Path | str] | None = None,
    ) -> dict[str, int]:
        if isinstance(source_or_path, Path) or (
            isinstance(source_or_path, str) and "\n" not in source_or_path and Path(source_or_path).exists()
        ):
            code, syms = assemble_pspt_file(
                source_or_path, base_va=base_va, defines=defines, include_dirs=include_dirs
            )
        else:
            code, syms = assemble_pspt(
                str(source_or_path), base_va=base_va, defines=defines, include_dirs=include_dirs
            )
        self.load_code(code, base_va=base_va)
        self.symbols = syms
        return syms

    def get_wr(self, idx: int) -> int:
        return int(self._lib.spt35_get_wr(self._core, idx))

    def set_wr(self, idx: int, val48: int) -> None:
        self._lib.spt35_set_wr(self._core, idx, val48 & 0xFFFFFFFFFFFF)

    @property
    def pc(self) -> int:
        return int(self._lib.spt35_get_pc(self._core))

    @pc.setter
    def pc(self, val: int) -> None:
        self._lib.spt35_set_pc(self._core, val & 0xFFFFFFFF)

    @property
    def trap_pc(self) -> int:
        return int(self._lib.spt35_trap_pc(self._core))

    @property
    def spr_rej(self) -> int:
        return int(self._lib.spt35_get_spr_rej(self._core))

    @property
    def spr_maxs_cnt(self) -> int:
        return int(self._lib.spt35_get_spr_maxs_cnt(self._core))

    def reset(self, entry_pc: int = 0x0) -> None:
        self._lib.spt35_reset(self._core, entry_pc & 0xFFFFFFFF)

    def run(self, entry_pc: int | None = None, *, budget: int = 10_000_000) -> tuple[Spt35Stop, int]:
        if entry_pc is not None:
            self.reset(entry_pc)
        ran = ctypes.c_uint64(0)
        rc = self._lib.spt35_step(self._core, budget, ctypes.byref(ran))
        return Spt35Stop(rc), int(ran.value)

    def hook_pc(self, pc: int, fn: Callable[[Spt35Vm], int | None]) -> None:
        cb = _HOOK_CB(lambda _c, _op: int(fn(self) or 0))
        self._hooks_keep[pc] = cb
        if self._lib.spt35_hook_pc(self._core, pc, cb, None) != 0:
            raise RuntimeError(f"Failed to register PC hook at 0x{pc:08x}")

    def unhook_pc(self, pc: int) -> None:
        self._lib.spt35_unhook_pc(self._core, pc)
        self._hooks_keep.pop(pc, None)

    def watch_writes(self, lo: int, hi: int, fn: Callable[[int, int], None]) -> None:
        cb = _WATCH_CB(lambda _c, _op, addr, sz: fn(int(addr), int(sz)))
        self._watches_keep.append(cb)
        if self._lib.spt35_watch_writes(self._core, lo, hi, cb, None) != 0:
            raise RuntimeError("Failed to register write watchpoint")

    def set_trace(self, fn: Callable[[int], None] | None) -> None:
        if fn is None:
            self._trace_keep = None
            self._lib.spt35_set_trace(self._core, _TRACE_CB(), None)
        else:
            cb = _TRACE_CB(lambda _c, _op, pc: fn(int(pc)))
            self._trace_keep = cb
            self._lib.spt35_set_trace(self._core, cb, None)

    def disasm_at(self, addr: int) -> str:
        buf = ctypes.create_string_buffer(256)
        rc = self._lib.spt35_disasm_at(self._core, addr, buf, len(buf))
        if rc < 0:
            raise RuntimeError(f"Failed to disassemble at 0x{addr:08x}")
        return buf.value.decode("utf-8")

    def disasm_pspt_at(self, addr: int, *, symbolize: bool = True) -> str:
        buf = ctypes.create_string_buffer(512)
        rc = self._lib.spt35_disasm_pspt_at(self._core, addr, 1 if symbolize else 0, buf, len(buf))
        if rc < 0:
            raise RuntimeError(f"Failed to disassemble .pspt at 0x{addr:08x}")
        return buf.value.decode("utf-8")

    def get_fmtb_exp(self, addr: int) -> int:
        """Query the CP4Q_FMTB / CP16_FMTB sideband block exponent recorded at SysRAM `addr`."""
        return int(self._lib.spt35_get_fmtb_exp(self._core, addr & 0xFFFFFFFF))

    def get_fmtb_exps(self, base_addr: int, n_beats: int, stride: int = 8) -> bytes:
        """Batch-query `n_beats` CP4Q_FMTB sideband block exponents starting at `base_addr`."""
        if n_beats <= 0:
            return b""
        buf = (ctypes.c_uint8 * n_beats)()
        self._lib.spt35_get_fmtb_exps(self._core, base_addr & 0xFFFFFFFF, n_beats, stride & 0xFFFFFFFF, buf)
        return bytes(buf)

    def set_fmtb_exp(self, addr: int, exp: int) -> None:
        """Record a CP4Q_FMTB / CP16_FMTB sideband block exponent for SysRAM `addr`."""
        self._lib.spt35_set_fmtb_exp(self._core, addr & 0xFFFFFFFF, exp & 0xFF)

    def set_fmtb_exps(
        self,
        base_addr: int,
        exps: bytes | bytearray | memoryview | Sequence[int],
        stride: int = 8,
    ) -> None:
        """Batch-set CP4Q_FMTB sideband block exponents starting at `base_addr`."""
        raw = bytes(exps)
        if not raw:
            return
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        self._lib.spt35_set_fmtb_exps(self._core, base_addr & 0xFFFFFFFF, len(raw), stride & 0xFFFFFFFF, buf)

    def clear_fmtb_exp(self) -> None:
        """Clear all recorded CP4Q_FMTB / CP16_FMTB sideband block exponents."""
        self._lib.spt35_clear_fmtb_exp(self._core)

    def stats(self) -> dict[str, int]:
        st = Spt35StatsC()
        self._lib.spt35_get_stats(self._core, ctypes.byref(st))
        return {
            "steps": int(st.steps),
            "pdma_transfers": int(st.pdma_transfers),
            "pdma_bytes": int(st.pdma_bytes),
            "events": int(st.events),
            "waits": int(st.waits),
            "dsp_calls": int(st.dsp_calls),
        }

    def save(self) -> bytes:
        sz = int(self._lib.spt35_save(self._core, None))
        buf = (ctypes.c_uint8 * sz)()
        self._lib.spt35_save(self._core, buf)
        return bytes(buf)

    def load(self, data: bytes) -> None:
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
        if self._lib.spt35_load(self._core, buf, len(data)) != 0:
            raise ValueError("Invalid SPT3.5 snapshot")
