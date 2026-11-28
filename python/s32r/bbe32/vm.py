# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
"""High-level Bbe32Vm runner backed by native C11 `libbbe32` (with Python IR fallback)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal

from ..bus import S32rBus
from .flix import BundleTx
from .ir import (
    Instruction,
    Program,
    decode_one_bytes,
    load_archive_member_ir,
    load_elf_ir,
    load_tsv_ir,
)
from .memory import Memory
from .native import (
    Bbe32NativeCore,
    Bbe32Stop,
    Bbe32TrapKind,
    NativeMemoryProxy,
    NativeStateProxy,
)
from .ops_bbe import register_bbe_ops
from .ops_bbx import register_bbx_ops
from .ops_core import Handler, register_core_ops, try_exec_sysreg
from .ops_fp import register_fp_ops
from .state import Bbe32State, u32

DEFAULT_RET_SENTINEL = 0x20000000
DEFAULT_STACK_TOP = 0x2411F800


class Bbe32Trap(RuntimeError):
    """Raised on break / ill / simcall / max-steps / missing-PC execution traps."""

    def __init__(self, kind: str, message: str, pc: int = 0):
        super().__init__(f"[{kind}] {message}")
        self.kind = kind
        self.pc = pc


class UnimplementedOpcodeError(Bbe32Trap):
    """Raised immediately whenever an instruction mnemonic is not yet implemented."""

    def __init__(self, mnemonic: str, raw_text: str, pc: int):
        super().__init__("UNIMPL", f"Unimplemented mnemonic '{mnemonic}': {raw_text} @ 0x{pc:08X}", pc=pc)
        self.mnemonic = mnemonic
        self.raw_text = raw_text


@dataclass
class RunResult:
    """Result summary returned by `Bbe32Vm.call()` / `run_until()`."""

    ret_a2: int
    ret_f32_bits: int
    steps: int
    stop_pc: int
    stop_reason: str
    mnemonic_counts: Counter[str] = field(default_factory=Counter)


def build_dispatch_table() -> dict[str, Handler]:
    table: dict[str, Handler] = {}
    register_core_ops(table)
    register_fp_ops(table)
    register_bbe_ops(table)
    register_bbx_ops(table)
    return table


class Bbe32Vm:
    """Scriptable functional VM for NXP S32R41 ConnX BBE32EP + BBX.

    Backend selection (`backend` parameter):
      - `"auto"` (default): uses the native C11 `libbbe32` core for all binary
        programs (`load_binary`, `load_elf`, `load_archive_member`), and
        seamlessly switches to the Python IR reference engine when synthetic
        text-assembly programs (`load_program(make_prog([...]))` / `load_tsv`)
        without machine-code bytes are loaded.
      - `"c"`: strictly uses the native C11 `libbbe32` core.
      - `"py"`: uses the pure-Python reference interpreter (ideal for C-vs-Python
        differential verification).
    """

    def __init__(
        self,
        *,
        bus: S32rBus | None = None,
        strict_mem: bool = False,
        trace: bool = False,
        auto_disasm: bool = True,
        backend: Literal["auto", "c", "py"] = "auto",
    ):
        if backend not in ("auto", "c", "py"):
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'c', or 'py'")
        self._backend = backend
        self._strict_mem = strict_mem
        self.bus = bus
        self.prog = Program()
        self.trace = trace
        self.trace_log: list[str] = []
        self._trace_cb: Callable[["Bbe32Vm", int], None] | None = None
        self._crlu_cb: Callable[[int, int], None] | None = None
        self._pc_hooks: dict[int, Callable[["Bbe32Vm"], bool | None]] = {}
        self._watches: list[tuple[int, int, Callable[[int, int], None]]] = []
        self._stats: Counter[str] = Counter()
        self._auto_disasm = auto_disasm

        self._native: Bbe32NativeCore | None = None
        self._using_c = backend in ("auto", "c")
        self.dispatch: dict[str, Handler] | None = None

        if self._using_c:
            self._native = Bbe32NativeCore(bus=bus, strict_mem=strict_mem)
            self.state: Bbe32State | NativeStateProxy = NativeStateProxy(self._native)
            self.mem: Memory | NativeMemoryProxy = NativeMemoryProxy(self._native, bus=bus)
            self._sync_native_trace()
        else:
            self.state = Bbe32State()
            self.mem = Memory(strict=strict_mem, bus=bus)
            self.dispatch = build_dispatch_table()

    @property
    def backend(self) -> str:
        """Return currently active execution backend (`'c'` or `'py'`)."""
        return "c" if self._using_c else "py"

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None

    def __enter__(self) -> "Bbe32Vm":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _sync_native_trace(self) -> None:
        if self._native is None:
            return
        if self.trace or self._trace_cb is not None:
            def _on_c_trace(pc: int) -> None:
                if self.trace:
                    self.trace_log.append(
                        f"0x{pc:08X} [wb={self.state.windowbase} sp=0x{self.state.get_a(1):08X}] {self.disasm_at(pc)}"
                    )
                if self._trace_cb is not None:
                    self._trace_cb(self, pc)
            self._native.set_trace(_on_c_trace)
        else:
            self._native.set_trace(None)

    def _switch_to_py_backend(self) -> None:
        """Migrate live C11 architectural state/memory/hooks into Python IR backend (for synthetic text IR)."""
        if not self._using_c:
            return
        assert self._native is not None
        c_state = self.state
        c_mem = self.mem
        assert isinstance(c_state, NativeStateProxy)
        assert isinstance(c_mem, NativeMemoryProxy)

        py_st = Bbe32State()
        py_st.pc = c_state.pc
        py_st.steps = c_state.steps
        py_st.ccount = c_state.ccount
        py_st.windowbase = c_state.windowbase
        py_st.ps = c_state.ps
        py_st.lbeg = c_state.lbeg
        py_st.lend = c_state.lend
        py_st.lcount = c_state.lcount
        py_st.sar = c_state.sar
        py_st.br = c_state.br
        for i in range(256):
            py_st.ar[i] = int(self._native._lib.bbe32_get_ar_phys(self._native._core, i))
        for i in range(16):
            py_st.v[i][:] = self._native.get_v(i)
            py_st.lvec[i] = self._native.get_lvec(i)
        for i in range(8):
            py_st.vb[i] = self._native.get_vb(i)
        for key in list(c_state.oram.keys()):
            py_st.oram[key] = c_state.oram[key]
        for reg_id, val in c_state.crlu.items():
            py_st.crlu[reg_id] = val
        for widx, lanes in c_state.spt_wregs.items():
            py_st.spt_wregs[widx] = list(lanes)

        py_mem = Memory(strict=self._strict_mem, bus=self.bus)
        if self.bus is None:
            for base, end, name in c_mem._regions:
                sz = end - base
                if sz > 0:
                    py_mem.map_ram(base, sz, name=name)
                    py_mem.write_bytes(base, c_mem.read_bytes(base, sz))
        for lo, hi, fn in self._watches:
            py_mem.add_write_watchpoint(lo, (hi + 1) & 0xFFFFFFFF, lambda addr, data, _fn=fn: _fn(addr, len(data)))

        self._native.close()
        self._native = None
        self._using_c = False
        self.state = py_st
        self.mem = py_mem
        self.dispatch = build_dispatch_table()

    def load_program(self, prog: Program) -> None:
        self.prog.insns.update(prog.insns)
        self.prog.symbols.update(prog.symbols)

        # Synthetic text-assembly IR (e.g. make_prog([...]) or load_tsv without binary bytes)
        has_text_only_ir = bool(prog.insns) and not bool(prog.segments)
        if self._using_c and has_text_only_ir:
            if self._backend == "c":
                raise RuntimeError("backend='c' requires machine code bytes; use backend='auto' or 'py' for text IR")
            self._switch_to_py_backend()

        for vaddr, data, name in prog.segments:
            self.mem.map_ram(vaddr, len(data), name=name)
            self.mem.write_bytes(vaddr, data)

    def load_elf(
        self,
        elf_path: str | Path,
        *,
        ranges: Iterable[tuple[int, int]] | None = None,
    ) -> Program:
        prog = load_elf_ir(elf_path, ranges=ranges, disasm_ir=(not self._using_c))
        self.load_program(prog)
        return prog

    def load_tsv(self, tsv_path: str | Path, elf_path: str | Path | None = None) -> Program:
        if self._using_c and self._backend == "auto" and elf_path is None:
            self._switch_to_py_backend()
        prog = load_tsv_ir(tsv_path, elf_path=elf_path)
        self.load_program(prog)
        return prog

    def load_archive_member(
        self,
        archive_path: str | Path,
        member_name: str | Iterable[str],
        *,
        base_addr: int = 0x24140000,
    ) -> Program:
        prog = load_archive_member_ir(
            archive_path,
            member_name,
            base_addr=base_addr,
            disasm_ir=(not self._using_c),
        )
        self.load_program(prog)
        return prog

    def load_binary(self, vaddr: int, data: bytes, name: str = "bin") -> None:
        self.mem.map_ram(vaddr, len(data), name=name)
        self.mem.write_bytes(vaddr, data)

    def _decode_live(self, pc: int) -> Instruction | None:
        if not self._auto_disasm:
            return None
        try:
            raw = self.mem.read_bytes(pc, 16)
        except Exception:
            return None
        insn = decode_one_bytes(pc, raw, 0)
        if insn is not None:
            self.prog.insns[pc] = insn
        return insn

    def resolve_target(self, target: int | str) -> int:
        if isinstance(target, int):
            return target & 0xFFFFFFFF
        if target in self.prog.symbols:
            return self.prog.symbols[target]
        raise KeyError(f"Unknown symbol {target!r}")

    def hook_pc(self, target: int | str, cb: Callable[["Bbe32Vm"], bool | None]) -> int:
        addr = self.resolve_target(target)
        self._pc_hooks[addr] = cb
        if self._using_c:
            assert self._native is not None
            # Return 2 to C core when hook returns truthy (handled/emulated stub, continue loop)
            self._native.hook_pc(addr, lambda _cb=cb: 2 if _cb(self) else 0)
        return addr

    def unhook_pc(self, target: int | str) -> None:
        addr = self.resolve_target(target)
        self._pc_hooks.pop(addr, None)
        if self._using_c and self._native is not None:
            self._native.unhook_pc(addr)

    def watch_writes(self, lo: int, hi: int, fn: Callable[[int, int], None]) -> None:
        """Register a memory write watchpoint covering inclusive `[lo, hi]` (mirrors `Spt35Vm.watch_writes`)."""
        lo_u = lo & 0xFFFFFFFF
        hi_u = hi & 0xFFFFFFFF
        self._watches.append((lo_u, hi_u, fn))
        if self._using_c:
            assert self._native is not None
            self._native.watch_writes(lo_u, hi_u, fn)
        else:
            self.mem.add_write_watchpoint(lo_u, (hi_u + 1) & 0xFFFFFFFF, lambda addr, data: fn(addr, len(data)))

    def set_trace(self, fn: Callable[["Bbe32Vm", int], None] | None) -> None:
        """Register (or clear with `None`) a per-instruction trace callback `fn(vm, pc)`."""
        self._trace_cb = fn
        if self._using_c:
            self._sync_native_trace()

    def watch_crlu(self, fn: Callable[[int, int], None] | None) -> None:
        """Register (or clear with `None`) a callback `fn(reg_id, val)` fired on `bbx_scrlu` commits.

        Host writes via `vm.state.crlu[reg_id] = val` do not trigger the callback.
        """
        self._crlu_cb = fn
        if self._using_c and self._native is not None:
            self._native.set_crlu_cb(fn)

    def disasm_at(self, addr: int) -> str:
        """Disassemble the instruction or FLIX bundle at `addr` (mirrors `C6xVm`/`Spt35Vm.disasm_at`)."""
        addr &= 0xFFFFFFFF
        if self._using_c and self._native is not None:
            return self._native.disasm_at(addr)
        insn = self.prog.insns.get(addr)
        if insn is not None:
            return insn.text
        raw = self.mem.read_bytes(addr, 16)
        dec = decode_one_bytes(addr, raw, 0)
        if dec is None:
            return f".byte 0x{raw[0]:02x}"
        return dec.text

    def stats(self) -> dict[str, int]:
        if self._using_c and self._native is not None:
            return self._native.stats()
        return {"steps": self.state.steps}

    def snapshot(self):
        if self._using_c:
            assert self._native is not None
            assert isinstance(self.state, NativeStateProxy)
            return (
                "c",
                self._native.save(),
                self.bus.snapshot() if self.bus is not None else None,
                dict(self.state.oram._lens),
            )
        assert isinstance(self.state, Bbe32State)
        assert isinstance(self.mem, Memory)
        return ("py", self.state.snapshot(), self.mem.snapshot())

    def restore(self, snap) -> None:
        if isinstance(snap, tuple) and snap and snap[0] == "c":
            assert self._using_c and self._native is not None
            assert isinstance(self.state, NativeStateProxy)
            _, c_blob, bus_snap, oram_lens = snap
            self._native.load(c_blob)
            if bus_snap is not None and self.bus is not None:
                self.bus.restore(bus_snap)
            self.state.oram._lens = dict(oram_lens)
            return
        if isinstance(snap, tuple) and snap and snap[0] == "py":
            _, st_snap, mem_snap = snap
        else:
            st_snap, mem_snap = snap
        assert isinstance(self.mem, Memory)
        self.state = st_snap.snapshot()
        self.mem.restore(mem_snap)

    def _raise_native_stop(self, stop: Bbe32Stop, max_steps: int) -> None:
        assert self._native is not None
        pc = self._native.trap_pc or self._native.pc
        tk = self._native.trap_kind
        info = self._native.trap_info
        if stop == Bbe32Stop.BUDGET:
            raise Bbe32Trap("MAX_STEPS", f"Exceeded {max_steps} steps at PC=0x{self._native.pc:08X}", pc=self._native.pc)
        if tk == Bbe32TrapKind.UNIMPL:
            raise UnimplementedOpcodeError(info, info, pc)
        kind_name = tk.name if tk != Bbe32TrapKind.NONE else stop.name
        raise Bbe32Trap(kind_name, info or f"Stopped with {stop.name} @ 0x{pc:08X}", pc=pc)

    def step(self) -> Instruction:
        if self._using_c:
            assert self._native is not None
            self._sync_native_trace()
            pc = self._native.pc
            text = self.disasm_at(pc)
            stop, _ = self._native.step(1)
            if stop not in (Bbe32Stop.OK, Bbe32Stop.BUDGET, Bbe32Stop.HOOK):
                self._raise_native_stop(stop, 1)
            return Instruction(pc=pc, size=0, next_pc=self._native.pc, is_bundle=text.startswith("{"), slots=(), text=text)

        assert isinstance(self.state, Bbe32State)
        assert isinstance(self.mem, Memory)
        assert self.dispatch is not None

        pc = self.state.pc
        hook = self._pc_hooks.get(pc)
        if hook is not None:
            if hook(self):
                return Instruction(pc=pc, size=0, next_pc=self.state.pc, is_bundle=False, slots=(), text="<hook>")

        insn = self.prog.insns.get(pc)
        if insn is None:
            insn = self._decode_live(pc)
        if insn is None:
            raise Bbe32Trap("NO_INSN", f"No decoded instruction at PC=0x{pc:08X}", pc=pc)

        if self.trace:
            self.trace_log.append(
                f"0x{pc:08X} [wb={self.state.windowbase} sp=0x{self.state.get_a(1):08X}] {insn.text}"
            )
        if self._trace_cb is not None:
            self._trace_cb(self, pc)

        tx = BundleTx()
        for slot in insn.slots:
            mn = slot.mnemonic
            self._stats[mn] += 1
            handler = self.dispatch.get(mn)
            if handler is not None:
                handler(self.state, self.mem, insn, slot, tx)
            elif not try_exec_sysreg(self.state, slot, tx):
                raise UnimplementedOpcodeError(mn, slot.raw_text, pc)

        if tx.trap is not None:
            kind, msg = tx.trap
            raise Bbe32Trap(kind, msg, pc=pc)

        tx.commit(self.state, self.mem, insn.next_pc, crlu_cb=self._crlu_cb)
        return insn

    def run_until(self, stop_pcs: set[int] | int, *, max_steps: int = 2_000_000) -> RunResult:
        stops = {stop_pcs} if isinstance(stop_pcs, int) else set(stop_pcs)
        if self._using_c:
            assert self._native is not None
            self._sync_native_trace()
            stop, ran = self._native.run_until(sorted(stops), max_steps)
            if stop != Bbe32Stop.OK:
                self._raise_native_stop(stop, max_steps)
            return RunResult(
                ret_a2=self._native.get_a(2),
                ret_f32_bits=self._native.get_f32_bits(0),
                steps=ran,
                stop_pc=self._native.pc,
                stop_reason="RETURN",
            )

        start_steps = self.state.steps
        before = self._stats.copy()

        while self.state.pc not in stops:
            if (self.state.steps - start_steps) >= max_steps:
                raise Bbe32Trap("MAX_STEPS", f"Exceeded {max_steps} steps at PC=0x{self.state.pc:08X}", pc=self.state.pc)
            self.step()

        local_counts: Counter[str] = Counter()
        for k, v in self._stats.items():
            diff = v - before.get(k, 0)
            if diff:
                local_counts[k] = diff

        return RunResult(
            ret_a2=self.state.get_a(2),
            ret_f32_bits=self.state.get_f32_bits(0),
            steps=self.state.steps - start_steps,
            stop_pc=self.state.pc,
            stop_reason="RETURN",
            mnemonic_counts=local_counts,
        )

    def call(
        self,
        target: int | str,
        args: list[int] | tuple[int, ...] = (),
        *,
        vargs: dict[int, float | int | bytes] | None = None,
        call_inc: int = 2,
        stack_top: int = DEFAULT_STACK_TOP,
        ret_sentinel: int = DEFAULT_RET_SENTINEL,
        max_steps: int = 2_000_000,
    ) -> RunResult:
        entry_pc = self.resolve_target(target)
        if vargs:
            for vidx, val in vargs.items():
                if isinstance(val, (bytes, bytearray)):
                    self.state.v[vidx][:] = val
                elif isinstance(val, float):
                    self.state.set_f32(vidx, val)
                else:
                    self.state.set_f32_bits(vidx, int(val))

        if self._using_c:
            assert self._native is not None
            self._sync_native_trace()
            stop, ran, ret_a2 = self._native.call(
                entry_pc,
                args,
                call_inc=call_inc,
                stack_top=stack_top,
                ret_sentinel=ret_sentinel,
                budget=max_steps,
            )
            if stop != Bbe32Stop.OK:
                self._raise_native_stop(stop, max_steps)
            return RunResult(
                ret_a2=ret_a2,
                ret_f32_bits=self._native.get_f32_bits(0),
                steps=ran,
                stop_pc=self._native.pc,
                stop_reason="RETURN",
            )

        self.mem.map_ram(stack_top - 0x8000, 0x9000, name="stack")
        self.state.windowbase = 0
        self.state.ps_callinc = call_inc
        self.state.lbeg = 0
        self.state.lend = 0
        self.state.lcount = 0
        self.state.set_a(1, stack_top)

        ret_encoded = (ret_sentinel & 0x3FFFFFFF) | ((call_inc & 0x3) << 30)
        self.state.set_a(call_inc * 4, ret_encoded)

        for i, val in enumerate(args[:6]):
            self.state.set_a(call_inc * 4 + 2 + i, u32(val))
        for i, val in enumerate(args[6:]):
            self.mem.write_u32(stack_top + i * 4, u32(val))

        self.state.pc = entry_pc
        res = self.run_until(ret_sentinel, max_steps=max_steps)
        res.ret_a2 = self.state.get_a(call_inc * 4 + 2)
        return res
