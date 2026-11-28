# s32r-emu

Standalone functional emulator, assembler, and disassembler for NXP S32R41, S32R45,
and SAF85xx radar accelerators. Includes C11 execution libraries for SPT 3.5
(`libspt35`) and ConnX BBE32EP + BBX (`libbbe32`), standalone CLI disassemblers
(`spt35dis`, `bbe32dis`), a pure-Python `.pspt` assembler, Python `ctypes` wrappers
(`s32r.Spt35Vm`, `s32r.Bbe32Vm`, `s32r.S32rSystem`), and IDA/Ghidra annotation
scripts.

## What Is Modeled

- SPT 3.5 (`core/spt35/`, `libspt35.so`): 128-bit instruction decoder and
  disassembler, 32K-cell OPRAM, 8K-cell TRAM, 48x48-bit work registers, hardware
  `loop`/`next` and 4-level `repeat`, Q24.2 DIT FFT (`rdx4`, `rdx2`, `.opsplit`,
  windowing), `vmt`/`scp`/`hist`/`maxs`/`sort`, PDMA (uncompressed and block-floating
  formats, big- and little-endian SysRAM), PC hooks, write watchpoints, trace, and
  snapshots.
- ConnX BBE32EP + NXP BBX (`core/bbe32/`, `libbbe32.so`, `libbbe32_disasm.so`):
  in-process Xtensa/FLIX decoder built directly from the Tensilica/NXP ISA tables,
  direct-mapped 4096-entry bundle cache, atomic per-bundle FLIX commit, 64-window
  `AR` file, zero-overhead loops, IEEE-754 single-precision scalar and 8-lane vector
  VFPU (`fmaf`), 16x16-bit SIMD and 16x40-bit accumulators, NXP BBX 24-bit `lvec` /
  56-bit `wwv` / FFT / ORAM / W-register / CRLU instructions, in-place ELF `.o`
  `R_XTENSA_SLOT*` relocation patching, and a pure-Python reference backend
  (`backend="py"`) for differential testing.
- Co-simulation (`s32r.S32rSystem`): shared sparse byte-addressable bus
  (`core/s32r_bus.h`), live 256 KiB SPT OPRAM MMIO window, and SPT `dsp` opcode
  dispatch into BBE32 handlers.

## Verification & Precision Notes

| Component | Status | Notes |
|---|---|---|
| SPT 3.5 `init`, `range`, `doppler`, `ncc`, `peakSearch` | `silicon-0bit` | 0 / 1,150,976 byte diffs (exact SHA-256) against the 5 NXP S32R41 `.dat` reference outputs |
| SPT 3.5 `3dfft`, `dbfdoa`, `CP4D` 1024x128, 116 `.pspt` kernels | `rsdk-verified` | 116/116 official `.pspt` kernels assemble and decode (`5,949/5,949` valid); pipelines checked against NumPy |
| BBE32EP + BBX disassembler (`libbbe32_disasm`, `bbe32dis`) | `tool-0diff` | 0 diffs against `xtensa-elf-objdump` across 20k+ S32R41 instructions |
| BBE32EP LAL (`librsdk_DSP_lal.a`, 45,995/45,995 ops) | `rsdk-verified` | 17 compiled kernels verified (vector ops, matmul, xcorr, Cholesky, inv/det, QR, trig/log, sort); 0-byte C vs. Python diff |
| BBX 24-bit radar algos (`librsdk_DSP_radar_bb_algos_S32R41.a`, 9,390/9,390 ops) | `rsdk-verified` | 6 compiled kernels verified (Reord, FFT 128/256/512, Fft2Real, DOA128, Hist, OS-CFAR ORAM); 0-byte C vs. Python diff |
| DSP dispatcher (`librsdk_DSP_dispatcher_S32R41.a`, 3,567/3,567 ops) | `rsdk-verified` | Full opcode coverage; compiled SAE J1850 `GenCrc8` verified |
| SPT 3.5 <-> BBE32EP co-simulation | `self-tested` | Covered by `make cosim-test` |

Only the five official S32R41 SPT 3.5 golden `.dat` kernels above are verified to
0 bits against silicon output. Known unverified rounding/table boundaries:

- BBE32EP FP32 approximate seeds (`div0`, `sqrt0`, `recip0`, `rsqrt0`, and vector
  `bbe_*0n_2xf32`): modeled by truncating the exact reciprocal/rsqrt to 8 mantissa
  bits (`& 0xFFFF8000u`) rather than a dumped silicon ROM. Multi-step Newton-Raphson
  sequences (`xt-xcc` division and square root) converge to 0-1 ULP; single-step
  approximate results may differ by a few ULP.
- BBE32EP FP32 `FCR` modes: FMA uses single-rounding C11 `fmaf()`
  (`-ffp-contract=off -frounding-math`) in default round-to-nearest-even (`RN`).
  Non-default `FCR` rounding modes (`RZ`/`RP`/`RM`) and subnormal flush-to-zero are
  not yet checked against silicon.
- BBX 24-bit FFT rounding (`bbx_fftmulnx24cpackq`, `bbx_fftadd4sabnx24`,
  `bbx_fftadd4scdnx24`): uses round-half-up `((val + (1LL << (sh - 1))) >> sh)` with
  signed 24-bit saturation. Exact midpoint tie-breaking on silicon (half-up vs.
  convergent half-to-even vs. half-away-from-zero) is not yet confirmed (~1 LSB on
  exact ties).
- SPT 3.5 compression and adaptive scaling (`CP4D`/`CP4Q`/`adptv`): functional
  end-to-end radar execution is tested (1024x128 `CP4D` recovers the synthetic target
  bin), but exact 1-LSB exponent-threshold and bit-packing edge cases are not yet
  0-bit verified against silicon or MEX dumps.

## Building

Requires a C11 compiler (`clang` or `gcc`), `make`, Python 3.10+, and `numpy`.
No NXP SDK or external Xtensa binutils installation is required.

```bash
make -j4       # builds libspt35.so, spt35dis, libbbe32_disasm.so, libbbe32.so, bbe32dis
make test      # runs C unit tests and Python SPT 3.5, BBE32, and co-sim tests
```

## Usage

### SPT 3.5 (`s32r.Spt35Vm`)

```python
import sys
sys.path.insert(0, "python")

from s32r import Spt35Vm, Spt35Stop

with Spt35Vm() as vm:
    vm.load_pspt("""
        set #0, WR_1
        loop #10
            add .noshift .mod24 WR_1, #3, WR_1
        next
        stop
    """)
    stop, steps = vm.run(0x0)
    assert stop == Spt35Stop.OK and vm.get_wr(1) == 30
```

### BBE32EP + BBX (`s32r.Bbe32Vm`)

```python
import sys
sys.path.insert(0, "python")

from s32r import Bbe32Vm

with Bbe32Vm() as vm:                # native C11 libbbe32.so (backend="auto"|"c"|"py")
    vm.load_elf("dsp_firmware.elf")
    res = vm.call("my_bbe_kernel", [0x24100000, 0x24102000, 128])
    print(f"ret_a2=0x{res.ret_a2:08x} steps={res.steps} stats={vm.stats()}")
```

### Co-Simulation (`s32r.S32rSystem`)

```python
from s32r import S32rSystem

with S32rSystem(profile="s32r41") as emu:
    emu.bbe.load_elf("dsp_firmware.elf")
    emu.register_dsp_handler(0x42, lambda s, cmd: s.bbe.call("on_spt_cmd", [s.mem_map["oram_window"]]))
    emu.spt.load_pspt("pipeline.pspt")
    emu.spt.run(0x0)
```

### CLI Disassemblers & Tools

```bash
./build/spt35dis kernel.bin 0x00000000
./build/spt35dis --stats kernel.bin
./build/spt35dis --pspt --comments kernel.bin 0x34380000 -o kernel.pspt
python3 -m s32r.spt35_disasm --comments kernel.bin 0x34380000 -o kernel.pspt

./build/bbe32dis firmware.elf
./build/bbe32dis --stats firmware.elf
./build/bbe32dis raw_code.bin 0x24140000

# Listing TSV for IDA Pro / Ghidra import, and opcode coverage audit
python3 tools/bbe32_ir.py firmware.elf -o out_dir
python3 tools/bbe32_dis_audit.py firmware.elf
```

See [docs/BBE32_TOOLING.md](docs/BBE32_TOOLING.md) for IDA Pro (`tools/ida/`) and
Ghidra (`tools/ghidra/`) usage.

## Tests

`make test` runs without any NXP SDK (`spt35_unit_test`, `bbe32_unit_test`,
`run_spt35_tests.py`, `run_bbe32_tests.py`, and `run_cosim_tests.py`).

If a local NXP S32R41 RSDK tree is installed, `make rsdk-test` runs the 5 SPT 3.5
0-bit golden kernels, 116-kernel `.pspt` assembly/disassembly check, 3DFFT, DBF-DOA,
CP4D, and compiled BBE32 LAL/Radar BB/Dispatcher tests (skips when `NXP_RSDK_DIR` is
unset):

```bash
NXP_RSDK_DIR=/path/to/rsdk make rsdk-test
```

No proprietary NXP files (`.pspt`, `.dat`, `.a`, or firmware images) are included in
this repository.

## Documentation & License

- Internal architecture and precision details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- IDA Pro / Ghidra scripts: [docs/BBE32_TOOLING.md](docs/BBE32_TOOLING.md)
- Licensing and upstream notices: [LICENSE](LICENSE), [NOTICE.md](NOTICE.md)

`s32r-emu` is licensed under `GPL-3.0-or-later`. The vendored Xtensa/BBE32 ISA
tables (`core/bbe32/binutils/xtensa-modules.c`) are MIT-licensed (Tensilica/Cadence
via `nxp-auto-tools/gdb_bbe32`), and `xtensa-isa.c` is `GPL-3.0-or-later` (GNU
Binutils).
