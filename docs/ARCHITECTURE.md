# Architecture & Arithmetic Notes

`s32r-emu` provides C11 execution libraries for NXP S32R41 / S32R45 / SAF85xx SPT 3.5
(`core/spt35/`, `libspt35.so`) and ConnX BBE32EP + NXP BBX (`core/bbe32/`,
`libbbe32.so`), a standalone BBE32 disassembler (`libbbe32_disasm.so`, `bbe32dis`),
and a shared byte-addressable bus (`core/s32r_bus.h`) for dual-core co-simulation.

## SPT 3.5 (`core/spt35/`)

### State & Decode

- OPRAM: 32,768 complex 48-bit cells (`int32_t oram_re[32768]`, `oram_im[32768]`,
  signed 24-bit clamped `[-2^23, 2^23 - 1]`), exposed zero-copy to Python via NumPy
  `ctypeslib.as_array()`.
- TRAM: 8,192 complex 32-bit cells (`int32_t tram_re[8192]`, `tram_im[8192]`, signed
  16-bit coefficients for octant twiddles, reordered windows, and steering vectors).
- Work registers: 48 x 48-bit `WR_0..WR_47` (`im24 << 24 | re24`), `loop`/`next`
  stack, 4-level `repeat` state (applies to the immediately following vector or PDMA
  instruction), and `SPR_REJ` for `maxs` rejection counting.
- Instructions are 128-bit big-endian words (`uint64_t hi, lo`) decoded into
  `spt35_insn` (`core/spt35/spt35_decode.{h,c}`), shared by `libspt35.so` and
  `spt35dis`.

### Arithmetic (`spt35_arith.c`, `spt35_exec.c`, `spt35_mem.c`)

The five official S32R41 reference stages (`init`, `range`, `doppler`, `ncc`,
`peakSearch`) match hardware golden `.dat` outputs bit-for-bit:

- Q24.2 datapath and rounding: 24x16 multipliers (windowing, twiddle multiply,
  `.opsplit` scaling, `scp` taps) round with symmetric round-half-away-from-zero
  `rha0(x, 13)`. 4-way butterflies (`rdx4`) and 4-tap `scp` finalize with
  `rha0(sum, 4)`; 2-way butterflies (`rdx2`, `.opsplit`) finalize with `rha0(sum, 3)`.
  `vmt.shift_sq2s2` uses floor arithmetic right shift (`>> shift`).
- DIT FFT and `.opsplit`: round 0 reads TRAM reordered window coefficients (S32R41
  RM §68.9.9.7 layout) and prescales (`<< 8` with `.shift8`). Subsequent rounds
  apply pre-twiddle multiplication to all branches including branch 0
  (`W^0 = (32767, 0)`) through the Q2 multiplier. `rdx2 .opsplit` likewise runs both
  inputs through the `(32767, 0)` Q2 multiplier before splitting dual-real spectra.
- Non-coherent combining (`vmt.mag_sq2s1`, `scp`, `vmt.sq1`, `hist`):
  `vmt.mag_sq2s1` computes `max((mx >> 1) + (mn >> 4), (53*mx + 37*mn) >> 7)` with
  `mx = max(|re|, |im|)` and `mn = min(|re|, |im|)`. `vmt.sq1` normalizes to a
  12-bit round-half-up mantissa prior to squaring (`12x12 -> 24b`), then encodes
  `((exp << 8) | LUT256[top8])` using the 256-byte fractional Log2 table (`u6.8`).
- PDMA: supports `.16real`, `.16cmplx` (`[im, re]`), `.16swap` (`[re, im]`),
  `.24real`, `.48real`, and block-floating codecs (`.cp4d`, `.cp4q`, `.cp4q_fmtb`,
  `.cp8d`, `.cp16`). `sysram_be=True` selects big-endian 64-bit word order matching
  NXP RSDK offline `.dat` files; `sysram_be=False` uses native little-endian order.

### `.pspt` Assembler (`python/s32r/spt35_asm.py`)

Handles `.include`, `.set`, `.equ`, `.extern`, C `#include`/`#define` (including
function-like macros), `.if`/`.elseif`/`.else`/`.ifdef`/`.endif`, label resolution,
`.ind` indirect operands, `sel .re/.im`, 4-word `dsp .block`, and GNU `as`
expression precedence (`<<`/`>>` tighter than `+`/`-`). All 116 official S32R41
`.pspt` kernels assemble cleanly (`5,949/5,949` instructions decode in `spt35dis`).

## ConnX BBE32EP + NXP BBX (`core/bbe32/` & `python/s32r/bbe32/`)

### Native Disassembler (`core/bbe32/bbe32_disasm.c`)

Vendors four upstream ISA files from `nxp-auto-tools/gdb_bbe32` (`xtensa-modules.c`,
`xtensa-isa.c`, `xtensa-isa.h`, `xtensa-isa-internal.h`) with minimal standalone
headers (`sysdep.h`, `bfd.h`, `libbfd.h`, `ansidecl.h`) so `libbbe32_disasm.so` and
`bbe32dis` build directly with `cc` without autotools or libbfd. Output matches
`xtensa-elf-objdump` across 16-bit, 24-bit, 6-byte FLIX, and 12-byte FLIX bundles
(17 formats, 63 slots, 1,271 ISA opcode entries).

### C11 Execution Core (`bbe32_{decode,core,ops_core,ops_fp,ops_bbe,ops_bbx}.c`)

- Decode table and bundle cache: `bbe32_decode_init()` populates `g_opc_map[2048]`
  indexed by `xtensa_opcode`, mapping every opcode (including predicated `*_2xf32t`/
  `f` variants and 193 `rsr.*`/`wsr.*`/`xsr.*`/`rur.*`/`wur.*` opcodes) to compact
  `(op, sub, pred)` tags. Decoded `bbe32_bundle` entries (up to 5 slots x 6 operands
  with register-file tags) live in a 4,096-entry direct-mapped cache indexed by PC.
  A 64-bit page bloom filter (`cache_page_bloom`) tracks cached code pages so data
  stores skip cache invalidation while writes to code pages flush the cache.
- Atomic FLIX commit (`bbe32_tx`): all slots in a bundle read pre-bundle state and
  stage updates in a stack-allocated `bbe32_tx` (clearing only the 48-byte
  `bbe32_tx_hdr` per cycle). `tx_commit()` applies writes in order: logical and
  physical `AR` writes, vector / lane-0-zeroing scalar VFPU / `vb` / `s` / `u` /
  `wv` / `lvec` / `wwv` / `wl`, `BR` / control / BBX states / sysregs / ORAM /
  W-regs / CRLU / SPT queues, memory writes (firing watchpoints), `windowbase` /
  `CALLINC` rotation, and next PC with zero-overhead loop check (`LBEG`/`LEND`/
  `LCOUNT`).
- Binary relocation patching (`bbe32_apply_slot_reloc`): uses
  `xtensa_operand_do_reloc`, `xtensa_operand_encode`, `xtensa_operand_set_field`,
  `xtensa_format_set_slot`, and `xtensa_insnbuf_to_chars` to patch
  `R_XTENSA_SLOT{0..14}_{OP,ALT}` (`const16` and PC-relative branches/calls/loops)
  directly into section bytes when linking `.a` archives in `ir.py`.
- Python wrapper (`Bbe32Vm`): `backend="auto"` (default) and `backend="c"` execute
  ELF, `.a`, and raw binary programs on `libbbe32.so` through `NativeStateProxy` and
  `NativeMemoryProxy`, supporting `hook_pc`, `watch_writes`, `set_trace`,
  `disasm_at`, and `bbe32_save`/`bbe32_load`. `backend="py"` keeps the pure-Python
  interpreter for synthetic text-IR unit tests (`make_prog`) and C-vs-Python
  differential checks.

## Shared Bus & Co-Simulation (`core/s32r_bus.h`, `python/s32r/{bus,system}.py`)

- `S32rBus` stores sparse 4 KiB pages for SysRAM and registered MMIO ranges,
  exported to both `libspt35` and `libbbe32` via the `s32r_bus` read/write vtable.
- Standalone `Bbe32Vm()` (`bus=None`) uses `libbbe32`'s internal C 4 KiB page table
  to avoid Python callback overhead on memory instructions.
- `S32rSystem` attaches `Spt35Vm` and `Bbe32Vm` to one `S32rBus`, maps SPT's 32K
  OPRAM cells as a live 256 KiB MMIO window (`0x33E00000` on S32R41/SAF85xx,
  `0x34400000` on S32R45; packed `<int32 re, int32 im>`), and routes SPT `dsp #cmd`
  instructions to registered handlers.

## Unverified Precision Boundaries

| Area | Location | Current Behavior | Open Verification Item |
|---|---|---|---|
| BBE32EP FP32 FMA & `FCR` | `core/bbe32/bbe32_ops_fp.c` | Single-rounding C11 `fmaf()` (`-ffp-contract=off -frounding-math`), default RN | Non-default `FCR` rounding (`RZ`/`RP`/`RM`) and subnormal FTZ not verified against silicon |
| BBE32EP FP32 approx seeds (`div0`/`sqrt0`/`recip0`/`rsqrt0` + `bbe_*0n_2xf32`) | `core/bbe32/bbe32_ops_fp.c` | Exact reciprocal/rsqrt truncated to 8 mantissa bits (`& 0xFFFF8000u`) | Not dumped from silicon seed ROM; multi-step NR converges to 0-1 ULP, single-step approx may differ by a few ULP |
| BBX 24-bit FFT rounding (`bbx_fftmulnx24cpackq`, `bbx_fftadd4s*`) | `core/bbe32/bbe32_ops_bbx.c` | Round-half-up `((val + (1LL << (sh - 1))) >> sh)` + signed 24-bit saturation | Midpoint tie-breaking on silicon (half-up vs. half-to-even vs. half-away) not yet verified against hardware / Xtensa-ISS (~1 LSB) |
| SPT 3.5 compression & adaptive scaling (`CP4D`/`CP4Q`/`adptv`) | `core/spt35/spt35_mem.c`, `spt35_exec.c` | Verified functionally on 1024x128 `CP4D` range + Doppler pipeline | Exact 1-LSB exponent-threshold and bit-packing edge cases not yet 0-bit verified against silicon/MEX dumps |
