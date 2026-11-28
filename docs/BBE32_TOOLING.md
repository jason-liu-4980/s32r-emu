# BBE32 & SPT 3.5 Reverse-Engineering Tooling

`s32r-emu` bundles standalone disassemblers, TSV IR generators, ISA extractors, and IDA Pro / Ghidra annotation scripts under `tools/`. All disassembly runs natively through `build/libbbe32_disasm.so` and `build/libspt35.so` without external NXP binutils.

## 1. Generating `bbe32_ir.tsv`

```bash
python3 tools/bbe32_ir.py firmware.elf -o out_dir
```

By default `tools/bbe32_ir.py` linearly disassembles every `SHF_EXECINSTR` section of the ELF32 binary. When decoding around known entry points (e.g., dispatcher tables or manually audited ranges), pass one or more non-overlapping `--range START:END` flags:

```bash
python3 tools/bbe32_ir.py firmware.elf -o out_dir \
    --range 0x24140000:0x24140800 \
    --range 0x24141000:0x24142000
```

### TSV Format

Each tab-separated row is:

```
EA	size	kind	mnemonic		text	bytes
```

- `EA`: uppercase hex virtual address
- `size`: instruction or bundle byte length (`2`, `3`, `6`, `12`, or `1` for data)
- `kind`: `insn`, `bundle`, or `data`
- `mnemonic`: primary mnemonic (`bundle` for multi-slot FLIX packets)
- Column 5: reserved empty column (backwards-compatible with 6-column importers)
- `text`: full disassembly text
- `bytes`: raw little-endian instruction bytes in memory order (hex)

## 2. Ghidra Import & Verification (`tools/ghidra/`)

1. Import the ELF into a fresh Ghidra project and run initial auto-analysis first.
2. Run `BBE32ImportIR.java` in headless mode with `-noanalysis` (running `-import` with analysis enabled causes headless post-analysis to rewrite the listing after verification):

```bash
analyzeHeadless /path/to/proj proj_name \
    -process firmware.elf -noanalysis \
    -scriptPath tools/ghidra \
    -postScript BBE32ImportIR.java out_dir/bbe32_ir.tsv
```

3. Reopen with `-noanalysis` and verify with `BBE32Verify.java`:

```bash
analyzeHeadless /path/to/proj proj_name \
    -process firmware.elf -noanalysis \
    -scriptPath tools/ghidra \
    -postScript BBE32Verify.java out_dir/bbe32_ir.tsv require-entries
```

Import behavior:
- Preserves or creates native Xtensa instructions where byte lengths match.
- Defines BBE/TIE instructions, 6-/12-byte FLIX bundles, and invalid/data rows as exact-length opaque data items so instruction boundaries stay aligned.
- Writes full disassembly text as EOL comments on every site and bookmarks FLIX bundles and `entry` instructions.
- `require-entries` asserts that every `entry` row in the TSV exists as a native `entry` instruction of equal length in the Ghidra database.

## 3. IDA Pro Annotation (`tools/ida/`)

- **BBE32**: Run `tools/ida/ida_bbe32_annotate.py` inside IDA Pro and select the generated `bbe32_ir.tsv`. It validates raw bytes against the IDB, defines exact-length items for FLIX/BBE/TIE encodings, and attaches full disassembly comments.
- **SPT 3.5**: Run `tools/ida/ida_spt35_annotate.py` inside IDA Pro on an IDB containing SPT 3.5 128-bit microcode segments to decode and comment instructions via `libspt35.so`.

## 4. ISA Extraction & Coverage Auditing

- Rebuild the BBE32EP + BBX ISA JSON summary directly from the vendored table:

```bash
python3 tools/bbe32_isa_extract.py core/bbe32/binutils/xtensa-modules.c
```

- Audit `Bbe32Vm` instruction-handler coverage on any BBE32 ELF32 binary, `.a` static library, or `bbe32_ir.tsv`:

```bash
python3 tools/bbe32_dis_audit.py firmware.elf
python3 tools/bbe32_dis_audit.py librsdk_DSP_lal.a
```
