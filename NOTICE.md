# Attribution & Licensing

`s32r-emu` is distributed under the GNU General Public License version 3 or later
(`GPL-3.0-or-later`). See [LICENSE](LICENSE) and
[LICENSES/GPL-3.0-or-later.txt](LICENSES/GPL-3.0-or-later.txt).

## Upstream Sources

1. NXP `gdb_bbe32` (`spt_bbe32_vfpu_gold_r1p3` Xtensa BBE32EP + BBX configuration)
   - Repository: <https://github.com/nxp-auto-tools/gdb_bbe32>
   - Branch: `devel-bbe32_vfpu_gold_r1p3`
   - Commit: `0217324dfe987b6332fdff81363c674010f7effe`
   - Verbatim files in `core/bbe32/binutils/`:
     - `xtensa-modules.c`: Copyright (c) 2003-2021 Tensilica Inc., MIT License
       ([LICENSES/MIT-Tensilica.txt](LICENSES/MIT-Tensilica.txt))
     - `xtensa-isa.c`, `xtensa-isa.h`, `xtensa-isa-internal.h`:
       Copyright (C) 2003-2016 Free Software Foundation, Inc., `GPL-3.0-or-later`
       (`xtensa-isa.c` adds a `sreg->number >= 0` guard in `xtensa_isa_init()`
       for unnumbered TIE user registers with `number == -1`).
   - `core/bbe32/bbe32_disasm.c` mirrors the operand/bundle formatting of
     GNU Binutils `opcodes/xtensa-dis.c` (`GPL-3.0-or-later`).

2. NXP `spt` (SPT 3.x Architecture Description Language & Register Includes)
   - Repository: <https://github.com/nxp-auto-tools/spt>
   - License: `BSD-3-Clause` ([LICENSES/BSD-3-Clause.txt](LICENSES/BSD-3-Clause.txt))
   - Used as the bitfield reference for `core/spt35/spt35_decode.c` and
     `python/s32r/spt35_asm.py` (standard ORAM/TRAM/WR naming conventions).

## Original Work & Modifications

Copyright (C) 2026 kojimako.

- Standalone C11 NXP SPT 3.5 bit-exact emulator (`core/spt35/`, `libspt35`),
  128-bit disassembler CLI (`tools/spt35dis.c`), and pure-Python `.pspt`
  assembler (`python/s32r/spt35_asm.py`).
- Standalone C11 BBE32EP + BBX execution core (`core/bbe32/bbe32_{decode,core,ops_*}.c`,
  `libbbe32`), disassembler library and CLI (`core/bbe32/bbe32_disasm.c`,
  `tools/bbe32dis.c`), Python wrapper and reference interpreter (`python/s32r/bbe32/`),
  IDA/Ghidra scripts (`tools/`), and shared-bus SPT/BBE32 co-simulation
  (`core/s32r_bus.h`, `python/s32r/system.py`).

## Proprietary SDK Disclaimer

This repository contains no NXP confidential SDK binaries, proprietary radar
firmware, or copyrighted NXP RSDK golden test vectors. Optional `make rsdk-test`
targets require users to supply their own licensed NXP S32R41 RSDK installation
via `NXP_RSDK_DIR`.
