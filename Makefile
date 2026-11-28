# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 kojimako.
# NXP S32R41 / S32R45 SPT 3.5 & ConnX BBE32EP + BBX emulator

O       ?= build
CC      ?= cc
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
PYTHON  ?= python3

ifeq ($(UNAME_S)-$(UNAME_M),Darwin-arm64)
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif

CFLAGS ?= -O3 -g -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
CFLAGS += $(ARCH_FLAGS) -std=gnu11 -Icore -ffp-contract=off -frounding-math

BINUTILS_CFLAGS := -O2 -g -std=gnu11 -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers -Icore -Icore/bbe32/binutils

SPT35_SRCS = \
	core/spt35/spt35_decode.c \
	core/spt35/spt35_pspt.c \
	core/spt35/spt35_arith.c \
	core/spt35/spt35_mem.c \
	core/spt35/spt35_exec.c \
	core/spt35/spt35_core.c

SPT35_OBJS = $(patsubst core/spt35/%.c,$(O)/spt35_%.o,$(SPT35_SRCS))
SPT35_HDRS = $(wildcard core/*.h core/spt35/*.h)

BBE32_DIS_OBJS = $(O)/bbe32_xtensa_modules.o $(O)/bbe32_xtensa_isa.o $(O)/bbe32_disasm.o
BBE32_DIS_HDRS = $(wildcard core/*.h core/bbe32/*.h core/bbe32/binutils/*.h)

BBE32_SRCS = \
	core/bbe32/bbe32_decode.c \
	core/bbe32/bbe32_core.c \
	core/bbe32/bbe32_ops_core.c \
	core/bbe32/bbe32_ops_fp.c \
	core/bbe32/bbe32_ops_bbe.c \
	core/bbe32/bbe32_ops_bbx.c

BBE32_OBJS = $(patsubst core/bbe32/%.c,$(O)/bbe32_core_%.o,$(BBE32_SRCS))

.PHONY: all clean test spt35-test spt35-c-test bbe32-test bbe32-c-test cosim-test rsdk-test

all: $(O)/libspt35.so $(O)/spt35dis $(O)/libbbe32_disasm.so $(O)/libbbe32.so $(O)/bbe32dis

$(O):
	mkdir -p $(O)

$(O)/spt35_%.o: core/spt35/%.c $(SPT35_HDRS) | $(O)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(O)/libspt35.so: $(SPT35_OBJS) | $(O)
	$(CC) $(CFLAGS) -fPIC -shared $(SPT35_OBJS) -o $@ -lm
ifeq ($(UNAME_S),Darwin)
	ln -sf libspt35.so $(O)/libspt35.dylib
endif

$(O)/spt35dis: tools/spt35dis.c $(O)/spt35_spt35_decode.o $(O)/spt35_spt35_pspt.o | $(O)
	$(CC) $(CFLAGS) $^ -o $@

$(O)/bbe32_xtensa_modules.o: core/bbe32/binutils/xtensa-modules.c $(BBE32_DIS_HDRS) | $(O)
	$(CC) $(BINUTILS_CFLAGS) -fPIC -c $< -o $@

$(O)/bbe32_xtensa_isa.o: core/bbe32/binutils/xtensa-isa.c $(BBE32_DIS_HDRS) | $(O)
	$(CC) $(BINUTILS_CFLAGS) -fPIC -c $< -o $@

$(O)/bbe32_disasm.o: core/bbe32/bbe32_disasm.c $(BBE32_DIS_HDRS) | $(O)
	$(CC) $(CFLAGS) -Icore/bbe32/binutils -fPIC -c $< -o $@

$(O)/libbbe32_disasm.so: $(BBE32_DIS_OBJS) | $(O)
	$(CC) $(CFLAGS) -fPIC -shared $(BBE32_DIS_OBJS) -o $@
ifeq ($(UNAME_S),Darwin)
	ln -sf libbbe32_disasm.so $(O)/libbbe32_disasm.dylib
endif

$(O)/bbe32_core_%.o: core/bbe32/%.c $(BBE32_DIS_HDRS) | $(O)
	$(CC) $(CFLAGS) -Icore/bbe32/binutils -fPIC -c $< -o $@

$(O)/libbbe32.so: $(BBE32_DIS_OBJS) $(BBE32_OBJS) | $(O)
	$(CC) $(CFLAGS) -fPIC -shared $(BBE32_DIS_OBJS) $(BBE32_OBJS) -o $@ -lm
ifeq ($(UNAME_S),Darwin)
	ln -sf libbbe32.so $(O)/libbbe32.dylib
endif

$(O)/bbe32dis: tools/bbe32dis.c $(BBE32_DIS_OBJS) | $(O)
	$(CC) $(CFLAGS) $^ -o $@

$(O)/spt35_unit_test: tests/spt35_unit_test.c $(SPT35_OBJS) | $(O)
	$(CC) $(CFLAGS) $^ -o $@ -lm

$(O)/bbe32_unit_test: tests/bbe32_unit_test.c $(BBE32_DIS_OBJS) $(BBE32_OBJS) | $(O)
	$(CC) $(CFLAGS) $^ -o $@ -lm

spt35-c-test: $(O)/spt35_unit_test
	$(O)/spt35_unit_test

bbe32-c-test: $(O)/bbe32_unit_test
	$(O)/bbe32_unit_test

spt35-test: all spt35-c-test
	S32R_BUILD=$(abspath $(O)) $(PYTHON) tests/run_spt35_tests.py

bbe32-test: all bbe32-c-test
	S32R_BUILD=$(abspath $(O)) $(PYTHON) tests/run_bbe32_tests.py

cosim-test: all
	S32R_BUILD=$(abspath $(O)) $(PYTHON) tests/run_cosim_tests.py

# Self-contained unit, VM, disassembler, and co-simulation tests (no NXP SDK required)
test: spt35-test bbe32-test cosim-test

# Bring-Your-Own-SDK tests (NXP S32R41 RSDK SPT 5/5 0-bit golden + BBE32 LAL/Radar BB)
rsdk-test: all
	S32R_BUILD=$(abspath $(O)) $(PYTHON) tests/run_rsdk_tests.py

clean:
	rm -rf $(O)
