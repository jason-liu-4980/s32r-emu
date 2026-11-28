// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.
// Import NXP BBE32 listing text and exact-length opaque items.
// @category BBE32
// @menupath BBE32.Import IR

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.data.ArrayDataType;
import ghidra.program.model.data.ByteDataType;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.Listing;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;

import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;

public class BBE32ImportIR extends GhidraScript {
    private record Row(Address address, int size, String kind, String mnemonic, String text) {
        boolean isOpaque() {
            return !kind.equals("insn") || mnemonic.startsWith("bbe_") || mnemonic.startsWith("bbx_");
        }

        Address end() {
            return address.add(size - 1);
        }
    }

    private List<Row> readRows(Path path) throws Exception {
        Memory memory = currentProgram.getMemory();
        List<Row> rows = new ArrayList<>();
        Address previousEnd = null;
        try (BufferedReader reader = Files.newBufferedReader(path)) {
            String line;
            while ((line = reader.readLine()) != null) {
                monitor.checkCancelled();
                String[] fields = line.split("\t", -1);
                if (fields.length < 6 || fields.length > 7) {
                    throw new IllegalArgumentException("Invalid TSV row " + (rows.size() + 1));
                }
                Row row = new Row(toAddr(Long.parseLong(fields[0], 16)),
                    Integer.parseInt(fields[1]), fields[2], fields[3], fields[5]);
                if (row.size() < 1 || (previousEnd != null && previousEnd.compareTo(row.address()) >= 0)) {
                    throw new IllegalArgumentException("Invalid or overlapping row at " + row.address());
                }
                MemoryBlock block = memory.getBlock(row.address());
                if (block == null || !block.isInitialized() || !block.contains(row.end())) {
                    throw new IllegalArgumentException("IR row outside initialized memory at " + row.address());
                }
                if (fields.length == 7) {
                    byte[] expected = HexFormat.of().parseHex(fields[6]);
                    byte[] actual = new byte[row.size()];
                    if (memory.getBytes(row.address(), actual) != actual.length || !Arrays.equals(actual, expected)) {
                        throw new IllegalArgumentException("IR bytes differ at " + row.address());
                    }
                }
                rows.add(row);
                previousEnd = row.end();
            }
        }
        if (rows.isEmpty()) {
            throw new IllegalArgumentException("Empty IR: " + path);
        }
        return rows;
    }

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        Path path = args.length > 0 ? Path.of(args[0]) : askFile("BBE32 listing TSV", "Import").toPath();
        List<Row> rows = readRows(path);
        Listing listing = currentProgram.getListing();
        int transaction = currentProgram.startTransaction("BBE32 IR import");
        boolean committed = false;
        int opaque = 0;
        try {
            for (Row row : rows) {
                monitor.checkCancelled();
                Address address = row.address();
                Instruction insn = listing.getInstructionAt(address);
                if (!row.isOpaque() && (insn == null || insn.getLength() != row.size())) {
                    disassemble(address);
                    insn = listing.getInstructionAt(address);
                }
                if (row.isOpaque() || insn == null || insn.getLength() != row.size()) {
                    Data data = listing.getDefinedDataAt(address);
                    if (data == null || data.getLength() != row.size()) {
                        clearListing(address, row.end());
                        createData(address, new ArrayDataType(ByteDataType.dataType, row.size(), 1));
                    }
                    opaque++;
                }
                setEOLComment(address, "BBE32: " + row.text());
                if (row.kind().equals("bundle")) {
                    createBookmark(address, "BBE32-BUNDLE", row.text());
                } else if (row.mnemonic().equals("entry")) {
                    createBookmark(address, "BBE32-ENTRY", row.text());
                }
            }
            committed = true;
        } finally {
            currentProgram.endTransaction(transaction, committed);
        }
        println("BBE32 import: sites=" + rows.size() + " opaque=" + opaque);
    }
}
