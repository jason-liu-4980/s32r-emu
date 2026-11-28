// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 kojimako.
// Check the saved listing against the BBE32 IR.
// @category BBE32
// @menupath BBE32.Verify listing

import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.CodeUnit;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Instruction;

import java.io.BufferedReader;
import java.nio.file.Files;
import java.nio.file.Path;

public class BBE32Verify extends GhidraScript {
    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        Path path = args.length > 0 ? Path.of(args[0]) : askFile("BBE32 listing TSV", "Verify").toPath();
        if (args.length > 2 || (args.length == 2 && !args[1].equals("require-entries"))) {
            throw new IllegalArgumentException("Usage: BBE32Verify.java TSV [require-entries]");
        }
        boolean requireEntries = args.length == 2;
        int rows = 0;
        int bad = 0;
        int entryRows = 0;
        int nativeEntries = 0;
        try (BufferedReader reader = Files.newBufferedReader(path)) {
            String line;
            while ((line = reader.readLine()) != null) {
                monitor.checkCancelled();
                String[] fields = line.split("\t", -1);
                Address address = toAddr(Long.parseLong(fields[0], 16));
                int size = Integer.parseInt(fields[1]);
                CodeUnit unit = currentProgram.getListing().getCodeUnitAt(address);
                int length = unit == null ? -1 : unit.getLength();
                boolean opaque = !fields[2].equals("insn") || fields[3].startsWith("bbe_")
                    || fields[3].startsWith("bbx_");
                boolean entry = requireEntries && fields[2].equals("insn") && fields[3].equals("entry");
                boolean nativeEntry = entry && unit instanceof Instruction insn
                    && insn.getMnemonicString().equalsIgnoreCase("entry") && length == size;
                if (entry) {
                    entryRows++;
                    if (nativeEntry) {
                        nativeEntries++;
                    }
                }
                rows++;
                if (length != size || (opaque && !(unit instanceof Data data && data.isDefined()))
                        || (entry && !nativeEntry)) {
                    bad++;
                    if (bad <= 10) {
                        println("MISMATCH " + address + " expected " + (entry ? "native entry" : fields[2])
                            + " size=" + size
                            + " got size=" + length + " item=" + unit);
                    }
                }
            }
        }
        if (requireEntries) {
            println("BBE32 entries: rows=" + entryRows + " native=" + nativeEntries);
            if (entryRows == 0) {
                throw new IllegalStateException("BBE32 listing has no entry rows");
            }
        }
        println("BBE32 verify: rows=" + rows + " ok=" + (rows - bad) + " bad=" + bad);
        if (rows == 0 || bad != 0) {
            throw new IllegalStateException("BBE32 listing verification failed");
        }
    }
}
