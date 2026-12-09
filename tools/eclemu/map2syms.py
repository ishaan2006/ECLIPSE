#!/usr/bin/env python3
"""Make an eclemu symbol file from a CE toolchain build.

Usage: map2syms.py bin/ECLCHAT.map [bin/ECLCHAT.obj] > ECLCHAT.syms

The linker map lists every function section (.text.<name> addr size), including
static functions that `nm` does not show after LTO. If the .obj is given (and a
z80-none-elf-nm is on PATH or next to cedev), ROM libcall entry points (absolute
symbols like _memcpy, __lmulu) are added so OS-side time is labelled too.
"""
import os
import re
import shutil
import subprocess
import sys


def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        mp = f.read().splitlines()
    syms = {}
    data = {}
    pending = None
    for line in mp:
        m = re.match(r"^\s*\.(text|bss|data|rodata)\.(\S+)\s*(0x[0-9a-fA-F]+)?\s*(0x[0-9a-fA-F]+)?", line)
        if m:
            kind = "T" if m.group(1) == "text" else "D"
            name = m.group(2)
            if m.group(3):
                if kind == "T":
                    syms[int(m.group(3), 16)] = name
                else:
                    data[name] = (int(m.group(3), 16), int(m.group(4), 16) if m.group(4) else 0)
                pending = None
            else:
                pending = (kind, name)
            continue
        if pending:
            m2 = re.match(r"^\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+\S", line)
            if m2:
                if pending[0] == "T":
                    syms[int(m2.group(1), 16)] = pending[1]
                else:
                    data[pending[1]] = (int(m2.group(1), 16), int(m2.group(2), 16))
            pending = None
        # plain global labels inside .text (e.g. crt0 entry points)
        m3 = re.match(r"^\s+(0x00d[0-9a-fA-F]{5})\s+(_\S+)\s*$", line)
        if m3:
            a = int(m3.group(1), 16)
            if a >= 0xD1A87F:  # program code is loaded at usermem; lower = BSS
                syms.setdefault(a, m3.group(2))

    if len(sys.argv) > 2:
        nm = shutil.which("z80-none-elf-nm") or shutil.which("ez80-none-elf-nm")
        if not nm:
            cedev = shutil.which("cedev-config")
            if cedev:
                cand = os.path.join(os.path.dirname(cedev), "..", "binutils", "bin", "z80-none-elf-nm")
                if os.path.exists(cand):
                    nm = cand
        if nm:
            out = subprocess.run([nm, "-n", sys.argv[2]], check=False, capture_output=True, text=True).stdout
            for line in out.splitlines():
                p = line.split()
                if len(p) == 3 and p[1] in ("A", "T", "t") and p[2].startswith("_"):
                    a = int(p[0], 16)
                    if 0 < a < 0x400000 or 0xD00000 <= a < 0xE00000:
                        syms.setdefault(a, p[2])
        else:
            print("map2syms: nm not found, ROM libcalls will be unnamed", file=sys.stderr)

    for a in sorted(syms):
        kind = "T" if a >= 0xD00000 else "A"
        print(f"{a:08x} {kind} {syms[a]}")
    for name, (a, size) in sorted(data.items(), key=lambda kv: kv[1][0]):
        print(f"{a:08x} D {name} {size}")

if __name__ == "__main__":
    main()
