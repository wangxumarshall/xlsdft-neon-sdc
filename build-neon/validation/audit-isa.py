"""Inspect decoded code in the application and its dynamically linked numerical libraries."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--program",type=Path,default=root/"xlsdft")
exe = parser.parse_args().program.resolve()
ldd = subprocess.check_output(["ldd", str(exe)], text=True)
if "not found" in ldd:
    raise SystemExit(ldd)
paths = [exe] + [Path(path) for path in re.findall(r"lib(?:lapacke?|fftw3f?)\.so[^ ]* => (\S+)", ldd)]
line = re.compile(r"^\s*[\da-f]+:\s+([\da-f]{8})\s+(\S+)\s*(.*)$")
sme = re.compile(r"\b(?:smstart|smstop|rdsvl|addsvl|addspl|zero\s+\{za|[zp]\d+[./]|za\d*[hv]?[.\[])")
for path in paths:
    with subprocess.Popen(["objdump","-d",str(path)],stdout=subprocess.PIPE,text=True) as p:
        count = 0
        for instruction in p.stdout:
            match = line.match(instruction)
            if not match or match[2] in (".word",".byte",".short",".xword"): continue
            count += 1
            # SVE occupies major opcode group 0010 (A64 bits 28:25).
            if ((int(match[1],16) >> 25) & 15) == 2 or sme.search(match[2] + " " + match[3]):
                raise SystemExit(f"{path}: {instruction.strip()}")
        if p.wait() or not count: raise SystemExit(f"Disassembly failed for {path}")
    print(f"{path.name} sha256={hashlib.sha256(path.read_bytes()).hexdigest()} instructions={count} SVE/SME_matches=0")
