#!/usr/bin/env python3
"""Summarize completed replay records and independently compare printed SCF energies and Cartesian forces."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path)
args = parser.parse_args()
directory = args.directory
environment = json.loads((directory/'environment.json').read_text())
summary = json.loads((directory/'summary.json').read_text())
records = summary['trials']
valid = [r for r in records if r['status'] in ('MATCH', 'MISMATCH')]
numbers = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?'
row_re = re.compile(r'\s*('+numbers+r')\s+('+numbers+r')\s+('+numbers+r')\s*')
def read_input(path):
    if path.exists():
        return path.read_text()
    # Archived chroot evidence can contain absolute links rooted at /work.
    if path.is_symlink():
        import os
        target = Path(os.readlink(path))
        if target.parts[:2] == ('/', 'work'):
            return (directory.parent.parent / Path(*target.parts[2:])).read_text()
    raise FileNotFoundError(path)

force_hashes = Counter()
bad_force = []
for record in valid:
    trial = directory/record['label']
    config = read_input(trial/'Si.inpt')
    if not re.search(r'(?mi)^\s*PRINT_FORCES:\s*1\b', config):
        continue
    ion = read_input(trial/'Si.ion')
    n_atoms = sum(map(int,re.findall(r'(?mi)^\s*N_TYPE_ATOM:\s*(\d+)', ion)))
    output = (trial/'run.log').read_text(errors='replace').rsplit('Cartesian force =',1)
    rows = output[-1].strip().splitlines()[:n_atoms] if len(output)==2 else []
    matches = [row_re.fullmatch(row) for row in rows]
    if not n_atoms or len(rows)!=n_atoms or not all(matches):
        bad_force.append(record['label'])
        continue
    values = [float(x) for match in matches for x in match.groups()]
    if not all(map(math.isfinite, values)):
        bad_force.append(record['label'])
        continue
    binary = struct.pack('<'+'d'*len(values),*values)
    force_hashes[hashlib.sha256(binary).hexdigest()] += 1
report = dict(campaign=directory.name, kernel=environment['uname']['release'],
              online=environment['online'], binary=environment['binary_sha256'],
              inputs=environment['inputs'], counts=summary['counts'],
              valid_cores=len({r['cpu'] for r in valid}), controls=environment['controls'],
              targets={str(c):dict(Counter(r['status'] for r in records if r['cpu']==c))
                       for c in environment['targets']}, event_counts=sorted({r['events'] for r in valid}),
              trace_hashes=dict(Counter(r['trace_sha256'] for r in valid)),
              total_energies=dict(Counter(str(r['Etot']) for r in valid)),
              final_residuals=sorted({r['scf_error'] for r in valid}),
              printed_force_hashes=dict(force_hashes), invalid_force_outputs=bad_force,
              exceptions=[{'label':r['label'],'cpu':r['cpu'],'status':r['status'],'rc':r['rc'],
                           'event':r.get('first_different_event')} for r in records if r['status']!='MATCH'],
              edac_before=environment['edac_before'], edac_after=summary['edac_after'])
print(json.dumps(report, indent=2))

