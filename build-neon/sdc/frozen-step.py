#!/usr/bin/env python3
"""Replay the first local eigensystem on every MPI rank from a saved XLSDFT density."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import time

def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()

def stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return proc.wait()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    return proc.returncode

def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    p.add_argument('--case', type=Path, required=True, help='directory containing Si.inpt, Si.ion and Si.psp8')
    p.add_argument('--density', type=Path, required=True, help='DENSITY_OUT directory from the same grid and MPI decomposition')
    p.add_argument('--threads', required=True, help='OpenMP workers per rank or all')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--timeout', type=int, default=900)
    p.add_argument('--program', type=Path, default=root/'xlsdft')
    a = p.parse_args()
    case, density, out, exe = (path.resolve() for path in (a.case,a.density,a.out,a.program))
    if a.timeout < 1 or (a.threads != 'all' and (not a.threads.isdecimal() or int(a.threads) < 1)):
        p.error('invalid time or thread count')
    source = (case/'Si.inpt').read_text()
    def field(key):
        match = re.search(r'^\s*'+key+r':\s*([^#\n]+)', source, re.M)
        if match is None: p.error('missing input field '+key)
        return tuple(map(int,match[1].split()))
    teams, grid = field('XLSDFT_NCOMMS'),field('FD_GRID')
    nranks, nstates = math.prod(teams),field('XLSDFT_NSTATES')[0]
    if len(teams)!=3 or len(grid)!=3 or min(*teams,*grid,nstates)<1: p.error('invalid rank or grid dimensions')
    parts = sorted(density.glob('comm_k_*/comm_j_*/comm_i_*/density.bin'))
    names = {str(f.relative_to(density)) for f in parts}
    expected = {f'comm_k_{k}/comm_j_{j}/comm_i_{i}/density.bin' for k in range(teams[2]) for j in range(teams[1]) for i in range(teams[0])}
    if names!=expected or sum(f.stat().st_size for f in parts)!=8*math.prod(grid): p.error('incomplete double-precision restart grid')
    if any(f.stat().st_size==0 or f.stat().st_size%8 for f in parts):p.error('invalid restart tile length')
    if all(g%t==0 for g,t in zip(grid,teams)) and any(f.stat().st_size!=8*math.prod(grid)//nranks for f in parts):p.error('unequal tiles on equally divided grid')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('Si.ion','Si.psp8'):
        shutil.copyfile(case/name,out/name)
    config = re.sub(r'^\s*READ_DENSITY:.*$', '', source, flags=re.M)
    (out/'Si.inpt').write_text(config.rstrip()+'\nREAD_DENSITY: 1\n')
    (out/'DENSITY_IN').symlink_to(density,target_is_directory=True)
    input_hashes = {f.name:digest(f) for f in out.glob('Si.*')}
    density_hashes = {str(f.relative_to(density)):digest(f) for f in parts}
    env = dict(os.environ,XLSDFT_SDC_TRACE=str(out),XLSDFT_SDC_DUMP='1')
    cmd = [str(root/'run-neon'),'--threads',a.threads,'--program',str(exe),'Si']
    plan = dict(command=cmd,input_sha256=input_hashes,source_case=str(case),source_density=str(density),
                density_sha256=density_hashes,program_sha256=digest(exe),ranks=nranks,nstates=nstates,
                stop_after='all ranks wrote first filtered-wave and eigenspectrum records and the spectrum snapshots',timeout=a.timeout)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    files = [out/f'rank{r}-1.bin' for r in range(nranks)]
    start = time.monotonic()
    reason = 'timeout'
    before = ''
    def interrupted(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    with (out/'run.log').open('w') as log:
        proc = subprocess.Popen(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                start_new_session=True,env=env)
        try:
            while time.monotonic()-start < a.timeout:
                if proc.poll() is not None:
                    reason = 'application_exited'
                    break
                if all(f.exists() and f.stat().st_size==8*nstates for f in files):
                    reason = 'observation_complete'
                    break
                time.sleep(0.25)
        finally:
            before = (out/'run.log').read_text(errors='replace')
            rc = stop(proc)
    binds = {int(r):list(map(int,cpus.split(','))) for r,cpus in re.findall(r'^rank=(\d+) node\d+ threads=\d+ cpus=([\d,]+)$',before,re.M)}
    raw_potential = re.search(r'POISSON_SOLVER DEBUG: electrostatic_potential, proc 0, x\[0-4\]: ([^\n]+)', before)
    potential = [float(v) for v in re.findall(r'[-+]?\d+\.\d+(?:[eE][-+]?\d+)?',raw_potential[1])] if raw_potential else []
    problems = []
    if reason not in ('observation_complete','application_exited') or (reason=='application_exited' and rc!=0):problems.append(reason)
    if 'READ_DENSITY: 1' not in before.splitlines() or 'Error: cannot open file' in before:problems.append('restart not accepted')
    if len(potential)!=5 or not all(map(math.isfinite,potential)):problems.append('potential')
    if len(binds)!=nranks or (a.threads!='all' and any(len(v)!=int(a.threads) for v in binds.values())):problems.append('binding')
    if re.search(r'MPI_ABORT was invoked|Segmentation fault|bad_alloc|Received signal',before,re.I):problems.append('signal before cutoff')
    ranks = {}
    for r,f in enumerate(files):
        try:
            lines = (out/f'rank{r}.tsv').read_text().splitlines()[:2]
            wave,eigen = [line.split('\t') for line in lines]
            if len(wave)!=7 or len(eigen)!=7 or wave[:3]!=['0','filtered-waves','8'] or eigen[:4]!=['1','eigenvalues','8',str(nstates)]:
                raise ValueError('checkpoint order or precision')
            if int(wave[3])<=0 or not re.fullmatch('[0-9a-f]{64}',wave[6]):raise ValueError('wave schema')
            if any(v[5]!='0' or int(v[4]) not in binds[r] for v in (wave,eigen)):raise ValueError('affinity or nonfinite count')
            values=struct.unpack('<'+'d'*nstates,f.read_bytes())
            if not all(map(math.isfinite,values)) or digest(f)!=eigen[6]:raise ValueError('snapshot')
            ranks[r]=dict(wave_sha256=wave[6],wave_length=int(wave[3]),eigen_sha256=eigen[6],cpu=int(eigen[4]))
        except (ValueError,KeyError,OSError,struct.error) as exc:problems.append(f'rank {r}: {exc}')
    result=dict(valid=not problems,reason=reason,controlled_stop=reason=='observation_complete',
                launcher_returncode=rc,seconds=round(time.monotonic()-start,3),bindings=binds,
                potential=potential,ranks=ranks,problems=problems)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(valid=result['valid'],reason=reason,ranks=len(ranks),problems=problems)),flush=True)
    return int(bool(problems))
if __name__=='__main__':
    raise SystemExit(main())
