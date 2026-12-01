#!/usr/bin/env python3
"""Extract measured per-site displacements from the supplied 5120-Si supercell."""
import hashlib,itertools,json,math,re,shutil
from pathlib import Path

base=Path(__file__).resolve().parent
root=base.parent
original=root.parent/'0903-NUMA3-report-materials'
ion=original/'Si.ion'
unit=10.287105848
topology=(10,8,8)
basis=[(0,0,0),(0,.5,.5),(.5,0,.5),(.5,.5,0),(.25,.25,.25),(.25,.75,.75),(.75,.25,.75),(.75,.75,.25)]
points=[tuple(map(float,row.split())) for row in ion.read_text().split('COORD:')[1].splitlines() if row.strip()]
assert len(points)==5120 and all(len(p)==3 for p in points)
site={}
for atom,point in enumerate(points,1):
    fractional=[q/unit for q in point]
    choices=[]
    for sub,b in enumerate(basis):
        cell=tuple(round(x-offset) for x,offset in zip(fractional,b))
        delta=tuple((x-offset-c)*unit for x,offset,c in zip(fractional,b,cell))
        choices.append((sum(d*d for d in delta),tuple(c%size for c,size in zip(cell,topology)),sub,delta))
    norm,cell,sub,delta=min(choices)
    key=(cell,sub)
    if key in site:raise ValueError(f'ambiguous reference site {key}')
    site[key]=(atom,delta,norm)
if len(site)!=5120:raise ValueError('incomplete site assignment')
largest=max(site,key=lambda k:site[k][2])
origin=largest[0]
for name,shape,template in [('case-displaced',(1,1,1),base/'case'),('board-displaced',(4,2,2),base/'fullboard101'),
                            ('case640-displaced',(2,2,1),base/'case640-mpi4')]:
    directory=base/name;directory.mkdir(exist_ok=True)
    records=[]; lines=[]
    for c in itertools.product(*(range(n) for n in shape)):
        cell=tuple((x+start)%n for x,start,n in zip(c,origin,topology))
        for sub,b in enumerate(basis):
            atom,delta,_=site[(cell,sub)]
            xyz=[((x+offset)*unit+d)%(dim*unit) for x,offset,d,dim in zip(c,b,delta,shape)]
            lines.append(' '.join(f'{value:.10f}' for value in xyz));records.append(atom)
    text='ATOM_TYPE: Si\nN_TYPE_ATOM: '+str(len(lines))+'\nPSEUDO_POT: ./Si.psp8\nCOORD:\n'+'\n'.join(lines)+'\n'
    (directory/'Si.ion').write_text(text)
    s=(template/'Si.inpt').read_text()
    if name=='case-displaced':
        s=re.sub(r'(?m)^PRINT_FORCES:.*','PRINT_FORCES: 1',s)
    if name=='case640-displaced':
        s=re.sub(r'(?m)^MAXIT_SCF:.*','MAXIT_SCF: 3',s)
        s=re.sub(r'(?m)^RHO_TRIGGER:.*','RHO_TRIGGER: 4',s)
    (directory/'Si.inpt').write_text(s)
    if name=='case640-displaced':
        psp=directory/'Si.psp8'
        if not psp.exists(): psp.symlink_to('../case/Si.psp8')
        if psp.read_bytes()!=(base/'case/Si.psp8').read_bytes(): raise ValueError('unexpected silicon pseudopotential')
    else:
        shutil.copyfile(base/'case/Si.psp8',directory/'Si.psp8')
    meta=dict(source_ion_sha256=hashlib.sha256(ion.read_bytes()).hexdigest(),source_atoms=len(points),
              reference_site=origin,source_indices_1based=records,repeat_cells=shape,
              maximum_displacement_bohr=math.sqrt(site[largest][2]))
    (directory/'geometry.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(name,len(lines),origin,meta['maximum_displacement_bohr'])

