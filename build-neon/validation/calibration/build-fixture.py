#!/usr/bin/env python3
"""Build a temporary calibration executable from a completed NEON build without replacing its objects."""
import argparse
import hashlib
from pathlib import Path
import shlex
import shutil
import subprocess

def build(root, out):
    out.mkdir(exist_ok=False,parents=True)
    def transplant(source, target, marker, insertion):
        data=source.read_text()
        if data.count(marker)!=1:
            raise ValueError(f'Unexpected source layout in {source}')
        (out/target).write_text('#include "calibration_fixture.h"\n'+data.replace(marker,insertion+'\n'+marker))
    shutil.copyfile(Path(__file__).with_name('calibration_fixture.h'),out/'calibration_fixture.h')
    shutil.copyfile(root/'src/chefsi_double.cpp',out/'chefsi_double.cpp')
    transplant(root/'src/include/sdc_band_recheck.h','sdc_band_recheck.h','    int rank=0;',
               '    calibration::band(event,waves,repeated.data(),bands,n,selected);')
    transplant(root/'src/include/sdc_eigen_recheck.h','sdc_eigen_recheck.h','        const int observer=sched_getcpu();',
               """        if(round==2 && calibration::enabled(event)) {
            const std::string mode=calibration::mode();const auto index=calibration::number("XLSDFT_CAL_INDEX");
            auto alter=[&](auto& values) {values.at(index)=calibration::changed(values.at(index));};
            if(mode=="eigen-target-values")alter(result[2].w);
            if(mode=="eigen-target-cholesky")alter(result[2].s);
            if(mode=="eigen-target-vectors")alter(result[2].h);
            if(mode=="eigen-control-values")alter(result[1].w);
        }""")
    transplant(root/'src/sdc_witness.cpp','sdc_witness.cpp','    unsigned char digest',
               '    std::vector<T> calibration_values;\n    calibration::witness(t.sequence,values,n,calibration_values);')
    instructions=subprocess.check_output(['make','-n','-W','src/chefsi_double.cpp','-W','src/sdc_witness.cpp','xlsdft-recheck'],cwd=root,text=True)
    objects={'obj/chefsi_double-recheck.o':'chefsi_double.cpp','obj/sdc_witness.o':'sdc_witness.cpp'}
    built=set()
    for line in instructions.splitlines():
        if ' -o ' not in line: continue
        args=shlex.split(line)
        name=args[args.index('-o')+1]
        if name in objects:
            args[args.index('-c')+1]=str(out/objects[name])
            args[args.index('-o')+1]=str(out/Path(name).name)
            args=[a for a in args if not a.startswith('-fopt-info-vec-optimized=')]
            subprocess.run(args,cwd=root,check=True)
            built.add(name)
        elif name=='xlsdft-recheck':
            if built!=set(objects): raise RuntimeError('missing test objects')
            args[args.index('-o')+1]=str(out/'calibration-xlsdft')
            for i in range(len(args)):
                if args[i] in objects: args[i]=str(out/Path(args[i]).name)
            subprocess.run(args,cwd=root,check=True)
    exe=out/'calibration-xlsdft'
    print(hashlib.sha256(exe.read_bytes()).hexdigest(),exe)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    a=p.parse_args()
    build(a.root.resolve(),a.out.resolve())
