#!/usr/bin/env python3
"""Replay the schema check on real archived trials and on isolated trace copies with known defects."""
import argparse,collections,json
from pathlib import Path
import sys
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
p.add_argument('--band-trial',type=Path,help='optional four-thread calibration or clean pilot directory')
p.add_argument('--out',required=True,type=Path)
p.add_argument('campaigns',nargs='+',type=Path)
a=p.parse_args()
sys.path.insert(0,str(a.root.resolve()/'sdc'))
from trace_validation import trace_issue,compare_valid,band_trace_issue
counts=collections.Counter();failures=[];example=None
for campaign in a.campaigns:
    for record in json.loads((campaign/'summary.json').read_text())['trials']:
        trial=campaign/record['label'];cpu=record['cpu']
        if record['status']!='MATCH': continue
        rows=[l.split('\t') for l in (trial/'rank0.tsv').read_text().splitlines()]
        log=(trial/'run.log').read_text(errors='replace')
        issue=trace_issue(rows,log,cpu)
        counts['rejected' if issue else 'accepted']+=1
        if issue:failures.append([str(trial),issue])
        elif example is None:example=(rows,log,cpu)
if not example:raise SystemExit('No validated reference trial')
rows,log,cpu=example
def replace(pos,column,value):
    copy=[r.copy() for r in rows]
    copy[pos][column]=value
    return copy
variants={'truncate_last':rows[:-1],'drop_middle':rows[:10]+rows[11:],
          'duplicate':rows[:2]+[rows[1]]+rows[2:],'stage':replace(0,1,'eigenvalues'),
          'length':replace(0,3,'7'),'digest':replace(2,6,'not-a-sha'),
          'wrong_cpu':replace(1,4,str(cpu+1)),'bad_number':replace(4,5,'broken')}
mutations={k:trace_issue(v,log,cpu) for k,v in variants.items()}
summary_stage={}
for metadata,value,expected in [('same',-12.0,'MATCH'),('energy-only',-12.000000000001,'ENERGY_MISMATCH'),('timeout',-12.0,'INCOMPLETE')]:
    rec={'status':'INCOMPLETE' if metadata=='timeout' else 'VALID','Etot':value}
    compare_valid(rec,rows,rows,-12.0)
    summary_stage[metadata]=rec['status']==expected
band_checks={}
if a.band_trial:
    band=[r.split('\t') for r in (a.band_trial/'rank0-bands.tsv').read_text().splitlines()]
    num=[r.split('\t') for r in (a.band_trial/'rank0.tsv').read_text().splitlines()]
    band_checks['clean']=band_trace_issue(band,num,4) is None
    for key,fields in [('truncated',band[:4]),('duplicate',band+[band[-1]]),('wrong_band',[[r[0],'31',*r[2:]] if i==0 else r for i,r in enumerate(band)]),
                       ('bad_affinity',[[*r[:3],'-1',*r[4:]] if i==0 else r for i,r in enumerate(band)])]:
        band_checks[key]=band_trace_issue(fields,num,4) is not None
result=dict(energy_controls=summary_stage,band_checks=band_checks,complete=dict(counts),unexpected=failures,malformed=mutations,valid=not failures and all(mutations.values()) and all(summary_stage.values()) and all(band_checks.values()))
a.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result));raise SystemExit(0 if result['valid'] else 1)
