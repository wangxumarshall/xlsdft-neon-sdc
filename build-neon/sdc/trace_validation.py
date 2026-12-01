"""Validate the one-rank XLSDFT trace against the independent application log."""
import re
def trace_issue(rows, log, expected_cpu):
    if not rows:
        return 'missing numerical trace'
    expected=[]
    pattern=r'CheFSI: niter = (\d+), Eigenvectors: nband = (\d+) in \d+, grids = (\d+)|^iteration: \d+, scf error ='
    for match in re.finditer(pattern,log,re.M):
        if match[1] is None:
            expected.append(('density',None))
        else:
            repeat,bands,waves=map(int,match.groups())
            expected.extend([('filtered-waves',waves),('eigenvalues',bands)]*repeat)
    if len(rows)!=len(expected):
        return f'trace has {len(rows)} rows, numerical log specifies {len(expected)}'
    for i,(row,(label,length)) in enumerate(zip(rows,expected)):
        if len(row)!=7 or not re.fullmatch(r'[0-9a-f]{64}',row[6]):
            return f'malformed trace at event {i}'
        try:
            order,width,count,cpu,nonfinite=map(int,(row[0],row[2],row[3],row[4],row[5]))
        except ValueError:
            return f'invalid integer at event {i}'
        if order!=i or row[1]!=label or width not in (4,8) or count<=0 or (length is not None and length!=count):
            return f'inconsistent event {i}'
        if nonfinite<0 or nonfinite>count or cpu!=expected_cpu:
            return f'invalid nonfinite count or CPU at event {i}'
    return None

def band_trace_issue(rows, numeric_rows, workers):
    """Validate one full team of sampled bands for every numeric filter checkpoint."""
    if workers<1 or not numeric_rows or not rows:
        return 'missing workers or numerical evidence'
    offset=0
    event=0
    for i,record in enumerate(numeric_rows):
        if len(record)!=7: return 'malformed numeric event'
        if record[1]!='filtered-waves': continue
        if i+1>=len(numeric_rows) or len(numeric_rows[i+1])!=7 or numeric_rows[i+1][1]!='eigenvalues':
            return 'missing eigenvalue checkpoint after filter'
        try:
            bands=int(numeric_rows[i+1][3]);n=int(record[3]);width=int(record[2])
        except ValueError:return 'malformed filter dimensions'
        if bands<1 or n%bands or width not in (4,8):return 'inconsistent filter dimensions'
        team=min(workers,bands)
        q,extra=divmod(bands,team)
        for slot in range(team):
            if offset>=len(rows):return f'missing band at filter {event}'
            row=rows[offset];offset+=1
            if len(row)<9:return 'truncated band row'
            chunk=(slot+1)%team
            band=chunk*q+min(chunk,extra)+event%(q+(chunk<extra))
            try:
                identity,selected,first,start2,second,end2,size,itemsize=map(int,row[:8])
            except ValueError:return 'malformed band coordinates'
            if (identity,selected,size,itemsize)!=(event,band,n//bands,width):
                return f'inconsistent band coordinates at filter {event}'
            if row[8] in ('CROSS_CPU_MATCH','SAME_CPU_MATCH'):
                if first<0 or second<0 or first!=start2 or second!=end2 or (first==second)!=(row[8]=='SAME_CPU_MATCH'):
                    return 'inconsistent CPU placement'
        event+=1
    if not event or offset!=len(rows):return 'unexpected band trace length'
    return None

def compare_valid(record,signature,reference,reference_energy):
    """Compare complete single-core runs after the independent controls have passed."""
    if record['status']!='VALID':return
    import itertools
    different=next((i for i,(x,y) in enumerate(itertools.zip_longest(reference,signature)) if x!=y),None)
    record['first_different_event']=different
    if different is not None:
        record.update(status='MISMATCH',expected=reference[different] if different<len(reference) else None,
                      observed=signature[different] if different<len(signature) else None)
    elif record['Etot']!=reference_energy:
        record.update(status='ENERGY_MISMATCH',expected_energy=reference_energy,observed_energy=record['Etot'])
    else:record['status']='MATCH'
