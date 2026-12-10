"""Create a structure-grouped split for a trusted converted graph NPZ.

NPZ graph dictionaries contain Python objects: load only trusted archives.
Sample ordering is preserved exactly; indices refer to this archive only.
"""
from pathlib import Path
import argparse,hashlib,json,re
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('graph',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--train',type=float,default=.8)
    p.add_argument('--validation',type=float,default=.1);a=p.parse_args()
    if a.output.exists():p.error('Output already exists')
    if not (0<a.train<1 and 0<a.validation<1 and a.train+a.validation<1):p.error('Invalid ratios')
    with np.load(a.graph,allow_pickle=True) as z:graphs=z['graph'].item()
    groups={}
    for i,key in enumerate(graphs):
        match=re.fullmatch(r'(-?\d+)_freq_(-?\d+)',str(key))
        if not match:p.error('Need STRUCTURE_freq_INDEX sample keys; cannot infer '+str(key))
        groups.setdefault(int(match[1]),[]).append(i)
    ids=np.asarray(sorted(groups));np.random.RandomState(a.seed).shuffle(ids)
    n=len(ids);nt=round(a.train*n);nv=round(a.validation*n)
    if min(nt,nv,n-nt-nv)<=0:p.error('Too few structures for three nonempty partitions')
    parts={'train':ids[:nt],'val':ids[nt:nt+nv],'test':ids[nt+nv:]}
    result={name+'_idx':np.asarray([i for sid in members for i in groups[sid]],dtype=np.int64) for name,members in parts.items()}
    joined=np.concatenate(list(result.values()));assert len(set(joined.tolist()))==len(graphs)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:np.savez(f,**result)
    report={'seed':a.seed,'graph_sha256':hashlib.sha256(a.graph.read_bytes()).hexdigest(),
       'sample_key_order_sha256':hashlib.sha256(json.dumps([str(k) for k in graphs]).encode()).hexdigest(),
       'structure_ids':{k:v.tolist() for k,v in parts.items()},'graph_counts':{k:len(v) for k,v in result.items()}}
    a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
