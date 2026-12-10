"""Review a Git-aware file list and optionally export a clean source tree.

Does not initialize Git in the source tree, stage files, commit, or upload.
Applies this directory's .gitignore using a disposable Git index with the
source tree as work-tree. Existing tracked-file state is deliberately ignored:
the export is a complete snapshot of the non-ignored files, not a Git diff.
"""
from pathlib import Path
import argparse,subprocess,tempfile,json,hashlib,re,shutil,os

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path)
    p.add_argument('--report',type=Path);a=p.parse_args();root=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='hamgnngw-index-') as tmp:
        subprocess.run(['git','init','-q',tmp],check=True)
        base=['git','--git-dir='+str(Path(tmp)/'.git'),'--work-tree='+str(root)]
        files=subprocess.check_output(base+['ls-files','--others','--exclude-standard','-z'],cwd=root).decode().split('\0')
    files=sorted(x for x in files if x)
    if a.output:
        dest=a.output.resolve()
        if dest==root or root in dest.parents:
            p.error('Export outside the source directory to avoid including its own output')
    if a.report:
        reportpath=a.report.resolve()
        files=[x for x in files if (root/x).resolve()!=reportpath]
    problems=[];records=[]
    secret=re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')
    for name in files:
        f=root/name;size=f.stat().st_size
        if f.is_symlink():
            problems.append({'file':name,'reason':'symlink requires explicit review'})
            continue
        if size>50*1024*1024:problems.append({'file':name,'reason':'larger than 50 MiB'})
        if re.search(r'(^|/)(real_tot|imag_tot)(/|$)|(^|/)species_defaults(/|$)|\.ckpt$|(^|/)graph_data[^/]*\.npz$',name):
            problems.append({'file':name,'reason':'excluded research data or software asset'})
        content=f.read_bytes()
        if secret.search(content):problems.append({'file':name,'reason':'possible credential; value withheld'})
        records.append({'path':name,'bytes':size,'sha256':hashlib.sha256(content).hexdigest()})
    report={'status':'PASS' if not problems else 'FAIL','file_count':len(records),'total_bytes':sum(x['bytes'] for x in records),'problems':problems,'files':records}
    if a.report:a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
    if problems:raise SystemExit(1)
    if a.output:
        if a.output.exists():p.error('Export output already exists')
        for r in records:
            dest=a.output/r['path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/r['path'],dest)
        (a.output/'RELEASE_MANIFEST.json').write_text(json.dumps(report,indent=2)+'\n')
        print('EXPORTED',a.output)

if __name__=='__main__':main()
