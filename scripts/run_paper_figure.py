"""Run selected paper scripts against a separate data tree in a fresh directory."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys

def main():
    root=Path(__file__).resolve().parents[1]/'paper_postprocess'
    entries=json.loads((root/'figure_entries.json').read_text())
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true');p.add_argument('--figure',choices=list(entries))
    p.add_argument('--data-root',type=Path);p.add_argument('--output-root',type=Path)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    if a.list:
        for k,v in entries.items():print(k,v)
        return
    if not a.figure or not a.data_root or not a.output_root:p.error('Need --figure, --data-root and --output-root')
    if not a.data_root.is_dir():p.error('Data root does not exist')
    if a.output_root.exists():p.error('Output directory already exists; choose a fresh location')
    print('Entry:',entries[a.figure]);print('Input tree:',a.data_root.resolve());print('Work tree:',a.output_root.resolve())
    if not a.execute:
        print('Add --execute to materialize the source/data tree and run the script.');return
    # Metadata lookup expects the original relative layout. Copy shareable input
    # data into a separate work tree; never run against original research data.
    shutil.copytree(a.data_root,a.output_root)
    shutil.copytree(root,a.output_root,dirs_exist_ok=True)
    entry=a.output_root/entries[a.figure]
    subprocess.run([sys.executable,str(entry.resolve())],cwd=a.output_root.resolve(),check=True)

if __name__=='__main__':main()
