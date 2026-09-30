"""Check the packaged files and exported checkpoint hashes without a GPU."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 manifest=json.loads((ROOT/'PACKAGE_MANIFEST.json').read_text())
 for row in manifest:
  p=ROOT/row['file']
  if not p.is_file() or sha(p)!=row['sha256']:raise RuntimeError(f'Missing/modified: {p}')
 print(f'PASS: {len(manifest)} packaged files verified.')
if __name__=='__main__':main()
