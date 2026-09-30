"""Fetch pinned VVenC/VVdeC sources and build locally; needs git, CMake, C++ compiler."""
import argparse,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=4);a=p.parse_args()
 commits=json.loads((ROOT/'docs/third_party_commits.json').read_text())
 for name in ['vvenc','vvdec']:
  dest=ROOT/'third_party'/name
  if dest.exists():raise FileExistsError(f'{dest}: refusing to overwrite an existing checkout')
  subprocess.run(['git','clone',f'https://github.com/fraunhoferhhi/{name}.git',str(dest)],check=True)
  subprocess.run(['git','-C',str(dest),'checkout','--detach',commits[name]],check=True)
  subprocess.run(['cmake','-S',str(dest),'-B',str(dest/'build'),' -DCMAKE_BUILD_TYPE=Release'.strip(),'-DBUILD_SHARED_LIBS=OFF'],check=True)
  subprocess.run(['cmake','--build',str(dest/'build'),'--config','Release','-j',str(a.jobs)],check=True)
 print('Build complete. If binary layout differs, pass --vvenc, --vvenc-video and --vvdec to evaluate.py.')
if __name__=='__main__':main()
