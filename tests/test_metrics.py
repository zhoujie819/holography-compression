import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from codecs_image import curve_metrics
class Tests(unittest.TestCase):
 def test_known_rate_reduction(self):
  base={str(i):dict(psnr=25+i,bpp=.1*2**i) for i in range(4)}
  ours={k:dict(psnr=v['psnr'],bpp=.8*v['bpp']) for k,v in base.items()}
  self.assertAlmostEqual(curve_metrics(base,ours,'pchip')['bd_rate_percent'],-20,places=8)
 def test_invalid(self):
  curve={'0':dict(psnr=30,bpp=1)}
  with self.assertRaises(ValueError):curve_metrics(curve,curve,'pchip')
if __name__=='__main__':unittest.main()
