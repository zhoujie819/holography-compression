"""Convert one native UVG yuv420p clip to RGB PNG frames using the paper's conversion."""
import argparse,subprocess
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--input',required=True);p.add_argument('--output',required=True)
 p.add_argument('--width',type=int,required=True);p.add_argument('--height',type=int,required=True)
 p.add_argument('--frames',type=int,required=True);p.add_argument('--fps',type=int,default=120)
 a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 if Path(a.input).stat().st_size<a.width*a.height*3//2*a.frames:raise ValueError('Input clip too short')
 subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-threads','1','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p','-video_size',f'{a.width}x{a.height}','-framerate',str(a.fps),'-i',a.input,'-frames:v',str(a.frames),'-vf','scale=in_color_matrix=bt709:in_range=tv:out_range=pc','-pix_fmt','rgb24',str(out/'%06d.png')],check=True)
if __name__=='__main__':main()
