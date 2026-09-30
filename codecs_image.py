# Actual-codec and BD helpers extracted unchanged from the original evaluator.
import tempfile, subprocess, shutil, json
from pathlib import Path
import time
import numpy as np
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator
def run_command(command,timeout=300):
    result=subprocess.run(command,capture_output=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command}\n{result.stderr.decode(errors='replace')[-3000:]}")
    return result

class HEVCIntra:
    name='HEVC-Intra'
    extension='.hevc'
    def __init__(self,preset='medium'):
        self.ffmpeg=shutil.which('ffmpeg')
        if not self.ffmpeg:raise RuntimeError('ffmpeg is required')
        self.preset=preset

    def metadata(self):
        version=run_command([self.ffmpeg,'-version']).stdout.decode().splitlines()[0]
        return dict(implementation='FFmpeg/libx265',version=version,preset=self.preset,
            mode='one 8-bit gray frame; CQP; keyint=1; all-intra; AQ/cutree/psy disabled',
            rate='8 * complete elementary .hevc bytes / pixels')

    def __call__(self,pixels,qp,with_timing=False,bitstream_output=None):
        h,w=pixels.shape
        with tempfile.TemporaryDirectory(prefix='sandwich_hevc_') as folder:
            folder=Path(folder);source=folder/'input.gray';bitstream=folder/'output.hevc';decoded=folder/'decoded.gray'
            source.write_bytes(pixels.tobytes())
            params=(f'qp={qp}:ipratio=1:pbratio=1:keyint=1:min-keyint=1:scenecut=0:open-gop=0:'
                    'bframes=0:aq-mode=0:cutree=0:psy-rd=0:psy-rdoq=0:range=full:'
                    'pools=none:frame-threads=1:wpp=0:info=0:log-level=error')
            encoded_at=time.monotonic()
            run_command([self.ffmpeg,'-hide_banner','-loglevel','error','-n','-f','rawvideo',
                '-pixel_format','gray','-video_size',f'{w}x{h}','-framerate','1','-color_range','pc',
                '-i',str(source),'-frames:v','1','-an','-c:v','libx265','-preset',self.preset,
                '-pix_fmt','gray','-color_range','pc','-x265-params',params,'-f','hevc',str(bitstream)])
            encode_seconds=time.monotonic()-encoded_at;decoded_at=time.monotonic()
            run_command([self.ffmpeg,'-hide_banner','-loglevel','error','-threads','1','-i',str(bitstream),
                '-frames:v','1','-an','-f','rawvideo','-pix_fmt','gray',str(decoded)])
            decode_seconds=time.monotonic()-decoded_at
            raw=decoded.read_bytes();size=bitstream.stat().st_size
            if bitstream_output is not None:
                with Path(bitstream_output).open('xb') as f:f.write(bitstream.read_bytes())
        if len(raw)!=h*w:raise RuntimeError(f'HEVC decoded {len(raw)} bytes, expected {h*w}')
        result=(np.frombuffer(raw,np.uint8).reshape(h,w).copy(),size)
        return (*result,dict(encode_seconds=encode_seconds,decode_seconds=decode_seconds)) if with_timing else result

class VVCIntra:
    name='VVC-Intra'
    extension='.vvc'
    def __init__(self,encoder,decoder,preset='faster',ibc=None):
        self.encoder=str(Path(encoder).resolve());self.decoder=str(Path(decoder).resolve());self.preset=preset
        if ibc not in (None,0,1,2):raise ValueError('IBC must be None (preset default), 0, 1, or 2')
        self.ibc=ibc
        if not Path(self.encoder).is_file() or not Path(self.decoder).is_file():
            raise RuntimeError('Built VVenC and VVdeC executables are required')

    def metadata(self):
        version=run_command([self.encoder,'--version']).stdout.decode(errors='replace').splitlines()[0]
        dec_version=run_command([self.decoder,'--version']).stdout.decode(errors='replace').splitlines()[0]
        return dict(implementation='Fraunhofer VVenC/VVdeC',encoder_version=version,decoder_version=dec_version,
            preset=self.preset,internal_bitdepth=8,format='yuv400',ibc_override=self.ibc,
            additional_options=[] if self.ibc is None else [f'IBC={self.ibc}'],
            ibc_note='1 enables IBC search for every picture; it does not force every block to use IBC; None leaves the preset unchanged',
            mode='one 8-bit gray frame; CQP; all-intra; QPA disabled; full range',
            rate='8 * complete elementary .vvc bytes / pixels')

    def __call__(self,pixels,qp,with_timing=False,bitstream_output=None):
        h,w=pixels.shape
        with tempfile.TemporaryDirectory(prefix='sandwich_vvc_') as folder:
            folder=Path(folder);source=folder/'input.yuv';bitstream=folder/'output.vvc';decoded=folder/'decoded.yuv'
            source.write_bytes(pixels.tobytes())
            command=[self.encoder,'-i',str(source),'-s',f'{w}x{h}','-c','yuv400','-r','1','-f','1',
                '-o',str(bitstream),'-q',str(qp),'--preset',self.preset,'--qpa','off',
                '--internal-bitdepth','8','-t','1','--mtprofile','0','--range','full','-ip','1','-rt','idr','-v','1']
            if self.ibc is not None:command += ['--additional',f'IBC={self.ibc}']
            encoded_at=time.monotonic();run_command(command)
            encode_seconds=time.monotonic()-encoded_at;decoded_at=time.monotonic()
            run_command([self.decoder,'-b',str(bitstream),'-o',str(decoded),'-f','1','-t','1','-v','1'])
            decode_seconds=time.monotonic()-decoded_at
            raw=decoded.read_bytes();size=bitstream.stat().st_size
            if bitstream_output is not None:
                with Path(bitstream_output).open('xb') as f:f.write(bitstream.read_bytes())
        if len(raw)!=h*w:raise RuntimeError(f'VVC decoded {len(raw)} bytes, expected {h*w}')
        result=(np.frombuffer(raw,np.uint8).reshape(h,w).copy(),size)
        return (*result,dict(encode_seconds=encode_seconds,decode_seconds=decode_seconds)) if with_timing else result

def curve_metrics(anchor,candidate,method):
    def points(curve):
        values=np.array([[v['psnr'],v['bpp']] for v in curve.values()],float)
        values=values[np.argsort(values[:,0])]
        if len(values)<4 or not np.isfinite(values).all() or np.any(values[:,1]<=0):
            raise ValueError('Need >=4 finite positive-rate points')
        if np.any(np.diff(values[:,0])<=0) or np.any(np.diff(values[:,1])<=0):
            raise ValueError('PSNR and rate must increase strictly together')
        return values[:,0],np.log(values[:,1])
    pa,ra=points(anchor);pc,rc=points(candidate)
    lo,hi=max(pa[0],pc[0]),min(pa[-1],pc[-1]);rlo,rhi=max(ra[0],rc[0]),min(ra[-1],rc[-1])
    if hi<=lo or rhi<=rlo:raise ValueError('No common integration interval')
    interp={'pchip':PchipInterpolator,'akima':Akima1DInterpolator}[method]
    dr=(interp(pc,rc).integrate(lo,hi)-interp(pa,ra).integrate(lo,hi))/(hi-lo)
    dp=(interp(rc,pc).integrate(rlo,rhi)-interp(ra,pa).integrate(rlo,rhi))/(rhi-rlo)
    return dict(bd_rate_percent=float(100*np.expm1(dr)),bd_psnr_db=float(dp),
        common_psnr_db=[float(lo),float(hi)],common_bpp=[float(np.exp(rlo)),float(np.exp(rhi))])
