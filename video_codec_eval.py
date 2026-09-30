"""Actual monochrome HEVC/VVC low-delay I/P coding for evaluation only."""
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
VVENC = ROOT/'third_party/vvenc/bin/release-static/vvencFFapp'
VVDEC = ROOT/'third_party/vvdec/bin/release-static/vvdecapp'

def command(args, log, timeout=14400):
    with Path(log).open('w') as stream:
        result = subprocess.run(list(map(str, args)), stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'Codec failed ({result.returncode}), {log}:\n{Path(log).read_text()[-4000:]}')

def encode_decode(codec, source, folder, width, height, frames, fps, qp, vvc_ibc=None):
    if vvc_ibc is not None and vvc_ibc not in (0, 1, 2):
        raise ValueError('VVC IBC must be None (preset unchanged), 0, 1, or 2')
    if codec != 'vvc' and vvc_ibc is not None:
        raise ValueError('An IBC override applies only to VVC, not HEVC')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    source = Path(source)
    if source.stat().st_size != width * height * frames:
        raise ValueError('Source must be a complete uint8 monochrome clip')
    bitstream = folder / ('stream.hevc' if codec == 'hevc' else 'stream.vvc')
    decoded = folder / 'decoded.gray'
    if bitstream.exists() or decoded.exists():
        raise FileExistsError(f'Refusing to overwrite codec output in {folder}')
    ffmpeg = shutil.which('ffmpeg')
    start = time.monotonic()
    if codec == 'hevc':
        params = (f'qp={qp}:ipratio=1:pbratio=1:keyint=100000:min-keyint=100000:scenecut=0:'
                  'open-gop=0:bframes=0:ref=1:aq-mode=0:cutree=0:psy-rd=0:psy-rdoq=0:'
                  'rdoq-level=2:rc-lookahead=0:range=full:pools=none:frame-threads=1:wpp=0:info=0:log-level=info')
        encoder = [ffmpeg, '-hide_banner', '-loglevel', 'info', '-n', '-f', 'rawvideo',
                   '-pixel_format', 'gray', '-video_size', f'{width}x{height}', '-framerate', fps,
                   '-color_range', 'pc', '-i', source, '-frames:v', frames, '-an', '-c:v', 'libx265',
                   '-preset', 'medium', '-pix_fmt', 'gray', '-color_range', 'pc',
                   '-x265-params', params, '-f', 'hevc', bitstream]
        decoder = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-n', '-threads', '1', '-i', bitstream,
                   '-an', '-f', 'rawvideo', '-pix_fmt', 'gray', decoded]
    elif codec == 'vvc':
        encoder = [VVENC, '--preset', 'faster',
                   '-c', ROOT/'vvc_lowdelay_p.cfg', '-i', source, '-s', f'{width}x{height}',
                   '--InputChromaFormat', '400', '--InputBitDepth', '8', '--InternalBitDepth', '8',
                   '--OutputBitDepth', '8', '-fr', fps, '-f', frames, '-q', qp, '--QPA', '0',
                   '--Range', 'full', '-t', '1', '--MTProfile', '0', '--IFP', '0',
                   '-b', bitstream, '-v', '5']
        if vvc_ibc is not None:
            encoder += ['--additional', f'IBC={vvc_ibc}']
        decoder = [VVDEC, '-b', bitstream,
                   '-o', decoded, '-t', '1', '-v', '6']
    else:
        raise ValueError(codec)
    (folder/'commands.json').write_text(json.dumps(dict(encoder=list(map(str,encoder)),
        decoder=list(map(str,decoder))), indent=2)+'\n')
    command(encoder, folder/'encode.log'); encode_seconds = time.monotonic()-start
    command(decoder, folder/'decode.log'); decode_seconds = time.monotonic()-start-encode_seconds
    if decoded.stat().st_size != frames*width*height:
        raise RuntimeError(f'Decoded size mismatch in {folder}: expected {frames*width*height}')
    if codec == 'hevc':
        probe = subprocess.check_output([shutil.which('ffprobe'), '-v','error','-select_streams','v:0',
            '-show_frames','-show_streams','-show_entries','frame=pict_type,pkt_size:stream=width,height,pix_fmt,color_range',
            '-of','json',str(bitstream)], text=True)
        (folder/'probe.json').write_text(probe)
        parsed=json.loads(probe); types=[r['pict_type'] for r in parsed['frames']]
        stream=parsed['streams'][0]
        if stream['width']!=width or stream['height']!=height or stream['pix_fmt']!='gray' or stream.get('color_range')!='pc':
            raise RuntimeError(f'Unexpected HEVC stream format: {stream}')
    else:
        log=(folder/'encode.log').read_text()
        ibc_match=re.search(r'\bIBC:(\d+)\b',log)
        actual_ibc=int(ibc_match.group(1)) if ibc_match else None
        if vvc_ibc is not None and actual_ibc!=vvc_ibc:
            raise RuntimeError(f'VVC IBC override not applied: requested {vvc_ibc}, logged {actual_ibc}; {folder}')
        pictures=re.findall(r'POC\s+(\d+).*?\b([IPB])-SLICE',log)
        if len(pictures)!=frames or [int(p[0]) for p in pictures]!=list(range(frames)):
            raise RuntimeError(f'VVC POC audit failed; inspect {folder}/encode.log\n{log[-6000:]}')
        types=[p[1] for p in pictures]
        refs=re.findall(r'^POC\s+(\d+).*?\[L0\s*([^\]]*)\]\s*\[L1\s*([^\]]*)\]',log,re.M)
        if len(refs)!=frames or any(l0.strip()!=str(int(poc)-1) or l1.strip() for poc,l0,l1 in refs[1:]):
            raise RuntimeError(f'VVC does not use only the previous reconstructed picture: {folder}')
    if types!=['I']+['P']*(frames-1):
        raise RuntimeError(f'Not the requested closed-loop I/P structure: {dict(Counter(types))}')
    result=dict(codec=codec,qp=qp,frames=frames,width=width,height=height,fps=fps,
                bytes=bitstream.stat().st_size,bpp=8*bitstream.stat().st_size/(frames*height*width),
                frame_types=dict(Counter(types)),encode_seconds=encode_seconds,decode_seconds=decode_seconds,
                bitstream=str(bitstream),decoded=str(decoded))
    if codec=='vvc':
        result.update(vvc_ibc_override=vvc_ibc,vvc_ibc_effective=actual_ibc)
    if codec=='hevc':
        frame_bytes=[int(r['pkt_size']) for r in parsed['frames']]
        overhead=result['bytes']-sum(frame_bytes)
        if overhead<0:raise RuntimeError('Frame byte accounting exceeds elementary stream size')
        frame_bytes[0]+=overhead # Attribute any unassigned parameter/header bytes to initial I frame.
        result['frame_bits']=[8*n for n in frame_bytes]
    (folder/'codec.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
