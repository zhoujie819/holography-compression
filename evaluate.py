"""Actual standard-codec image and ordered-frame video evaluation."""
import argparse,json,subprocess,tempfile,shutil
from pathlib import Path
import numpy as np,torch
import core
from codecs_image import HEVCIntra,VVCIntra,curve_metrics
from phase_mapping import phase_to_gray,gray_to_phase
import video_codec_eval

def main():
 p=argparse.ArgumentParser(description=__doc__)
 acceleration=p.add_mutually_exclusive_group()
 acceleration.add_argument('--fast-net2',action='store_true',help='Use the planar FP32 phase encoder')
 acceleration.add_argument('--fused-net2',action='store_true',help='Use fused CUDA FP32 inference (requires CuPy)')
 p.add_argument('--model',choices=core.MODELS,default=core.MODELS[0])
 p.add_argument('--input',default=str(core.ROOT/'examples'),help='PNG folder; in video mode each child folder is an ordered sequence')
 p.add_argument('--output',required=True)
 p.add_argument('--mode',choices=['image','video'],default='image')
 p.add_argument('--codecs',nargs='+',choices=['hevc','vvc'],default=['hevc','vvc'])
 p.add_argument('--qps',nargs='+',type=int,default=[12,17,22,27,32,37,42])
 p.add_argument('--roles',nargs='+',choices=['baseline','ours'],default=['baseline','ours'])
 p.add_argument('--baseline');p.add_argument('--ours')
 p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int,default=0)
 p.add_argument('--fps',type=int,default=120)
 p.add_argument('--vvenc',default=str(core.ROOT/'third_party/vvenc/bin/release-static/vvencapp'))
 p.add_argument('--vvenc-video',default=str(core.ROOT/'third_party/vvenc/bin/release-static/vvencFFapp'))
 p.add_argument('--vvdec',default=str(core.ROOT/'third_party/vvdec/bin/release-static/vvdecapp'))
 p.add_argument('--save-images',action='store_true',help='Save reconstruction arrays/PNGs; can consume substantial disk space')
 a=p.parse_args();core.setup();device=torch.device(a.device);cfg=core.config(a.model)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);pf,pb=core.propagators(cfg,device)
 h,w=cfg['image_res'];models={}
 for role in a.roles:
  net=core.create(cfg,device).eval().requires_grad_(False)
  ck,_=core.load(net,getattr(a,role) or core.ROOT/'weights'/f'{a.model}_{role}.pth')
  for k in ['image_res','roi_res','pitch','wl','z']:
   if json.dumps(ck['config'][k])!=json.dumps(cfg[k]):raise ValueError(f'Checkpoint geometry mismatch: {k}')
  if a.fused_net2:
   from fused_net2 import FusedNet2
   net.final_phase_only=FusedNet2(net.final_phase_only).eval()
  elif a.fast_net2:
   from fast_net2 import FastNet2
   net.final_phase_only=FastNet2(net.final_phase_only).eval()
  models[role]=net
 encoders={}
 if 'hevc' in a.codecs:encoders['hevc']=HEVCIntra('medium')
 if 'vvc' in a.codecs:encoders['vvc']=VVCIntra(a.vvenc,a.vvdec,'faster',1)
 video_codec_eval.VVENC=Path(a.vvenc_video).resolve();video_codec_eval.VVDEC=Path(a.vvdec).resolve()
 core.write_json(out/'config.json',dict(args=vars(a),geometry=cfg,codecs={k:v.metadata() for k,v in encoders.items()}))
 rows=[]
 groups={p.stem:[p] for p in core.images(a.input)} if a.mode=='image' else {p.name:core.images(p) for p in sorted(Path(a.input).iterdir()) if p.is_dir()}
 if not groups:raise ValueError('No input sequences')
 if a.mode=='image' and a.limit:groups=dict(list(groups.items())[:a.limit])
 with torch.inference_mode():
  for name,files in groups.items():
   if a.mode=='video' and a.limit:files=files[:a.limit]
   for role,net in models.items():
    with tempfile.TemporaryDirectory(prefix='holography_eval_') as tmp:
     tmp=Path(tmp);raw=tmp/'input.gray';clean=[]
     with raw.open('wb') as f:
      for path in files:
       t=core.target(path,cfg)[None].to(device);phase=net(t,pf,stage=1)
       clean.append(float(core.utils.psnr(core.crop(core.amplitude(phase,pb),cfg),core.crop(t,cfg))))
       f.write(phase_to_gray(phase).byte()[0,0].cpu().numpy().tobytes())
     for codec,encoder in encoders.items():
      for qp in a.qps:
       folder=out/name/role/codec/f'qp{qp}';folder.mkdir(parents=True,exist_ok=False)
       if a.mode=='image':
        pixels=np.fromfile(raw,np.uint8).reshape(h,w)
        decoded,size=encoder(pixels,qp,bitstream_output=folder/('stream.'+codec));frames=[decoded];bpp=size*8/(h*w)
        if a.save_images:
         from PIL import Image
         Image.fromarray(pixels).save(folder/'hologram_before.png')
         Image.fromarray(decoded).save(folder/'hologram_after.png')
       else:
        meta=video_codec_eval.encode_decode(codec,raw,folder,w,h,len(files),a.fps,qp,vvc_ibc=1 if codec=='vvc' else None)
        decoded_path=Path(meta['decoded']);frames=np.memmap(decoded_path,dtype=np.uint8,mode='r',shape=(len(files),h,w));bpp=meta['bpp'];size=meta['bytes']
       scores=[]
       for i,(path,gray) in enumerate(zip(files,frames)):
        t=core.target(path,cfg)[None].to(device);roi=core.crop(t,cfg)
        rec=core.crop(core.amplitude(gray_to_phase(torch.from_numpy(np.array(gray,dtype=np.float32,copy=True))[None,None].to(device)),pb),cfg)
        scores.append(float(core.utils.psnr(rec,roi)))
        if a.save_images:
         core.save_amp(folder,f'{i:04d}_target',roi);core.save_amp(folder,f'{i:04d}_rec',rec)
       row=dict(sample=name,role=role,codec=codec,qp=qp,psnr=float(np.mean(scores)),uncomp_psnr=float(np.mean(clean)),bpp=bpp,bytes=size,frames=len(files),frame_psnr=scores)
       rows.append(row);core.write_json(out/'rows.json',rows);print(row,flush=True)
       if a.mode=='video':
        del frames
        decoded_path.unlink() # exact generated raw decode only; keep elementary stream
 summary={}
 for codec in a.codecs:
  curves={role:{str(q):{m:float(np.mean([r[m] for r in rows if r['codec']==codec and r['role']==role and r['qp']==q])) for m in ['psnr','bpp','uncomp_psnr']} for q in a.qps} for role in a.roles}
  valid=[];invalid=[]
  if set(a.roles)=={'baseline','ours'}:
   for name in groups:
    c={role:{str(r['qp']):r for r in rows if r['sample']==name and r['role']==role and r['codec']==codec} for role in a.roles}
    try:valid.append(dict(sample=name,**curve_metrics(c['baseline'],c['ours'],'pchip')))
    except ValueError as e:invalid.append(dict(sample=name,reason=str(e)))
  summary[codec]=dict(curves=curves,per_sample_bd=valid,invalid=invalid,valid_count=len(valid),mean_bd_rate_percent=float(np.mean([v['bd_rate_percent'] for v in valid])) if valid else None)
 core.write_json(out/'result.json',dict(summary=summary,rows=rows,note='Per-image/sequence BD; mean curves are not used for reported BD. One QP demo cannot calculate BD-rate.'))
if __name__=='__main__':main()
