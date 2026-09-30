"""Portable model loading and unchanged optical/data conventions."""
import argparse,json,random
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import model,utils
from ASM import ASM,compute_transfer_function
from dataload import resize_keep_aspect,pad_crop_to_res

ROOT=Path(__file__).resolve().parent
MODELS=['cdhnet_1920x1072','cdhnet_3840x2160']
def setup(seed=45,threads=4):
 torch.set_num_threads(threads);cv2.setNumThreads(1)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def config(name):return json.loads((ROOT/'configs'/f'{name}.json').read_text())['model']
def create(cfg,device):
 return getattr(model,'JPEGCompress2Stage_'+cfg['generator'])(image_res=cfg['image_res']).to(device)
def load(net,path):
 ck=torch.load(path,map_location='cpu',weights_only=True);state=ck.get('generator',ck)
 # The original stage-2 entropy codec is never used for these experiments.
 ignored=[k for k in state if k.startswith('jpeg.')]
 net.load_state_dict({k:t for k,t in state.items() if not k.startswith('jpeg.')},strict=True)
 return ck,ignored
def propagators(cfg,device):
 return [ASM(compute_transfer_function(torch.empty(1,1,*cfg['image_res']),[cfg['pitch']]*2,z,cfg['wl'],padding=0,dtype=torch.float32).to(device),padding=0) for z in [cfg['z'],-cfg['z']]]
def crop(a,cfg):return utils.crop_image(a,cfg['roi_res'],stacked_complex=False)
def amplitude(phase,pb):
 # Keep expression order identical to the original train_2stage.phase_to_amp.
 field=torch.complex(torch.cos(phase),torch.sin(phase))
 out=pb.propagate(field)
 return torch.abs(out)
def preprocess_bgr(img,cfg):
 img=cv2.resize(img,(cfg['image_res'][1],cfg['image_res'][0]))
 channel=cv2.split(img)[cfg['channel']]
 im=torch.from_numpy(utils.im2float(channel[None],dtype=np.float32))
 amp=torch.sqrt(utils.srgb_to_lin(im))
 return pad_crop_to_res(resize_keep_aspect(amp,cfg['roi_res']),cfg['image_res'])
def target(path,cfg):
 im=cv2.imread(str(path))
 if im is None:raise ValueError(f'Cannot read {path}')
 return preprocess_bgr(im,cfg)
def images(folder):
 files=sorted(Path(folder).glob('*.png'))
 if not files:raise ValueError(f'No PNG images in {folder}')
 return files
def save_amp(folder,name,a):
 a=a.detach().cpu().numpy().squeeze().astype(np.float32)
 np.save(folder/(name+'.npy'),a)
 Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8)).save(folder/(name+'.png'))
def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
