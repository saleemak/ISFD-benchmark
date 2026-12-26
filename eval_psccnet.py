"""PSCC-Net on ISFD without retraining, at its 256 x 256 input size.
Usage: python eval_psccnet.py /path/to/PSCC-Net
Code and weights: https://github.com/proteus1991/PSCC-Net (they have their own licence and are not included here)."""
import os, sys, pickle
import cv2, numpy as np, torch, torch.nn.functional as F
import isfd_train as T
np.int = int; np.float = float                                        # old NumPy names used by PSCC-Net
repo = os.path.abspath(sys.argv[1]); sys.path.insert(0, repo); sys.argv = sys.argv[:1]; here = os.getcwd(); os.chdir(repo); real_load = torch.load
from models.seg_hrnet import get_seg_model
from models.seg_hrnet_config import get_hrnet_cfg
from utils.config import get_pscc_args
from models.NLCDetection import NLCDetection
from models.detection_head import DetectionHead
a = get_pscc_args(); torch.load = lambda *x, **k: {}                  # skip the starter weights; the final weights below replace all of them
nets = [get_seg_model(get_hrnet_cfg()), NLCDetection(a), DetectionHead(a)]; torch.load = real_load
for n, k in zip(nets, ('HRNet', 'NLCDetection', 'DetectionHead')):
    f = f'checkpoint/{k}_checkpoint/{k}.pth'
    try: sd = torch.load(f, map_location='cpu', weights_only=True)
    except pickle.UnpicklingError: sd = T.load_legacy(f)
    n.load_state_dict({q.removeprefix('module.'): v for q, v in sd.items()}); n.eval()
os.chdir(here); del np.int, np.float

@torch.no_grad()
def predict(net, im):
    h, w = im.shape[:2]; x = torch.from_numpy(cv2.resize(im, (256, 256)).astype(np.float32) / 255).permute(2, 0, 1)[None]
    f = nets[0](x); m = F.interpolate(nets[1](f)[0], size=(h, w), mode='bilinear', align_corners=True)
    return m[0, 0].numpy(), float(torch.softmax(nets[2](f), 1)[0, 1])
T.predict = predict
for split in ('test', 'val'):
    R = T.evaluate(nets[0], split); np.savez_compressed(f'{T.OUT}/psccnet_{split}.npz', **R)
    print(split, 'pixel F1 %.3f' % T.f1s(R).mean(), 'image AUC %.3f' % T.auc(R))
