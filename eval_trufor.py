"""TruFor on ISFD without retraining, at full image size.
Usage: python eval_trufor.py /path/to/TruFor/TruFor_train_test /path/to/trufor.pth.tar
Code and weights: https://github.com/grip-unina/TruFor (they have their own licence and are not included here)."""
import os, sys, types
import numpy as np, torch, torch.nn.functional as F, timm.layers as TL
import isfd_train as T
sys.modules.setdefault('timm.models.layers', TL)                      # old module name used by TruFor
repo, weights = map(os.path.abspath, sys.argv[1:3]); sys.path.insert(0, repo); here = os.getcwd(); os.chdir(repo)
from lib.config import config, update_config
update_config(config, types.SimpleNamespace(experiment='trufor_ph3', opts=['TEST.MODEL_FILE', 'x'], gpu=[0]))
from lib.models.cmx.builder_np_conf import EncoderDecoder
net = EncoderDecoder(cfg=config); os.chdir(here)
torch.serialization.add_safe_globals([(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType])
net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['state_dict']); net.eval().to(T.DEV)

@torch.no_grad()
def predict(net, im):
    x = torch.from_numpy(im.transpose(2, 0, 1).copy()).float()[None].to(T.DEV) / 256.
    out, conf, det, npp = net(x)
    return F.softmax(out[0], 0)[1].cpu().numpy(), float(torch.sigmoid(det))
T.predict = predict
for split in ('test', 'val'):
    R = T.evaluate(net, split); np.savez_compressed(f'{T.OUT}/trufor_{split}.npz', **R)
    print(split, 'pixel F1 %.3f' % T.f1s(R).mean(), 'image AUC %.3f' % T.auc(R))
