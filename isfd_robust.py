"""Robustness test: each change is applied to the test images only, without retraining."""
import os, time, cv2, numpy as np, torch
import isfd_train as T

def jpg(q): return lambda im: cv2.cvtColor(cv2.imdecode(cv2.imencode('.jpg', cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [1, q])[1], 1), cv2.COLOR_BGR2RGB)
def rs(f): return lambda im: cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
def noise(s):
    def g(im):
        r = np.random.default_rng(int(im[::97, ::89].sum()))          # same noise for the same image
        return np.clip(im + r.normal(0, s, im.shape), 0, 255).round().astype(np.uint8)
    return g
DEG = {'jpeg90': jpg(90), 'jpeg70': jpg(70), 'jpeg50': jpg(50), 'resize075': rs(.75), 'resize050': rs(.5),
       'blur1': lambda im: cv2.GaussianBlur(im, (0, 0), 1.), 'noise5': noise(5)}

if __name__ == '__main__':
    O = T.OUT; os.makedirs(O + '/robust', exist_ok=True)
    for sd in (0, 1, 2):
        for k in ('unet_cnx', 'unet_r34', 'unet_r34_srm'):
            net = T.UNet(*T.MODELS[k]).to(T.DEV)
            net.load_state_dict(torch.load(f'{O}/{k}_s{sd}_best.pt', map_location=T.DEV, weights_only=True)); net.eval()
            for n, f in DEG.items():
                p = f'{O}/robust/{k}_s{sd}_{n}.npz'
                if os.path.exists(p): continue
                R = T.evaluate(net, 'test', deg=f); np.savez_compressed(p, **R)
                T.log(f'ROBUST {k}_s{sd} {n} F1 {T.f1s(R).mean():.3f} image AUC {T.auc(R):.3f}')
