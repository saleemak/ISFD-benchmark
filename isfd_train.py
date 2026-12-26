"""ISFD baselines: three U-Nets trained on the ISFD training split, tuned on validation, scored once on test.
unet_r34      ResNet-34 encoder (ImageNet), RGB input
unet_r34_srm  same network, input = RGB + 3 fixed SRM noise residuals
unet_cnx      ConvNeXt-Tiny encoder (ImageNet), RGB input
Resumable: a finished model is skipped; an interrupted one restarts from its last epoch."""
import os, sys, time, json, glob, urllib.request, hashlib, pickle, collections
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, timm
from scipy.stats import rankdata
cv2.setNumThreads(1)
D = os.environ['ISFD_DIR']; OUT = os.environ['ISFD_OUT']; os.makedirs(OUT, exist_ok=True)
DEV = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
EPOCHS = int(os.environ.get('ISFD_EPOCHS', 20)); BS = 8; CROP = 512; LR = 2e-4
GH = 'https://github.com/huggingface/pytorch-image-models/releases/download/'
ENC = {'r34': ('resnet34', GH + 'v0.1-rsb-weights/resnet34_a1_0-46f8f793.pth'),
       'cnx': ('convnext_tiny_hnf', GH + 'v0.1-rsb-weights/convnext_tiny_hnf_a2h-ab7e9df2.pth')}
MODELS = {'unet_r34': ('r34', False), 'unet_r34_srm': ('r34', True), 'unet_cnx': ('cnx', False)}

class _U(pickle.Unpickler):
    """Reads an old-format weight file as plain numbers only; any other object is refused, so no code in the file can run."""
    OK = {('collections', 'OrderedDict'): collections.OrderedDict, ('torch._utils', '_rebuild_tensor_v2'): lambda st, off, size, stride, *k: (st, off, tuple(size), tuple(stride)),
          ('torch', 'FloatStorage'): '<f4', ('torch', 'LongStorage'): '<i8'}
    def find_class(s, m, n):
        if (m, n) not in s.OK: raise pickle.UnpicklingError(f'refused {m}.{n}')
        return s.OK[(m, n)]
    def persistent_load(s, pid): assert pid[0] == 'storage' and pid[5] is None; return pid[1], str(pid[2]), pid[4]

def load_legacy(path):
    with open(path, 'rb') as h:
        assert _U(h).load() == 0x1950a86a20f9469cfc6c; _U(h).load(); assert _U(h).load()['little_endian']
        obj = _U(h).load(); keys = _U(h).load(); ty = {v[0][1]: v[0][0] for v in obj.values()}; S = {}
        for k in keys:
            n = int(np.frombuffer(h.read(8), '<i8')[0]); t = np.dtype(ty[str(k)]); S[str(k)] = np.frombuffer(h.read(n * t.itemsize), t)
        assert h.read(1) == b''
    return {q: torch.as_strided(torch.from_numpy(S[st[1]].copy()), size, stride, off).clone() for q, (st, off, size, stride) in obj.items()}

def log(*a):
    s = time.strftime('%d %b %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True); open(f'{OUT}/log.txt', 'a').write(s + '\n')

def items(split):
    r = [(p, None) for p in sorted(glob.glob(f'{D}/{split}/real/*')) ]
    f = [(p, f'{D}/{split}/mask/{os.path.splitext(os.path.basename(p))[0]}.png') for p in sorted(glob.glob(f'{D}/{split}/fake/*'))]
    return r, f

def load(it):
    im = cv2.cvtColor(cv2.imread(it[0]), cv2.COLOR_BGR2RGB)
    m = np.zeros(im.shape[:2], np.uint8) if it[1] is None else (cv2.imread(it[1], 0) > 127).astype(np.uint8)
    return im, m

class Train(torch.utils.data.Dataset):
    """One epoch = every splice once + the same number of authentic images, drawn afresh each epoch."""
    def __init__(s, seed): s.r, s.f = items('train'); s.seed = seed; s.set_epoch(0)
    def set_epoch(s, e):
        s.e = e; g = np.random.default_rng([s.seed, e])
        s.l = s.f + [s.r[i] for i in g.permutation(len(s.r))[:len(s.f)]]; s.l = [s.l[i] for i in g.permutation(len(s.l))]
    def __len__(s): return len(s.l)
    def __getitem__(s, i):
        im, m = load(s.l[i]); g = np.random.default_rng([s.seed, s.e, i]); H, W = m.shape
        ph, pw = max(0, CROP - H), max(0, CROP - W)
        if ph or pw: im = np.pad(im, ((0, ph), (0, pw), (0, 0)), mode='reflect'); m = np.pad(m, ((0, ph), (0, pw))); H, W = m.shape
        if m.any() and g.random() < .8:                       # centre the crop on a pasted pixel 80% of the time
            ys, xs = np.nonzero(m); k = g.integers(len(ys)); y = ys[k] - g.integers(CROP); x = xs[k] - g.integers(CROP)
        else: y, x = g.integers(H - CROP + 1), g.integers(W - CROP + 1)
        y, x = int(np.clip(y, 0, H - CROP)), int(np.clip(x, 0, W - CROP))
        im, m = im[y:y+CROP, x:x+CROP], m[y:y+CROP, x:x+CROP]
        if g.random() < .5: im, m = im[:, ::-1], m[:, ::-1]
        return torch.from_numpy(im.copy()).permute(2, 0, 1), torch.from_numpy(m.copy())[None].float()

def srm():
    a = np.zeros((5, 5)); a[1:4, 1:4] = [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]; a /= 4
    b = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]]) / 12
    c = np.zeros((5, 5)); c[2, 1:4] = [1, -2, 1]; c /= 2
    return torch.tensor(np.stack([a, b, c]), dtype=torch.float32)[:, None]

class Block(nn.Module):
    def __init__(s, i, o):
        super().__init__(); s.c = nn.Sequential(*[l for k in (i, o) for l in (nn.Conv2d(k, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(True))])
    def forward(s, x): return s.c(x)

class UNet(nn.Module):
    def __init__(s, enc, noise):
        super().__init__(); name, url = ENC[enc]; s.noise = noise
        s.e = timm.create_model(name, pretrained=False, features_only=True); p = f'{OUT}/{os.path.basename(url)}'
        if not os.path.exists(p): urllib.request.urlretrieve(url, p + '.part'); os.replace(p + '.part', p)
        assert hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith(p.rsplit('-', 1)[1][:8]), 'weight file does not match its name'
        sd = load_legacy(p)
        full = timm.create_model(name, pretrained=False); full.load_state_dict(sd)          # strict: must match exactly
        own = s.e.state_dict(); src = {k.replace('stages.', 'stages_').replace('stem.', 'stem_'): v for k, v in full.state_dict().items()}
        hit = {k: src[k] for k in own if k in src and src[k].shape == own[k].shape}
        assert len(hit) == len(own), f'{len(hit)} of {len(own)} encoder weights matched'
        s.e.load_state_dict(hit)
        if noise:
            c = s.e.conv1; n = nn.Conv2d(6, c.out_channels, c.kernel_size, c.stride, c.padding, bias=False)
            n.weight.data[:, :3] = c.weight.data; n.weight.data[:, 3:] = c.weight.data; s.e.conv1 = n; s.register_buffer('k', srm())
        ch = s.e.feature_info.channels(); s.red = s.e.feature_info.reduction(); d = 256; s.d = nn.ModuleList(); i = ch[-1]
        for c in ch[-2::-1]: s.d.append(Block(i + c, d)); i = d; d = max(32, d // 2)
        s.o = nn.Conv2d(i, 1, 1); s.cls = nn.Linear(2 * ch[-1], 1)
        s.register_buffer('mu', torch.tensor([.485, .456, .406])[None, :, None, None]); s.register_buffer('sd', torch.tensor([.229, .224, .225])[None, :, None, None])
    def forward(s, u8):
        x = u8.float(); z = (x / 255 - s.mu) / s.sd
        if s.noise:
            g = x.mean(1, keepdim=True); z = torch.cat([z, (F.conv2d(F.pad(g, (2, 2, 2, 2), mode='reflect'), s.k) / 3).clamp(-3, 3)], 1)
        f = s.e(z); y = f[-1]
        for b, k in zip(s.d, f[-2::-1]): y = b(torch.cat([F.interpolate(y, size=k.shape[2:], mode='nearest'), k], 1))
        m = F.interpolate(s.o(y), size=x.shape[2:], mode='bilinear', align_corners=False)
        return m, s.cls(torch.cat([f[-1].mean((2, 3)), f[-1].amax((2, 3))], 1))[:, 0]

def loss_fn(m, c, t):
    y = t.amax((1, 2, 3)); p = m.sigmoid(); b = F.binary_cross_entropy_with_logits(m, t)
    d = 1 - (2 * (p * t).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)
    return b + (d * y).sum() / y.sum().clamp(min=1) + .5 * F.binary_cross_entropy_with_logits(c, y)

@torch.no_grad()
def predict(net, im):
    h, w = im.shape[:2]; H, W = -(-h // 32) * 32, -(-w // 32) * 32
    x = torch.from_numpy(np.pad(im, ((0, H - h), (0, W - w), (0, 0)), mode='reflect').copy()).permute(2, 0, 1)[None].to(DEV)
    m, c = net(x); return m[0, 0, :h, :w].sigmoid().cpu().numpy(), float(c.sigmoid())

def evaluate(net, split, only_fake=False, deg=None):
    net.eval(); r, f = items(split); R = dict(name=[], score=[], y=[], hf=[], hb=[])
    for it in f + ([] if only_fake else r):
        im, m = load(it); m = m > 0; im = deg(im) if deg else im; p, s = predict(net, im)
        if p.shape != m.shape: p = cv2.resize(p, m.shape[::-1])
        q = np.minimum((p * 1000).astype(np.int32), 999)
        R['name'].append(os.path.basename(it[0])); R['score'].append(s); R['y'].append(it[1] is not None)
        R['hf'].append(np.bincount(q[m], minlength=1000)); R['hb'].append(np.bincount(q[~m], minlength=1000))
    return {k: np.array(v) for k, v in R.items()}

def f1s(R, b=500):
    g = R['y']; tp = R['hf'][g][:, b:].sum(1); fp = R['hb'][g][:, b:].sum(1); return 2 * tp / np.maximum(tp + fp + R['hf'][g].sum(1), 1)

def auc(R):
    y = R['y']; n = y.sum(); k = rankdata(R['score']); return (k[y].sum() - n * (n + 1) / 2) / (n * (~y).sum())

def train(key, seed=0):
    tag = f'{key}_s{seed}'
    if os.path.exists(f'{OUT}/{tag}_test.npz'): log(tag, 'already done'); return
    torch.manual_seed(seed); np.random.seed(seed); net = UNet(*MODELS[key]).to(DEV); ds = Train(seed)
    enc = list(net.e.parameters()); dec = [p for n, p in net.named_parameters() if not n.startswith('e.')]
    opt = torch.optim.AdamW([{'params': enc, 'lr': LR / 2}, {'params': dec, 'lr': LR}], weight_decay=1e-2)
    steps = EPOCHS * (len(ds) // BS); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [LR / 2, LR], total_steps=steps, pct_start=.1)
    e0, best = 0, -1.; last = f'{OUT}/{tag}_last.pt'
    if os.path.exists(last):
        c = torch.load(last, map_location='cpu', weights_only=True); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sch.load_state_dict(c['sch']); e0, best = c['e'], c['best']; log(tag, 'resumes at epoch', e0 + 1)
    for e in range(e0, EPOCHS):
        ds.set_epoch(e); net.train(); t = time.time(); L = []; bad = 0
        for x, m in torch.utils.data.DataLoader(ds, BS, shuffle=False, drop_last=True, num_workers=0):
            x, m = x.to(DEV), m.to(DEV); a, c = net(x); l = loss_fn(a, c, m); opt.zero_grad(set_to_none=True); l.backward()
            gn = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if torch.isfinite(l) and torch.isfinite(gn): opt.step(); L.append(l.item())
            else: bad += 1
            sch.step()
        V = evaluate(net, 'val'); v = f1s(V).mean()
        if v > best: best = float(v); torch.save(net.state_dict(), f'{OUT}/{tag}_best.pt')
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), e=e + 1, best=best), last)
        log(f'{tag} epoch {e+1}/{EPOCHS} loss {np.mean(L):.3f} skipped {bad} | val F1 {v:.3f} (best {best:.3f}) image AUC {auc(V):.3f} | {(time.time()-t)/60:.1f} min')
        if DEV.type == 'mps': torch.mps.empty_cache()
    net.load_state_dict(torch.load(f'{OUT}/{tag}_best.pt', map_location=DEV, weights_only=True))
    np.savez_compressed(f'{OUT}/{tag}_val.npz', **evaluate(net, 'val')); R = evaluate(net, 'test'); np.savez_compressed(f'{OUT}/{tag}_test.npz', **R)
    log(f'{tag} TEST pixel F1 {f1s(R).mean():.3f} image AUC {auc(R):.3f}')
