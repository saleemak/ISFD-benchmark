"""Cross-dataset test for ISFD.
A: networks trained on ISFD -> all CASIA v2 splices and authentic images, Columbia, DSO-1, IMD2020, no retraining.
B: the same networks trained on the CASIA v2 training split (splicing only) -> ISFD test, CASIA v2 test.
CASIA split: same source-group split (union-find, seed 0, 75/5/10/10) as the ACCESS study; its val and cal parts are joined as validation."""
import os, glob, re, time, numpy as np, torch
from PIL import Image
import isfd_train as T
S = os.environ['SPLICE_DIR']; O = T.OUT; os.makedirs(O + '/cross', exist_ok=True); IMG = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
ls = lambda d: sorted(p for p in glob.glob(d + '/*') if p.lower().endswith(IMG) and not os.path.basename(p).startswith('.'))

def casia():
    C = S + '/casia2/casia'; gt = {stem(p).lower()[:-3]: p for p in ls(C + '/Gt') if stem(p).lower().endswith('_gt')}
    it = [(p, None) for p in ls(C + '/Au') if re.match(r'^Au_[a-z]{3}_\d{5}$', stem(p), re.I)] + [(p, gt[stem(p).lower()]) for p in ls(C + '/Tp') if stem(p).lower() in gt]
    def src(s):
        q = s.split('_')
        return [q[1].lower() + q[2]] if s.startswith('Au_') else ([t.lower() for t in q if re.match(r'^[a-z]{3}\d{5}$', t, re.I)] or [s])
    par = {}
    def find(x):
        while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
        return x
    for p, _ in it:
        a = src(stem(p))
        for t in a[1:]: par[find(a[0])] = find(t)
    g = sorted({find(src(stem(p))[0]) for p, _ in it}); np.random.RandomState(0).shuffle(g)
    c = np.cumsum([int(round(f * len(g))) for f in (.75, .05, .10)]); w = {x: 'train' if i < c[0] else 'val' if i < c[1] else 'cal' if i < c[2] else 'test' for i, x in enumerate(g)}
    R = {k: [] for k in ('train', 'val', 'cal', 'test')}
    for q in it: R[w[find(src(stem(q[0]))[0])]].append(q)
    return R

def pairs(name):
    d = f'{S}/test/{name}_tp/{name}_tp'; g = {re.sub('_gt$', '', stem(p)): p for p in ls(d + '/gt')}
    return [(p, None) for p in ls(f'{S}/test/{name}_au/{name}_au')], [(p, g[stem(p)]) for p in ls(d + '/forged') if stem(p) in g]

INV = {}
def load(it):
    im = np.asarray(Image.open(it[0]).convert('RGB')); h, w = im.shape[:2]
    if it[1] is None: return im, np.zeros((h, w), np.uint8)
    m = Image.open(it[1]).convert('L'); m = m if m.size == (w, h) else m.resize((w, h), Image.NEAREST); m = np.asarray(m) > 127
    return im, (~m if INV.get(os.path.dirname(it[1])) else m).astype(np.uint8)

R = casia(); raw = {k: (len(v), sum(m is not None for _, m in v)) for k, v in R.items()}
def spl(v): return [q for q in v if q[1] is None], [q for q in v if q[1] is not None and '_D_' in os.path.basename(q[0])]
SETS = {'train': spl(R['train']), 'val': spl(R['val'] + R['cal']), 'test': spl(R['test']), 'columbia': pairs('columbia'), 'dso1': pairs('dso'), 'imd2020': pairs('imd20'), 'isfd_test': T.items('test'),
        'casia_all': tuple(sum((spl(R[k])[j] for k in ('train', 'val', 'cal', 'test')), []) for j in (0, 1))}      # ISFD networks never saw CASIA, so all its splices can be used
r = SETS['val'][0]; SETS['val'] = ([r[i] for i in sorted(np.random.default_rng(0).permutation(len(r))[:400])], SETS['val'][1])
for n, (a, f) in SETS.items():
    if n == 'isfd_test': continue
    ok = [q for q in f if load(q)[1].any()] if n in ('train', 'val', 'test') else f; SETS[n] = (a, ok)      # a mask with no marked pixel cannot be scored
    fr = [load(q)[1].mean() for q in ok[::max(1, len(ok) // 25)]]
    if np.median(fr) > .5: INV[os.path.dirname(ok[0][1])] = True; fr = [1 - x for x in fr]
    T.log(f'SET {n}: {len(a)} authentic, {len(ok)} spliced (dropped {len(f) - len(ok)} empty masks), median mask {np.median(fr):.3f}, inverted {bool(INV.get(os.path.dirname(ok[0][1])))}')
T.items = lambda s: SETS[s]; T.load = load

def part_a():
    for sd in (0, 1, 2):
        for k in ('unet_cnx', 'unet_r34', 'unet_r34_srm'):
            net = None
            for n in ('casia_all', 'columbia', 'dso1', 'imd2020'):
                p = f'{O}/cross/{k}_s{sd}__{n}.npz'
                if os.path.exists(p): continue
                if net is None: net = T.UNet(*T.MODELS[k]).to(T.DEV); net.load_state_dict(torch.load(f'{O}/{k}_s{sd}_best.pt', map_location=T.DEV, weights_only=True)); net.eval()
                t = time.time(); Q = T.evaluate(net, n); np.savez_compressed(p, **Q); T.log(f'CROSS ISFD->{n} {k}_s{sd} F1 {T.f1s(Q).mean():.3f} image AUC {T.auc(Q):.3f} {time.time()-t:.0f}s')
            del net; torch.mps.empty_cache()

def part_b():
    T.CROP = 256; T.MODELS['casia_cnx'] = T.MODELS['unet_cnx']; T.MODELS['casia_r34'] = T.MODELS['unet_r34']
    for k, sd in (('casia_cnx', 0), ('casia_r34', 0), ('casia_r34', 1), ('casia_r34', 2), ('casia_cnx', 1), ('casia_cnx', 2)):
        T.train(k, sd); p = f'{O}/cross/{k}_s{sd}__isfd_test.npz'
        if os.path.exists(p): continue
        net = T.UNet(*T.MODELS[k]).to(T.DEV); net.load_state_dict(torch.load(f'{O}/{k}_s{sd}_best.pt', map_location=T.DEV, weights_only=True))
        Q = T.evaluate(net, 'isfd_test'); np.savez_compressed(p, **Q); T.log(f'CROSS CASIA->ISFD {k}_s{sd} F1 {T.f1s(Q).mean():.3f} image AUC {T.auc(Q):.3f}'); del net; torch.mps.empty_cache()
