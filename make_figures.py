"""Draws the six figures of the paper from the saved scores. Usage: ISFD_DIR=/path/to/ISFD python make_figures.py"""
import collections, csv, os
import cv2, matplotlib.pyplot as plt, matplotlib.patheffects as pe, numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
D = os.environ['ISFD_DIR']; os.makedirs('figures', exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
COL = {'PSCC-Net': '#8A8A8A', 'TruFor': '#C2570C', 'ResNet-34': '#6AAED6', 'ResNet-34 + SRM': '#3B8F7A', 'ConvNeXt-Tiny': '#123F73'}
LS = {'PSCC-Net': ':', 'TruFor': '-.', 'ResNet-34': '--', 'ResNet-34 + SRM': (0, (5, 1, 1, 1, 1, 1)), 'ConvNeXt-Tiny': '-'}
FILES = {'PSCC-Net': ['psccnet'], 'TruFor': ['trufor'], **{n: [f'{k}_s{s}' for s in range(3)] for n, k in (('ResNet-34', 'unet_r34'), ('ResNet-34 + SRM', 'unet_r34_srm'), ('ConvNeXt-Tiny', 'unet_cnx'))}}
S = {k: [dict(np.load(f'results/scores/{f}_test.npz')) for f in v] for k, v in FILES.items()}
META = {r['file']: r for r in csv.DictReader(open(D + '/metadata.csv'))}
rgb = lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
small = lambda a: cv2.resize(a, (640, int(640 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
mask = lambda s, f: (cv2.imread(f'{D}/{s}/mask/{f[:-4]}.png', 0) > 127).astype(np.uint8)
def bare(a): a.set(xticks=[], yticks=[]); [x.set_visible(False) for x in a.spines.values()]
def letters(ax): [a.text(-.16, 1.03, t, transform=a.transAxes, fontsize=10, weight='bold') for a, t in zip(ax, 'ab')]
def save(fig, n): fig.savefig(f'figures/ISFD_{n}.png'); plt.close(fig)
def f1(x): y = x['y'].astype(bool); hf, hb = x['hf'][y].astype(float), x['hb'][y].astype(float); tp = hf[:, 500:].sum(1); return dict(zip(x['name'][y], 2 * tp / np.maximum(tp + hb[:, 500:].sum(1) + hf.sum(1), 1)))
def pr(x):
    y = x['y'].astype(bool); hf, hb = x['hf'][y].astype(float), x['hb'][y].astype(float); tp, fp = (h[:, ::-1].cumsum(1)[:, ::-1] for h in (hf, hb))
    return (tp / hf.sum(1, keepdims=True)).mean(0), np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1).mean(0)

# 1. Examples: background, splice, mask
names = [f'ISFD_T_{q}.jpg' for q in ('0087', '0238', '0214', '0151', '0518')]
fig, ax = plt.subplots(3, 5, figsize=(7.1, 3.15), gridspec_kw=dict(wspace=.04, hspace=.05))
for j, n in enumerate(names):
    r = META[n]; s = r['split']
    for i, a in enumerate((rgb(f"{D}/{s}/real/{r['background']}"), rgb(f'{D}/{s}/fake/{n}'), mask(s, n) * 255)): ax[i, j].imshow(small(a), cmap='gray', vmin=0, vmax=255, aspect='auto'); bare(ax[i, j])
    ax[2, j].set_xlabel(f"{float(r['mask_area_pct']):.1f}% pasted", fontsize=8)
for i, t in enumerate(('Background', 'Splice', 'Mask')): ax[i, 0].set_ylabel(t, fontsize=8)
save(fig, 'examples')

# 2. Size and position of the pasted regions
heat, area = np.zeros((60, 90)), []
for r in META.values():
    if r['result'] == 'mask': g = mask(r['split'], r['file']); area.append(g.mean() * 100); heat += cv2.resize(g.astype(np.float32), (90, 60), interpolation=cv2.INTER_AREA)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]), layout='constrained')
ax[0].hist(area, bins=np.logspace(-2, 2, 33), color='#2F6B9A', edgecolor='white', lw=.4); ax[0].set_xscale('log'); top = ax[0].get_ylim()[1] * 1.12
ax[0].set(ylim=(0, top), xlim=(.008, 120), xlabel='Pasted area (% of image)', ylabel='Number of splices'); ax[0].set_xticks([.01, .1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100'])
for v in (1, 10): ax[0].axvline(v, ls=':', c='#6B6B6B', lw=1, ymax=.88)
for x, t in zip((.12, 3.2, 34), np.histogram(area, [0, 1, 10, 101])[0]): ax[0].text(x, top * .93, str(t), ha='center')
im = ax[1].imshow(heat / len(area) * 100, cmap='viridis', extent=[0, 100, 100, 0], aspect=2 / 3, vmin=0); ax[1].set(xlabel='Horizontal position (% of width)', ylabel='Vertical position (% of height)')
fig.colorbar(im, ax=ax[1], shrink=.85).set_label('Splices pasted here (%)'); letters(ax); save(fig, 'regions')

# 3. ROC curves (images) and precision-recall curves (pixels)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.5), layout='constrained'); g = np.linspace(0, 1, 301)
for k, v in S.items():
    t = np.mean([np.interp(g, *roc_curve(x['y'], x['score'], drop_intermediate=False)[:2]) for x in v], 0); t[0] = 0; lw = 2.2 if k == 'ConvNeXt-Tiny' else 1.5
    ax[0].plot(g * 100, t * 100, c=COL[k], ls=LS[k], lw=lw, label=f"{k} ({np.mean([roc_auc_score(x['y'], x['score']) for x in v]):.3f})")
    R, P = np.mean([pr(x) for x in v], 0) * 100; ax[1].plot(R, P, c=COL[k], ls=LS[k], lw=lw); ax[1].plot(R[500], P[500], 'o', c=COL[k], ms=5, mec='white', mew=.7)
ax[0].plot([0, 100], [0, 100], c='#BBBBBB', lw=.8, zorder=0); ax[0].set(xlabel='Authentic images labelled forged (%)', ylabel='Spliced images labelled forged (%)'); ax[1].set(xlabel='Pixel recall (%)', ylabel='Pixel precision (%)')
for a in ax: a.set(xlim=(-2, 102), ylim=(-2, 102), aspect='equal'); a.grid(alpha=.25, lw=.5)
fig.legend(loc='outside lower center', ncols=3, title='Detector (image AUC)', title_fontsize=8); letters(ax); save(fig, 'curves')

# 4. Confusion matrices at image score 0.5
fig, ax = plt.subplots(1, 5, figsize=(7.1, 1.95), layout='constrained', sharey=True)
for a, (k, v) in zip(ax, S.items()):
    m = np.mean([[[np.sum(((x['score'] > .5) == p) & (x['y'].astype(bool) == t)) for p in (0, 1)] for t in (0, 1)] for x in v], 0); q = m / m.sum(1, keepdims=True); a.imshow(q, cmap='Blues', vmin=0, vmax=1)
    for i in (0, 1):
        for j in (0, 1): a.text(j, i, f'{m[i, j]:.0f}\n{q[i, j] * 100:.0f}%', ha='center', va='center', color='white' if q[i, j] > .55 else 'black')
    bare(a); a.set_xticks([0, 1], ['Authentic', 'Forged']); a.set_yticks([0, 1], ['Authentic', 'Spliced']); a.tick_params(length=0); a.set_title(k, fontsize=8)
ax[0].set_ylabel('True class'); ax[2].set_xlabel('Predicted class'); save(fig, 'confusion')

# 5. Training curves
E = collections.defaultdict(dict)
for r in csv.DictReader(open('results/training_log.csv')): E[r['network'], int(r['run'])][int(r['epoch'])] = (float(r['training_loss']), float(r['val_pixel_f1']))
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.9), layout='constrained')
for k, n in (('unet_r34', 'ResNet-34'), ('unet_r34_srm', 'ResNet-34 + SRM'), ('unet_cnx', 'ConvNeXt-Tiny')):
    A = np.array([[E[k, s][e] for e in range(1, 21)] for s in range(3)])
    for j, a in enumerate(ax): a.plot(range(1, 21), A[:, :, j].T, c=COL[n], lw=.6, alpha=.45); a.plot(range(1, 21), A[:, :, j].mean(0), c=COL[n], ls=LS[n], lw=2, label=None if j else n)
ax[0].set(xlabel='Epoch', ylabel='Training loss', ylim=(0, None)); ax[1].set(xlabel='Epoch', ylabel='Validation pixel F1', ylim=(0, 1))
for a in ax: a.set_xticks([1, 5, 10, 15, 20])
fig.legend(loc='outside lower center', ncols=3); letters(ax); save(fig, 'training')

# 6. Example predictions, first run of each trained network
Z = np.load('results/prediction_maps_5_examples.npz'); ids = ('0214', '0238', '0246', '0242', '0144')
rows = [('Splice', None, None), ('True mask', None, None), ('PSCC-Net', 'psc', 'PSCC-Net'), ('TruFor', 'tru', 'TruFor'), ('ResNet-34', 'r34', 'ResNet-34'), ('ConvNeXt-Tiny', 'cnx', 'ConvNeXt-Tiny')]
fig, ax = plt.subplots(6, 5, figsize=(7.1, 6), gridspec_kw=dict(wspace=.04, hspace=.05)); F = {k: f1(v[0]) for k, v in S.items()}
for j, q in enumerate(ids):
    n = f'ISFD_T_{q}.jpg'
    for i, (t, k, m) in enumerate(rows):
        a = Z[k + q] if k else (rgb(f'{D}/test/fake/{n}') if i == 0 else mask('test', n) * 255); ax[i, j].imshow(small(a), cmap='gray', vmin=0, vmax=255, aspect='auto'); bare(ax[i, j])
        if k: ax[i, j].text(.97, .93, f'{F[m][n]:.2f}', transform=ax[i, j].transAxes, ha='right', va='top', color='white', path_effects=[pe.withStroke(linewidth=2, foreground='black')])
        if j == 0: ax[i, j].set_ylabel(t, fontsize=7)
save(fig, 'predictions')
