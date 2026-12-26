"""PSNR and SSIM of each splice against its own background: whole image, inside the mask, and at least 16 pixels outside it."""
import csv, os, cv2, numpy as np
D = os.environ['ISFD_DIR']; K = np.ones((33, 33), np.uint8); psnr = lambda e: 10 * np.log10(65025 / max(e, 1e-9))
def ssim(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32); G = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = G(a), G(b); va = G(a * a) - ma * ma; vb = G(b * b) - mb * mb; c = G(a * b) - ma * mb
    return ((2 * ma * mb + 6.5025) * (2 * c + 58.5225)) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))
rows = []
for r in csv.DictReader(open(D + '/metadata.csv')):
    if r['result'] != 'mask' or not r['background']: continue
    s = r['split']
    if not os.path.exists(f"{D}/{s}/real/{r['background']}"): continue      # 26 backgrounds are not part of the release
    a = cv2.imread(f"{D}/{s}/fake/{r['file']}"); b = cv2.imread(f"{D}/{s}/real/{r['background']}")
    g = cv2.imread(f"{D}/{s}/mask/{r['file'][:-4]}.png", 0) > 127
    if b.shape != a.shape: b = cv2.resize(b, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    e = (cv2.absdiff(a, b).astype(np.float32) ** 2).mean(2); out = ~(cv2.dilate(g.astype(np.uint8), K) > 0)
    q = ssim(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)); o = out.any()
    rows.append([r['file'], s, r['mask_area_pct'], psnr(e.mean()), psnr(e[g].mean()), psnr(e[out].mean()) if o else np.nan, q.mean(), q[g].mean(), q[out].mean() if o else np.nan])
print(len(rows), 'pairs; medians (PSNR whole, inside, outside; SSIM whole, inside, outside):', np.nanmedian(np.array([x[3:] for x in rows], float), 0).round(3))
w = csv.writer(open('matched_pair_quality.csv', 'w', newline='')); w.writerow('file split area psnr psnr_in psnr_out ssim ssim_in ssim_out'.split()); w.writerows(rows)
