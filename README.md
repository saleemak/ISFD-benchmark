# ISFD benchmark

Code and results for the paper on ISFD, the Image Splicing Forgery Dataset. This repository holds no dataset images except the few shown in `figures/`.

- Spliced images, masks and metadata (public): https://doi.org/10.5281/zenodo.25659740
- Authentic images (on request): https://doi.org/10.5281/zenodo.25659801
- Paper: reference to be added after publication

![Examples from ISFD](figures/ISFD_examples.png)

## Results on the ISFD test set

| Detector | Trained on ISFD | Pixel F1 | Image AUC |
|---|---|---|---|
| PSCC-Net (256 x 256 input) | no | 0.385 | 0.679 |
| TruFor (full size) | no | 0.641 | 0.801 |
| U-Net, ResNet-34 | yes | 0.585 ± 0.026 | 0.803 ± 0.016 |
| U-Net, ResNet-34 + SRM filters | yes | 0.571 ± 0.004 | 0.772 ± 0.005 |
| U-Net, ConvNeXt-Tiny | yes | 0.844 ± 0.014 | 0.974 ± 0.006 |

The test set has 145 spliced and 286 authentic images. Pixel F1 is the mean over spliced images at threshold 0.5. Trained networks are given as the mean ± standard deviation of three runs.

## Set-up

Python 3.12. The results were made on an Apple M5 MacBook Air with PyTorch's MPS device. Without it, the code runs on the CPU.

```
pip install -r requirements.txt
export ISFD_DIR=/path/to/ISFD        # folder with both dataset zips unzipped into it
export ISFD_OUT=/path/to/output      # weights, scores and log are written here
```

## Files

| File | What it does |
|---|---|
| `isfd_train.py` | networks, training and scoring |
| `train_baselines.py` | trains and tests the three baselines, three runs each |
| `eval_trufor.py`, `eval_psccnet.py` | published detectors without retraining |
| `isfd_robust.py` | JPEG, resizing, blur and noise tests |
| `isfd_cross.py`, `run_cross.py` | cross-dataset tests; set `SPLICE_DIR` as well |
| `matched_pair_quality.py` | PSNR and SSIM of each splice against its background |
| `make_figures.py` | draws the paper's figures from the saved scores |
| `results/` | result tables, the training log and per-image scores |

Each file in `results/scores/` holds, for every test image, its name, image score, label (`y`, true for spliced), and two 1,000-bin histograms of the predicted probability: `hf` for pasted pixels and `hb` for all others. All pixel measures can be computed from these.

## Other code

TruFor and PSCC-Net are not included. Get their code and weights from their authors, and follow their licences.

## Licence

The code is under the MIT licence. The spliced images, masks and metadata are under CC BY-NC 4.0. The authentic images are under the ISFD Research Licence (non-commercial academic research and teaching). The images in `figures/` are for viewing only.
