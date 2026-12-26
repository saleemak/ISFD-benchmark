"""Train and test the three baselines, three runs each. Set ISFD_DIR and ISFD_OUT first (see README)."""
import isfd_train as T
for seed in (0, 1, 2):
    for key in ('unet_r34', 'unet_r34_srm', 'unet_cnx'):
        T.train(key, seed)
