"""Cross-dataset tests. SPLICE_DIR holds CASIA v2, Columbia, DSO-1 and IMD2020 (folder layout: see isfd_cross.py).
Part A: trained on ISFD, tested on the others. Part B: trained on CASIA v2 splices, tested on ISFD."""
import isfd_cross as X
X.part_a(); X.part_b()
