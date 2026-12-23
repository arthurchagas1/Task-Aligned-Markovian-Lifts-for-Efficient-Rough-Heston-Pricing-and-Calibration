#!/usr/bin/env bash
# Fetch the BL2 reference implementation of Bayer & Breneis (not redistributed: the
# upstream repository has no licence). Only needed to REBUILD the kernel rules
# (results/rules_*.npy are shipped). Pinned to the commit used in the paper.
source "$(dirname "$0")/env.sh"
DEST="${BB_REPO:-$ROOT/external/bb_approximations}"
if [ -f "$DEST/RoughKernel.py" ]; then stamp "BL2 code already present in $DEST"; exit 0; fi
git clone https://github.com/SimonBreneis/approximations_to_fractional_stochastic_volterra_equations "$DEST"
git -C "$DEST" checkout 985ef2b66ff75535965cf91361b56083819bef69
stamp "BL2 code ready in $DEST"
