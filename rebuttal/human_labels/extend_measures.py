#!/usr/bin/env python3
"""Add the two replacement clips (clip_061, clip_062) to the flow/SIFT chunk caches of analysis/flow/clip_offset.py
(originals kept as *.60clips.json) and rebuild the per-chunk measure table for all 62 clips with
clip_vs_command.collect(). Writes analysis/flow/clip_vs_command_chunks_62.csv; the 60-clip csv is left as it was."""
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

FLOW = Path(__file__).resolve().parent.parent / "analysis/flow"
sys.path.insert(0, str(FLOW))
from clip_offset import HL, clip_flow, clip_sift  # noqa: E402
import clip_vs_command  # noqa: E402

cv2.setNumThreads(1)
man = pd.read_csv(HL / "clips/manifest.csv")
for name, fn in (("clip_flow_chunks.json", clip_flow), ("clip_sift_chunks.json", clip_sift)):
    cache = json.load(open(FLOW / name))
    for _, r in man[~man["clip"].isin(cache)].iterrows():
        c, out = fn(r)
        cache[c] = out
        print(name, c, len(out))
    json.dump(cache, open(FLOW / name, "w"))
D = clip_vs_command.collect()
D.to_csv(FLOW / "clip_vs_command_chunks_62.csv", index=False)
print(D["clip"].nunique(), len(D))
