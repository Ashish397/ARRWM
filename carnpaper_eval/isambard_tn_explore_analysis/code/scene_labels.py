"""Scene class per FrodoBots ride from its InternVL3-8B caption (Dec-12, user: bound parks to 10-20 % of training).

The caption (first 32 s of the ride) names the setting early ("The scene unfolds in a spacious, open plaza ...").
A ride whose caption mentions night is "night" (excluded from training). Otherwise its class is the class of the
FIRST place word in the caption. "path/trail/walkway" is ambiguous (park paths
dominate weunz, but plazas and campuses have paved paths too): it counts as green only when the caption also has a
green word, otherwise it is skipped and the next place word decides. Keyword labels are noisy and describe only the
first 32 s of a ride; they are a sampling prior, not ground truth.

CLI:  python -m utils.scene_labels <encoded_root> <caption_root> <out.json>
writes {"labels": {zarr_basename: class}, "counts": {...}, "rules": ...}.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from collections import Counter
from typing import Dict, Optional

SCENES = ("green", "plaza", "campus", "residential", "street", "urban_other", "indoor", "night", "unknown")
EXCLUDED = ("night", "unknown")       # never drawn for training (user Dec-12: no night rides; unlabelled rides)
_NIGHT = r"\bnight\b|\bnights\b|nighttime|night-time|after dark"
# "dimly lit / darkness" alone is often overcast daylight; it counts as night only together with artificial lighting
_DIM = r"dimly lit|darkness|dark sky"
_ARTIFICIAL = r"artificial light|streetlights? (are |were )?(lit|on\b|illuminat)|illuminated by (street|artificial|lamp)"

_PLACES = [  # (scene, regex); order irrelevant -- the earliest match in the caption wins
    ("green", r"\bparks?\b|parkland|\bgardens?\b|playground|\bfields?\b|meadow|\blawns?\b|forest|woods|woodland"),
    ("plaza", r"plaza|\bsquare\b(?!\s*(tiles|paving|stones|pavers|slabs|grid|pattern))|piazza|courtyard"),
    ("campus", r"campus|university|school|college"),
    ("residential", r"residential|\bhouses?\b|\bhomes?\b|neighbou?rhood|apartment|high-rise"),
    ("street", r"\bstreets?\b|\broads?\b|sidewalk|pavement|footpath|\balley|intersection|crosswalk|highway|overpass"
               r"|underpass|\bbridges?\b|tunnel"),
    ("urban_other", r"office|commercial|business district|industrial|warehouse|factory|construction|parking lot"
                    r"|car park|parking area|\b(train |bus |metro |railway )?stations?\b|bus stop|\bmetro\b|\btram|waterfront|harbou?r|marina|\bpier\b|dock"
                    r"|promenade|stadium|\bmarket|\bshops?\b|storefront|shopping|\bmall\b"),
    ("indoor", r"\bindoors?\b|hallway|lobby|inside a building|underground (car )?park(ing)?|\bgarage"),
]
_PATH = r"\btrails?\b|\bpath(way)?s?\b|walkway"
_GREENWORD = r"\bparks?\b|parkland|\bgardens?\b|\bgrass|\blawns?\b|forest|woods|meadow|greenery|vegetation|shrubs|bushes"


def scene_of(caption: str) -> str:
    c = caption.lower()
    if re.search(_NIGHT, c) or (re.search(_DIM, c) and re.search(_ARTIFICIAL, c)):
        return "night"
    hits = []
    for scene, pat in _PLACES:
        m = re.search(pat, c)
        if m:
            hits.append((m.start(), scene))
    m = re.search(_PATH, c)
    if m and re.search(_GREENWORD, c):
        hits.append((m.start(), "green"))
    if not hits:
        return "unknown"
    return min(hits)[1]


def caption_index(caption_root: str) -> Dict[str, str]:
    """ride timestamp (zarr basename stem) -> first-chunk caption text."""
    out = {}
    for f in glob.glob(os.path.join(caption_root, "*", "*", "*InternVL3_8B.json")):
        try:
            d = json.load(open(f))
            out[str(d["ride_id"]).split("_")[-1]] = d["chunks"][0]["chunk_caption"]
        except Exception:
            continue
    return out


def build(encoded_root: str, caption_root: str) -> Dict[str, str]:
    caps = caption_index(caption_root)
    labels = {}
    for z in sorted(os.listdir(encoded_root)):
        if not z.endswith(".zarr"):
            continue
        cap = caps.get(z[:-5])
        labels[z] = scene_of(cap) if cap is not None else "unknown"
    return labels


def load_labels(path: str) -> Dict[str, str]:
    d = json.load(open(path))
    lab = d["labels"] if "labels" in d else d
    bad = sorted({v for v in lab.values() if v not in SCENES})
    if bad:
        raise ValueError(f"scene labels {path}: unknown classes {bad}")
    return lab


def inverse_frequency_note() -> str:
    return ("windows are weighted 1 / (number of windows of their scene in the same direction list); "
            f"scenes {EXCLUDED} are not drawn")


if __name__ == "__main__":
    enc, cap, out = sys.argv[1:4]
    lab = build(enc, cap)
    cnt = Counter(lab.values())
    json.dump({"labels": lab, "counts": dict(cnt), "encoded_root": enc, "caption_root": cap,
               "rules": "utils/scene_labels.py scene_of (first place word; path counts as green only with a green word)"},
              open(out, "w"), indent=0)
    n = len(lab)
    print(f"{n} rides -> {out}")
    for s in SCENES:
        print(f"  {s:12s} {cnt.get(s, 0):5d}  {100 * cnt.get(s, 0) / max(1, n):5.1f}%")
