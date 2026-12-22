import json, re, random, collections, sys
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
sys.path.insert(0, A + "/code")
from scene_labels import caption_index
caps = caption_index("/projects/u6ye/fbots/frodobots_captions/train")
lab = json.load(open(A + "/scene_labels_frodobots_encoded.json"))["labels"]
enc = {k[:-5] for k in lab}
C = {k: v.lower() for k, v in caps.items() if k in enc}
def L(k): return lab[k + ".zarr"]
def show(name, pat, filt=lambda k: True, n=4):
    hits = [k for k, c in C.items() if re.search(pat, c) and filt(k)]
    cnt = collections.Counter(L(k) for k in hits).most_common(6)
    print("\n== %s: %d rides; current labels %s" % (name, len(hits), cnt))
    random.Random(0).shuffle(hits)
    for k in hits[:n]:
        m = re.search(pat, C[k]); s = max(0, m.start() - 70)
        print("   [%s] ...%s..." % (L(k), C[k][s:m.end() + 70].replace("\n", " ")))
notnight = lambda k: L(k) != "night"
show("dusk/evening/twilight/dimly lit/darkness/lit streetlights, not labelled night",
     r"\bdusk\b|evening|twilight|dimly lit|darkness|streetlights? (are |were )?(lit|illuminat|on\b)|artificial light", notnight, 8)
show("nightlife", r"nightlife")
show("station-ish labelled urban_other", r"station", lambda k: L(k) == "urban_other")
show("field of view", r"field of view|fields? of vision")
show("square paving", r"square (paving|tiles|stones|pavers|slabs)|square-shaped")
show("metropolitan", r"metropolitan")
