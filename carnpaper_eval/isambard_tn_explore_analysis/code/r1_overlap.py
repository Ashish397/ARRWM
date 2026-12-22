import torch, json, re, sys
m = torch.load("analysis/.dmd_weunz_manifest_min69.pt", weights_only=False)
print(type(m), (list(m.keys())[:5] if isinstance(m, dict) else len(m)))
def paths(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield str(k); yield from paths(v)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from paths(v)
    else:
        yield str(o)
s = " ".join(p for p in paths(m) if "zarr" in p or re.search(r"20\d{12}", p))
print("example:", s[:300])
hold = {l.strip() for l in open("configs/holdout_rides.txt") if l.strip() and not l.startswith("#")}
rows = json.load(open(sys.argv[1]))["rows"]
eight = ["fb-green-20240320214048", "fb-green-20240320070849", "fb-plaza-20240502103852", "fb-plaza-20240315005637",
         "fb-campus-20240320064102", "fb-residential-20240328053605", "fb-street-20240323065916", "fb-street-20240407024024"]
for r in rows:
    if not r.get("zarr"):
        continue
    ts = r["zarr"].replace(".zarr", "")
    inman = ts in s; inhold = any(ts in h for h in hold)
    mark = "* " if r["context_id"] in eight else "  "
    print(f"{mark}{r['context_id']:34s} in run-1 manifest: {inman}  in holdout: {inhold}  => trained on: {inman and not inhold}")
