import sys, json
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2 as pb
ds = datastore.DataStore(); ds.open_for_scan(sys.argv[1])
keys = sys.argv[2].split(",")
rows = []
while True:
    d = ds.scan_data()
    if d is None: break
    r = pb.Record(); r.ParseFromString(d)
    if r.WhichOneof("record_type") != "history": continue
    h = {it.key or "/".join(it.nested_key): it.value_json for it in r.history.item}
    st = h.get("_step")
    sel = {k: h[k] for k in h if any(k.endswith(x) for x in keys)}
    if sel: rows.append((st, sel))
for st, sel in rows:
    print(st, " ".join(f"{k.split('/')[-1]}={float(json.loads(v)):.4g}" for k, v in sorted(sel.items()) if v not in ("NaN",)))
