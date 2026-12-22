# Dump scalar history from an offline wandb run to a JSONL (one record per logged row).
import sys, json, glob
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2 as pb
run_dir, out = sys.argv[1], sys.argv[2]
f = glob.glob(run_dir + "/*.wandb")[0]
ds = datastore.DataStore(); ds.open_for_scan(f)
n = 0
with open(out, "w") as fo:
    while True:
        try:
            data = ds.scan_data()
        except AssertionError:
            break
        if data is None: break
        r = pb.Record(); r.ParseFromString(data)
        if r.WhichOneof("record_type") != "history": continue
        row = {}
        for it in r.history.item:
            k = it.key or "/".join(it.nested_key)
            try: v = json.loads(it.value_json)
            except Exception: continue
            if isinstance(v, (int, float)): row[k] = v
        fo.write(json.dumps(row) + "\n"); n += 1
print("rows", n)
