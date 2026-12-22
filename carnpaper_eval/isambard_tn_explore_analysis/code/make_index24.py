# Dec-15: 24-ride eval index = the 8 moving rides + 11 more moving held-out rides (face-checked) + 5 stationary (face-checked)
import json
A = "/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis"
src = json.load(open(A + "/bundles/evalset_dec12_index.json"))
cand = json.load(open(A + "/out/evalset_dec12/candidates.json")); cand = cand["rows"] if isinstance(cand, dict) else cand
byid = {r["context_id"]: r for r in cand}; byid.update({r["context_id"]: r for r in src["rows"]})
MOVING = ["fb-green-20240320214048", "fb-green-20240320070849", "fb-plaza-20240502103852", "fb-plaza-20240315005637",
          "fb-campus-20240320064102", "fb-residential-20240328053605", "fb-street-20240323065916", "fb-street-20240407024024",
          "fb-residential-20240405021047", "fb-residential-20240405062944", "fb-green-20240312054705", "fb-green-20240417121604",
          "fb-plaza-20240405024837", "fb-residential-20240325030824", "fb-residential-20240404152201", "fb-residential-20240408001250",
          "fb-street-20240301022827", "fb-street-20240304100126", "fb-street-20240406171107"]
STATIONARY = ["fb-campus-20240315080830", "fb-plaza-20240304015256", "fb-green-20240319135623", "fb-campus-20240317063610",
              "fb-urban_other-20240502010603"]
hold = {l.strip() for l in open("/scratch/u6ye/as1748.u6ye/ARRWM/configs/holdout_rides_run2.txt") if l.strip() and not l.startswith("#")}
rows = []
for c in MOVING + STATIONARY:
    r = byid[c]; assert r["zarr"] in hold, (c, "not held out")
    rows.append(r)
out = {k: v for k, v in src.items() if k != "rows"}
out["panel_id"] = "abl24-dec15"
out["selection"] = ("19 moving + 5 stationary held-out FrodoBots rides from the Dec-12 scene-stratified picks; faces check: Dec-12 review "
                    "for evalset rows, Dec-15 review of seed sheets for the rest (rejected for people: campus 20240307092450, "
                    "campus 20240327034026, plaza 20240319041253, plaza 20240324083829)")
out["moving"] = MOVING; out["stationary"] = STATIONARY; out["rows"] = rows
json.dump(out, open(A + "/bundles/abl24_dec15_index.json", "w"), indent=1)
print(len(rows), "rows, all held out of run 2")
