# Anonymous, resumable download of the two remaining candidate weight sets (no token, no telemetry).
import time, sys
from huggingface_hub import snapshot_download
ROOT = "/home/ashish/ARRWM_data/panel64_candidates_dec19/weights"
for rid, d in [("acvlab/ABot-World-0-5B-LF", "ABot-World-0-5B-LF"),
               ("Efficient-Large-Model/SANA-WM_streaming", "SANA-WM_streaming")]:
    t = time.time()
    p = snapshot_download(rid, local_dir=f"{ROOT}/{d}", token=False, max_workers=4)
    print(f"DL_DONE {rid} -> {p} in {time.time() - t:.0f}s", flush=True)
print("DL_ALL_DONE", flush=True)
