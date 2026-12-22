"""Per-chunk drift events in saved 60 s eval rollouts (Dec-09; user: is drift on/off per chunk, how often?).
d_k = ||mu_k - mu_real|| / ||sd_real|| per committed chunk (analyse_long.py mean_dist); step = d_k - d_{k-1}.
Noise scale = 1.4826 * MAD of steps (all rides). An EVENT = a chunk whose step exceeds 3x noise AND the rise persists
(d stays above d_{k-1} + 2x noise for the next 2 chunks). Reports event rate per chunk, gaps, and how much of the
total 0-30 s drift rise is carried by event chunks."""
import glob, sys, numpy as np, torch
D = sys.argv[1]; S = []
for f in sorted(glob.glob(f'{D}/*_long.pt')):
    r = torch.load(f, map_location='cpu', weights_only=False)
    rs = r['real_std']; d = ((r['mean'] - r['real_mean']).norm(dim=1) / rs.norm()).numpy()
    tv = (r['tv'] / r['real_tv']).numpy(); S.append((r['context_id'], d, tv))
steps = np.concatenate([np.diff(d) for _, d, _ in S]); sig = 1.4826 * np.median(np.abs(steps - np.median(steps)))
print(f'{D.split("/")[-1]}: {len(S)} rides, {len(S[0][1])} chunks each (0.75 s); step noise scale {sig:.4f}')
for lo, hi, lab in [(0, 40, '0-30 s'), (0, 80, '0-60 s')]:
    ev_all, n_all, share, gaps, ev_rides = 0, 0, [], [], []
    for cid, d, _ in S:
        st = np.diff(d[lo:hi]); ev = []
        for k in range(len(st)):
            j = lo + k + 1
            if st[k] > 3 * sig and all(d[min(j + m, len(d) - 1)] > d[j - 1] + 2 * sig for m in (1, 2)): ev.append(j)
        ev_all += len(ev); n_all += len(st); ev_rides.append(len(ev))
        rise = max(1e-9, st[st > 0].sum()); share.append(sum(max(0, d[j] - d[j - 1]) for j in ev) / rise)
        gaps += list(np.diff(ev))
    print(f'  {lab}: event chunks {ev_all}/{n_all} = {100*ev_all/n_all:.1f}% per chunk | events per ride median {np.median(ev_rides):.0f} '
          f'[{np.percentile(ev_rides,10):.0f}-{np.percentile(ev_rides,90):.0f}] | median gap {np.median(gaps) if gaps else float("nan"):.0f} chunks '
          f'| share of upward drift carried by event chunks median {100*np.median(share):.0f}%')
# burstiness without thresholds: share of total upward movement in the top 10% / 20% of chunks (0-30 s)
top = []
for _, d, _ in S:
    st = np.clip(np.diff(d[:40]), 0, None); s = np.sort(st)[::-1]; T = max(s.sum(), 1e-9)
    top.append((s[:4].sum() / T, s[:8].sum() / T))
top = np.array(top); print(f'  0-30 s: top 10% of chunks carry {100*np.median(top[:,0]):.0f}% of upward drift, top 20% carry {100*np.median(top[:,1]):.0f}% (median over rides; uniform would be 10%/20%)')
