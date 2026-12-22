"""Per-chunk drift events v2 (Dec-09). Three signals per committed chunk k (0.75 s):
  colour   c_k = ||mu_k - mu_real|| / ||sd_real||                     (analyse_long mean_dist)
  texture  t_k = |log(tv_k / tv_real)|                               (distance of texture energy from real, either direction)
  struct   s_k = (1 - cos(last frame k-1, first frame k)) / median within-chunk (1 - cos) of chunk k   (boundary jump vs normal motion)
EVENT at k: colour/texture step c_k - c_{k-1} > 3 x noise (1.4826 MAD of all steps); structure s_k > 3. No persistence rule.
After an event at k, the next chunk is: AGAIN (another event at k+1), HOLD (level kept within 1 noise of the new level),
or BACK (falls by > 1 noise). Base rate = event rate per chunk; clustering = P(event at k+1 | event at k) / base rate."""
import glob, sys, numpy as np, torch
D, LO, HI = sys.argv[1], 1, 40          # chunks 1..39 = 0-30 s
C, T, S = [], [], []
for f in sorted(glob.glob(f'{D}/*_long.pt')):
    r = torch.load(f, map_location='cpu', weights_only=False)
    C.append(((r['mean'] - r['real_mean']).norm(dim=1) / r['real_std'].norm()).numpy())
    T.append(np.abs(np.log((r['tv'] / r['real_tv']).numpy())))
    z = r['committed'][:HI + 1].float()                     # [K,3,16,60,104]
    z = z - z.mean(dim=(3, 4), keepdim=True); z = z.flatten(3)  # remove per-channel mean (colour) -> structure only
    z = z / z.norm(dim=2, keepdim=True).clamp_min(1e-8)
    def dis(a, b): return 1 - (a * b).sum(-1).mean(-1)      # mean over channels of 1-cos
    within = torch.stack([dis(z[:, 0], z[:, 1]), dis(z[:, 1], z[:, 2])]).mean(0)          # [K]
    bound = torch.cat([torch.tensor([np.nan]), dis(z[:-1, 2], z[1:, 0])])                  # [K]
    S.append((bound / within.clamp_min(1e-6)).numpy())
def analyse(name, X, step_mode):
    if step_mode:
        st = np.concatenate([np.diff(x[:HI]) for x in X]); sig = 1.4826 * np.median(np.abs(st - np.median(st)))
        ev = [np.r_[False, np.diff(x[:HI + 1]) > 3 * sig] for x in X]       # ev[j]: event at chunk j
    else:
        sig = 1.0; ev = [np.nan_to_num(x[:HI + 1]) > 3.0 for x in X]
    n = tot = again = hold = back = 0; base_k = 0
    for x, e in zip(X, ev):
        for j in range(LO, HI):
            tot += 1; base_k += e[j]
            if e[j]:
                n += 1
                if e[j + 1]: again += 1
                elif step_mode and x[j + 1] < x[j] - sig: back += 1
                else: hold += 1
    base = base_k / tot
    top = []
    if step_mode:
        for x in X:
            s = np.sort(np.clip(np.diff(x[:HI]), 0, None))[::-1]; top.append(s[:8].sum() / max(s.sum(), 1e-9))
    print(f'  {name:9} event rate {100*base:4.1f}% per chunk | after an event: again {100*again/max(n,1):3.0f}%  '
          f'hold {100*hold/max(n,1):3.0f}%  back {100*back/max(n,1):3.0f}%  (n={n}) | clustering x{(again/max(n,1))/max(base,1e-9):.1f}'
          + (f' | top 20% of chunks carry {100*np.median(top):.0f}% of the rise' if top else ''))
print(f'{D.split("/")[-1]}: {len(C)} rides, chunks 1-39 (0-30 s)')
analyse('colour', C, True); analyse('texture', T, True); analyse('structure', S, False)
