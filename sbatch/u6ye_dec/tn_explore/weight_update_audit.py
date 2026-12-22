"""Checkpoint weight-update audit (CPU, mmap). usage: weight_update_audit.py A.pt B.pt  (A earlier, B later)

For each module:
  * bf16 modules with fp32 masters (generator via state['optimizer'], fake_score via state['fake_optimizer']):
      - fraction of MASTER elements changed per |w| bucket (expect ~100 % in every bucket),
      - median |delta master| (expect ~ lr * optimizer steps),
      - rounding consistency: saved bf16 weight == round(master) (expect 100 %);
  * fp32 modules (CARN F/G, pixel GAN head): fraction changed per bucket (expect ~100 %);
  * frozen modules (action_critic, pixel_gan VGG trunk): must be bit-identical.
Prints PASS/FAIL per check. Exit code 1 on any FAIL.
"""
import sys

import torch

EDGES = [0, 1e-4, 1e-3, 1e-2, 1e9]


def buckets(w):
    a = w.abs()
    return [((a >= EDGES[i]) & (a < EDGES[i + 1])) for i in range(len(EDGES) - 1)]


def frac_changed(xa, xb, mag):
    d = xa != xb
    out = []
    for m in buckets(mag):
        n = int(m.sum())
        out.append((n, float(d[m].float().mean()) if n else float("nan")))
    return out


class Acc:
    """Streaming per-|w|-bucket changed counts + a bounded random sample of |delta| for the median (low memory)."""
    def __init__(self):
        self.n = [0] * (len(EDGES) - 1); self.c = [0] * (len(EDGES) - 1); self.samp = []
        self.g = torch.Generator().manual_seed(0)

    def add(self, a, b):
        a = a.flatten(); b = b.flatten()
        if a.numel() > 50000:                     # fixed random sample per tensor (login-node CPU budget)
            idx = torch.randint(0, a.numel(), (50000,), generator=self.g)
            a, b = a[idx], b[idx]
        a = a.float(); b = b.float()
        d = a != b
        for i, m in enumerate(buckets(a)):
            self.n[i] += int(m.sum()); self.c[i] += int((d & m).sum())
        k = min(a.numel(), 20000)
        idx = torch.randint(0, a.numel(), (k,), generator=self.g)
        self.samp.append((b[idx] - a[idx]).abs())

    def rows(self):
        return [(n, (c / n) if n else float("nan")) for n, c in zip(self.n, self.c)]

    def median(self):
        return float(torch.cat(self.samp).median()) if self.samp else float("nan")


def report(name, rows, need, fails):
    for (n, f), lo, hi in zip(rows, EDGES[:-1], EDGES[1:]):
        if n == 0:
            continue
        ok = f >= need or n < 64
        print(f"   {name:28s} |w| in [{lo:.0e},{hi:.0e}): n={n:>11,d} changed {100 * f:6.2f}%  {'ok' if ok else 'FAIL'}")
        if not ok:
            fails.append(f"{name} bucket [{lo:g},{hi:g}) changed {100 * f:.2f}% < {100 * need:.0f}%")


def flat(sd):
    return {k: v for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point()}


def main(pa, pb):
    A = torch.load(pa, map_location="cpu", mmap=True, weights_only=False)
    B = torch.load(pb, map_location="cpu", mmap=True, weights_only=False)
    fails = []
    print(f"steps: A={A.get('step')}  B={B.get('step')}")
    for mod, optkey in (("generator", "optimizer"), ("fake_score", "fake_optimizer")):
        sa, sb = flat(A.get(mod, {})), flat(B.get(mod, {}))
        if mod == "generator":      # the generator optimizer also owns the action projections (saved under own keys)
            for extra in ("action_projection", "action_token_projection"):
                sb.update({f"{extra}.{k}": v for k, v in flat(B.get(extra, {}) or {}).items()})
        ma = (A.get(optkey) or {}).get("fp32_master"); mb = (B.get(optkey) or {}).get("fp32_master")
        print(f"== {mod}: {len(sb)} tensors; fp32 masters in checkpoint: A={ma is not None} B={mb is not None}")
        if mb is None:
            fails.append(f"{mod}: no fp32_master in {optkey} of B")
            continue
        # masters are indexed by the optimizer's param order; match them to state-dict tensors by shape+rounding
        keys = list(sb.keys())
        by_shape = {}
        for k in keys:
            by_shape.setdefault(tuple(sb[k].shape), []).append(k)
        n_cons = n_tot = 0; mb_used = {}
        gidx = torch.Generator().manual_seed(1)
        used = set()
        for idx, m in mb.items():
            cands = [k for k in by_shape.get(tuple(m.shape), []) if k not in used]
            mf = m.flatten()
            pick = torch.randint(0, mf.numel(), (min(mf.numel(), 4096),), generator=gidx)
            mr = mf[pick].to(torch.bfloat16)
            hit = None
            for k in cands:                       # cheap fingerprint first, then a full check on the single match
                if torch.equal(mr, sb[k].flatten()[pick].to(torch.bfloat16)):
                    hit = k if torch.equal(m.to(sb[k].dtype), sb[k]) else None
                    if hit is not None:
                        break
            n_tot += 1
            if hit is not None:
                n_cons += 1; used.add(hit)
        print(f"   rounding consistency (saved bf16 == round(master)): {n_cons}/{n_tot} tensors  "
              f"{'ok' if n_cons == n_tot else 'FAIL'}")
        if n_cons != n_tot:
            fails.append(f"{mod}: {n_tot - n_cons} masters do not round to a saved weight")
        if ma is None:
            print("   (A has no masters: master-change check skipped)")
            continue
        acc = Acc()
        for idx, m in mb.items():
            if idx in ma and ma[idx].shape == m.shape:
                acc.add(ma[idx], m)
        report(f"{mod} fp32 MASTERS", acc.rows(), 0.9, fails)
        print(f"   median |delta master| = {acc.median():.3e}")
    for mod in ("forward_noiser", "reverse_noiser"):
        sa, sb = flat(A.get(mod, {})), flat(B.get(mod, {}))
        if not sb:
            continue
        acc = Acc()
        for x in sb:
            if x in sa and sa[x].shape == sb[x].shape:
                acc.add(sa[x], sb[x])
        print(f"== {mod} (fp32)"); report(mod, acc.rows(), 0.9, fails)
    pa_, pb_ = flat(A.get("pixel_gan", {})), flat(B.get("pixel_gan", {}))
    if pb_:
        head = [x for x in pb_ if x.startswith("head.") and x in pa_]
        vgg = [x for x in pb_ if x.startswith("features.") and x in pa_]
        if head:
            acc = Acc()
            for x in head:
                acc.add(pa_[x], pb_[x])
            print("== pixel_gan head (fp32)"); report("pixel_gan head", acc.rows(), 0.9, fails)
        moved = sum(int((pa_[x] != pb_[x]).sum()) for x in vgg)
        print(f"== pixel_gan VGG (frozen): moved elements = {moved}  {'ok' if moved == 0 else 'FAIL'}")
        if moved:
            fails.append("pixel_gan VGG moved")
    ca, cb = flat(A.get("action_critic", {})), flat(B.get("action_critic", {}))
    if cb:
        moved = sum(int((ca[x] != cb[x]).sum()) for x in cb if x in ca)
        print(f"== action_critic (frozen): moved elements = {moved}  {'ok' if moved == 0 else 'FAIL'}")
        if moved:
            fails.append("action_critic moved")
    print("\nRESULT:", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  FAIL:", f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
