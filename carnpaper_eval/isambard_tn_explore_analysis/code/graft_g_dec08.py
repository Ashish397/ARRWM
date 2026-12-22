"""Write a NEW lean checkpoint = generator lean ckpt A with reverse_noiser taken from lean ckpt B (no file is modified)."""
import sys, torch
a, b, out = sys.argv[1:4]
A = torch.load(a, map_location="cpu", weights_only=False)
B = torch.load(b, map_location="cpu", mmap=True, weights_only=False)
print("A keys:", [k for k in A][:20]); print("B rn keys:", [k for k in B if "reverse" in k.lower()])
k = "reverse_noiser"
assert k in B, list(B)[:20]
print("A had", k, ":", k in A, "->", type(A.get(k)))
A[k] = {n: v.clone() for n, v in B[k].items()}
for extra in ("forward_noiser",):
    if extra in B and extra in A: print("keeping A's", extra)
torch.save(A, out); print("wrote", out)
