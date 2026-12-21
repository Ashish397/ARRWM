"""Direction-balanced, step-indexed training-window sampler (2026-12-11).

Replaces, for DMD training, the ride-level DistributedSampler + motion filters, which (measured on the 8-node
stationary run j9269556) caused three problems:
  1. the ride order restarted from the beginning at every launch / relaunch / resume (epoch 0, fixed seed, no
     position in the checkpoint), so relaunches and the rolling branch replayed the same rides;
  2. only the first 900 latents of each ride were ever loaded ([0:900] on every load);
  3. with 2,529 rides and 32 draws per step, each ride came round ~2.5x in 200 steps (more after the motion filter),
     and the motion filter starved reverse (6% -> 0.7% of windows).

Design (all choices deterministic functions of (seed, step, rank[, depth]) -> resume-safe, identical across arms):
  * every chunk of every training ride is labelled from the SAME 8-D tanh-PCA action code training uses
    (dataset.encode_z_actions_window): dim 0 throttle (+forward / -back), dim 1 steer (+right / -left), as in paper 1's
    direction census (utils/scan_directions.py). Priority: back > left/right > forward > stationary.
  * a candidate window = the 7 TRAINED chunks starting at chunk t of a ride (whole ride, not just its head); its class
    is the class holding >= ``min_chunks`` of its 7 chunks (rarest-first on ties). Windows of no class are unused.
  * each step the world's ranks are split into ~equal quotas over the 5 classes (forward, back, left, right,
    stationary), remainder rotating with the step; the slot order is shuffled per step.
  * within a class, windows are drawn by walking a shuffled list: every window is used once before any repeats
    ("sample less if already sampled"); rare classes (back) simply cycle faster. Successive passes use a different
    non-overlapping 7-chunk grid phase, so a pass never repeats footage and later passes re-cut it differently.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLASSES: Tuple[str, ...] = ("forward", "back", "left", "right", "stationary")
FWD, BACK, LEFT, RIGHT, STAT = range(5)
OTHER = -1
WIN_CHUNKS = 7


def block_seam_latents(attrs: dict, n_latent: int, head_drop: int = 0) -> np.ndarray:
    """Dataset-latent indices corrupted by the encoder's BLOCK SEAMS (found 2026-12-17; see docs/block_seams.md).

    Every FrodoBots zarr was encoded in blocks of ``video_block_size`` = 601 video frames with ``encode_stride`` = 600
    (30 s at 20 fps). Each block restarts the causal Wan encoder, so it begins with a 1-frame HEAD latent and all
    blocks are stored back to back: zarr latent ``B*k`` (B = ``expected_latents_per_full_block`` = 151, k >= 0) is a
    head latent and ``B*k + 1``, ``B*k + 2`` follow it from a cold encoder cache. Measured over 981 seams in 60 random
    training rides, spread relative to neighbours: head 0.56 (0.52-0.61), head+1 0.84, head+2 0.94, head+3 1.00
    (= control). Decoded, the head shows as a pale blue/green washed-out flash with a grid texture. Returns the sorted
    dataset indices (zarr index - ``head_drop``) of the THREE corrupt latents of every seam inside ``[0, n_latent)``.
    Raises if the attrs do not describe that block layout."""
    try:
        stride, vbs, B = int(attrs["encode_stride"]), int(attrs["video_block_size"]), int(attrs["expected_latents_per_full_block"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"block_seam_latents: zarr attrs lack the block layout ({e!r}); cannot place seams") from e
    if vbs != stride + 1 or B != 1 + (vbs - 1) // 4:
        raise ValueError(f"block_seam_latents: unexpected block layout stride={stride} block={vbs} latents/block={B}")
    z = np.arange(0, int(n_latent) + int(head_drop) + B, B, dtype=np.int64)
    d = np.concatenate([z, z + 1, z + 2]) - int(head_drop)
    return np.unique(d[(d >= 0) & (d < int(n_latent))])


def span_has_seam(bad: Optional[np.ndarray], lo: int, hi: int) -> bool:
    """True if any index of the sorted array ``bad`` lies in ``[lo, hi)``."""
    if bad is None or len(bad) == 0:
        return False
    j = int(np.searchsorted(bad, int(lo), side="left"))
    return j < len(bad) and int(bad[j]) < int(hi)
_RARITY = (BACK, LEFT, RIGHT, STAT, FWD)          # tie-break: rarest first
_PHASES = tuple((3 * p) % WIN_CHUNKS for p in range(WIN_CHUNKS))   # 0,3,6,2,5,1,4: all 7 grid phases


def chunk_classes(throttle: np.ndarray, steer: np.ndarray, active: float = 0.3, still: float = 0.1,
                  back_active: Optional[float] = None) -> np.ndarray:
    """Per-chunk class from the squashed tanh-PCA codes (dims 0, 1). Later assignments override earlier ones.
    ``back_active``: separate (lower) threshold for reverse, which is slow on these robots (census 2026-12-11: only
    0.08% of chunks have throttle < -0.3)."""
    back_active = active if back_active is None else float(back_active)
    t = np.asarray(throttle, dtype=np.float64)
    s = np.asarray(steer, dtype=np.float64)
    c = np.full(t.shape, OTHER, dtype=np.int8)
    c[(np.abs(t) < still) & (np.abs(s) < still)] = STAT
    c[t > active] = FWD
    c[s < -active] = LEFT
    c[s > active] = RIGHT
    c[t < -back_active] = BACK
    return c


def window_label(chunk_cls: Sequence[int], min_chunks: int = 4) -> int:
    counts = np.bincount(np.asarray(chunk_cls, dtype=np.int64)[np.asarray(chunk_cls) >= 0], minlength=5)
    best, best_n = OTHER, 0
    for c in _RARITY:
        if counts[c] >= min_chunks and counts[c] > best_n:
            best, best_n = c, int(counts[c])
    return best


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(k) & 0xFFFFFFFF for k in key]))


class DirectionWindowSampler:
    """Index of labelled windows + the deterministic (seed, step, rank) -> window rule."""

    def __init__(self, ride_chunk_classes: List[np.ndarray], *, seed: int, world: int, min_chunks: int = 4,
                 min_start_chunk: int = 0, tail_chunks: int = 0, ride_scene: Optional[Sequence[str]] = None,
                 scene_exclude: Sequence[str] = (), scene_shares: Optional[Dict[str, float]] = None,
                 planned_draws_per_class: Optional[int] = None, scene_max_uses: float = 1.0,
                 window_ok=None):
        """``ride_chunk_classes[i]``: per-chunk classes of ride i. A window starting at chunk t is indexed only if
        ``t >= min_start_chunk`` and ``t + tail_chunks <= n_chunks`` (geometry: room for the seed context before it
        and the loaded segment after it).

        Scene mixing (optional; user Dec-12: every scene represented counter-proportionally to its share of the data,
        probabilistic, no repeats; Dec-13: green kept down for the WHOLE run). ``ride_scene[i]`` is ride i's scene;
        windows of scenes in ``scene_exclude`` are dropped. SCENE-FIRST draws: the k-th draw of direction class c
        first picks a scene at random with fixed target probabilities (``scene_shares``: scene -> share; scenes not
        listed split the remaining share equally; renormalised over the scenes that have windows of class c), then
        takes that scene's next window from its own shuffled list (no window repeats before the scene's list is
        used up; later passes re-cut the footage on another grid phase). The mix is therefore the same at step 10 and
        step 1000. If ``planned_draws_per_class`` (draws of each direction class over the whole run) is given, a
        scene's share within class c is capped at ``scene_max_uses`` x (its windows of class c) / (planned draws), so
        no window is used more than ~``scene_max_uses`` times over the run (Dec-13 user: 3); the capped excess goes to the scenes WITHOUT an explicit share, in proportion to their
        targets (explicit shares, e.g. green, are held), or to all uncapped scenes if every one is explicit. (Dec-12 to Dec-13 the sampler instead reordered each pass by inverse frequency, which drifted back
        to the data mix as the small scenes ran out: run 3 green 18% -> 23.5%.) Direction balance is untouched
        (quotas are per direction class).

        ``window_ok(ride, t)`` (optional): extra index-time filter; windows for which it returns False are never
        indexed (used to drop windows whose loaded span touches an encoder block seam, docs/block_seams.md)."""
        self.seed, self.world, self.min_chunks = int(seed), int(world), int(min_chunks)
        self.ride_chunk_classes = ride_chunk_classes
        lists: Dict[Tuple[int, int], List[Tuple[int, int]]] = {(c, ph): [] for c in range(5) for ph in range(WIN_CHUNKS)}
        self.n_dropped_window_ok = 0
        for i, cc in enumerate(ride_chunk_classes):
            n = len(cc)
            for t in range(max(0, int(min_start_chunk)), n - WIN_CHUNKS + 1):
                if t + max(int(tail_chunks), WIN_CHUNKS) > n:
                    break
                if window_ok is not None and not window_ok(i, t):
                    self.n_dropped_window_ok += 1
                    continue
                lab = window_label(cc[t:t + WIN_CHUNKS], self.min_chunks)
                if lab >= 0:
                    lists[(lab, t % WIN_CHUNKS)].append((i, t))
        self.lists = {k: np.asarray(v, dtype=np.int64).reshape(-1, 2) for k, v in lists.items()}
        self.ride_scene = list(ride_scene) if ride_scene is not None else None
        self.scene_exclude = tuple(scene_exclude)
        self.scene_mode = self.ride_scene is not None
        self._scene_raw = None
        if self.scene_mode:
            if len(self.ride_scene) != len(ride_chunk_classes):
                raise ValueError(f"ride_scene has {len(self.ride_scene)} entries for {len(ride_chunk_classes)} rides")
            self._scene_raw = {k: v.copy() for k, v in self.lists.items()}
            kept = sorted({x for x in self.ride_scene if x not in self.scene_exclude})
            if not kept:
                raise ValueError("direction sampler: every scene is excluded")
            given = {str(k): float(v) for k, v in (scene_shares or {}).items()}
            bad = [k for k in given if k not in kept]
            if bad:
                raise ValueError(f"scene_shares names scene(s) {bad} that are excluded or have no rides (kept: {kept})")
            if any(v < 0 for v in given.values()) or sum(given.values()) > 1.0 + 1e-9:
                raise ValueError(f"scene_shares must be >= 0 and sum to <= 1 (got {given})")
            rest = [k for k in kept if k not in given]
            left = 1.0 - sum(given.values())
            if rest and left <= 0:
                raise ValueError(f"scene_shares leaves nothing for scenes {rest}")
            self.scene_names = kept
            self.scene_target = {k: given.get(k, left / len(rest) if rest else 0.0) for k in kept}
            # per (class, phase, scene) window lists; the class lists keep only kept scenes (census / fallbacks)
            self.scene_lists: Dict[Tuple[int, int, int], np.ndarray] = {}
            for (c, ph), v in list(self.lists.items()):
                sc = np.asarray([self.ride_scene[int(i)] for i in v[:, 0]], dtype=object)
                keep = np.asarray([x not in self.scene_exclude for x in sc], dtype=bool)
                self.lists[(c, ph)] = v[keep]
                for si, name in enumerate(kept):
                    self.scene_lists[(c, ph, si)] = v[sc == name].reshape(-1, 2)
            self.scene_sizes = {(c, si): [len(self.scene_lists[(c, ph, si)]) for ph in _PHASES]
                                for c in range(5) for si in range(len(kept))}
            self.planned_draws_per_class = int(planned_draws_per_class or 0)
            self.scene_max_uses = float(scene_max_uses)
            if self.scene_max_uses <= 0:
                raise ValueError(f"scene_max_uses must be > 0; got {scene_max_uses}")
            self.scene_p = {}
            for c in range(5):
                avail = np.asarray([sum(self.scene_sizes[(c, si)]) for si in range(len(kept))], dtype=np.float64)
                tgt = np.asarray([self.scene_target[n] if avail[si] > 0 else 0.0 for si, n in enumerate(kept)])
                explicit = np.asarray([n in given for n in kept], dtype=bool)
                p = tgt / tgt.sum() if tgt.sum() > 0 else tgt
                D = float(self.planned_draws_per_class)
                if D > 0 and p.sum() > 0:                     # water-fill: cap scenes that would repeat windows
                    cap = self.scene_max_uses * avail / D
                    fixed = np.zeros(len(p), dtype=bool)
                    for _ in range(len(p)):
                        over = (~fixed) & (p > cap + 1e-12)
                        if not over.any():
                            break
                        fixed |= over
                        p[over] = cap[over]                       # only the newly capped (held shares keep theirs)
                        free = ~fixed & (tgt > 0)
                        if (free & ~explicit).any():              # explicitly set shares stay put (Dec-13: green)
                            p[free & explicit] = np.minimum(tgt[free & explicit], cap[free & explicit])
                            fixed |= free & explicit
                            free = free & ~explicit
                        left = 1.0 - p[fixed].sum()
                        if not free.any() or left <= 0:
                            break                             # every scene capped: the run must repeat windows
                        p[free] = left * tgt[free] / tgt[free].sum()
                    p = p / p.sum()
                self.scene_p[c] = p
            self._scene_choice: Dict[int, np.ndarray] = {}
            self._scene_cum: Dict[int, np.ndarray] = {}
        self.class_sizes = {c: [len(self.lists[(c, ph)]) for ph in _PHASES] for c in range(5)}
        empty = [CLASSES[c] for c in range(5) if sum(self.class_sizes[c]) == 0]
        if empty:
            raise ValueError(f"direction sampler: no windows for class(es) {empty}"
                             + (f" (after excluding scenes {list(self.scene_exclude)})" if self.scene_mode else ""))

    def scene_census(self, draws_per_class: Optional[int] = None) -> str:
        """Target share per scene, its windows, and (given the expected number of draws per direction class over the
        run) how many times each scene's windows would be cycled -- > 1 means footage is re-cut / reused."""
        if not self.scene_mode:
            return "scene mixing off"
        names = sorted({n for n in self.ride_scene})
        cb = {n: 0 for n in names}
        for v in self._scene_raw.values():
            for i in v[:, 0]:
                cb[self.ride_scene[int(i)]] += 1
        draws_per_class = draws_per_class or self.planned_draws_per_class or None
        lines = ["scene mixing: SCENE-FIRST draws at fixed target shares (stationary over the run); excluded: "
                 + ", ".join(self.scene_exclude)
                 + (f"; capped at {self.scene_max_uses:g} uses per window over {self.planned_draws_per_class} draws per "
                    "direction class" if self.planned_draws_per_class else ""),
                 "  scene         windows  target   effective share (mean over direction classes)"
                 + ("   max passes over its windows" if draws_per_class else "")]
        for n in names:
            if n not in self.scene_names:
                lines.append(f"  {n:<12} {cb[n]:>9}  excluded")
                continue
            si = self.scene_names.index(n)
            eff = float(np.mean([self.scene_p[c][si] for c in range(5)]))
            row = f"  {n:<12} {cb[n]:>9}  {100 * self.scene_target[n]:5.1f}%  {100 * eff:6.1f}%"
            if draws_per_class:
                cyc = max(draws_per_class * self.scene_p[c][si] / max(1, sum(self.scene_sizes[(c, si)]))
                          for c in range(5))
                row += f"   {cyc:8.2f}"
            lines.append(row)
        return "\n".join(lines)

    # ---- quotas ---------------------------------------------------------------------------------------------
    def _extras(self, step: int) -> List[int]:
        r = self.world % 5
        return [(step * r + j) % 5 for j in range(r)]

    def quotas(self, step: int) -> List[int]:
        q = [self.world // 5] * 5
        for c in self._extras(step):
            q[c] += 1
        return q

    def _cum_before(self, step: int, c: int) -> int:
        """Draws of class c in steps [0, step)."""
        base, r = self.world // 5, self.world % 5
        full, rem = divmod(int(step), 5)
        n = base * int(step) + r * full          # over any 5 consecutive steps every class is an extra exactly r times
        for s in range(full * 5, int(step)):
            n += self._extras(s).count(c)
        return n

    def slots(self, step: int) -> np.ndarray:
        q = self.quotas(step)
        sl = np.concatenate([np.full(q[c], c, dtype=np.int64) for c in range(5)])
        return _rng(self.seed, 0x51075, step).permutation(sl)

    # ---- draws ----------------------------------------------------------------------------------------------
    def _scene_of_draw(self, c: int, k: int) -> Tuple[int, int]:
        """Scene-first mode: (scene index, m) for the k-th draw of class c, m = draws of that scene in class c before
        it. Choices come in fixed blocks of a seeded stream -> a pure function of (seed, c, k) (resume-safe)."""
        B = 4096
        ch = self._scene_choice.get(c)
        while ch is None or len(ch) <= k:
            n = 0 if ch is None else len(ch)
            blk = _rng(self.seed, 0x5CE4E, c, n // B).choice(len(self.scene_names), size=B, p=self.scene_p[c])
            ch = blk if ch is None else np.concatenate([ch, blk])
            oh = np.zeros((len(ch), len(self.scene_names)), dtype=np.int64)
            oh[np.arange(len(ch)), ch] = 1
            self._scene_choice[c] = ch
            self._scene_cum[c] = np.cumsum(oh, axis=0) - oh          # draws of each scene strictly before k
        si = int(ch[k])
        return si, int(self._scene_cum[c][k, si])

    def _walk(self, sizes: List[int], m: int) -> Tuple[int, int, int]:
        """m-th draw over phase lists of these sizes -> (pass q, phase position p, index within the list)."""
        q, rem = divmod(int(m), sum(sizes))
        p = 0
        while rem >= sizes[p]:
            rem -= sizes[p]
            p += 1
        return q, p, rem

    def _candidate(self, c: int, k: int, j: int = 0) -> Tuple[int, int]:
        """k-th draw of class c (j = fallback offset within the same pass list)."""
        if self.scene_mode:
            si, m = self._scene_of_draw(c, k)
            q, p, rem = self._walk(self.scene_sizes[(c, si)], m)
            arr = self.scene_lists[(c, _PHASES[p], si)]
            perm = _rng(self.seed, 0xC1A55, c, 1000 + si, q * WIN_CHUNKS + p).permutation(len(arr))
            i, t = arr[perm[(rem + j) % len(arr)]]
            return int(i), int(t)
        sizes = self.class_sizes[c]
        cyc = sum(sizes)
        q, rem = divmod(int(k), cyc)
        p = 0
        while rem >= sizes[p]:
            rem -= sizes[p]
            p += 1
        ph = _PHASES[p]
        arr = self.lists[(c, ph)]
        perm = self._perm(c, ph, q * WIN_CHUNKS + p, len(arr))
        i, t = arr[perm[(rem + j) % len(arr)]]
        return int(i), int(t)

    def _perm(self, c: int, ph: int, key: int, n: int) -> np.ndarray:
        """The pass order of list (c, ph) (no scene mixing)."""
        return _rng(self.seed, 0xC1A55, c, key).permutation(n)

    def _scheduled(self, step: int, rank: int) -> Tuple[int, int, int, int]:
        sl = self.slots(step)
        c = int(sl[int(rank)])
        k = self._cum_before(step, c) + int((sl[:int(rank)] == c).sum())
        i, t = self._candidate(c, k)
        return c, k, i, t

    def _pass_list(self, c: int, k: int) -> np.ndarray:
        sizes = self.class_sizes[c]
        rem = int(k) % sum(sizes)
        p = 0
        while rem >= sizes[p]:
            rem -= sizes[p]
            p += 1
        return self.lists[(c, _PHASES[p])]

    def _fallbacks(self, step: int, rank: int, c: int, k: int):
        j = 1
        if self.scene_mode:
            # keep the drawn scene (the mix) first: any of its class-c windows over all grid phases; only if none of
            # those is usable, widen to the whole class list (a tiny scene can lack a valid window at this depth)
            si, _ = self._scene_of_draw(c, k)
            own = np.concatenate([self.scene_lists[(c, ph, si)] for ph in _PHASES]).reshape(-1, 2)
            for _ in range(min(512, 4 * len(own))):
                pick = int(_rng(self.seed, 0xFA11, step, rank, j).integers(len(own)))
                yield int(own[pick][0]), int(own[pick][1])
                j += 1
        arr = self._pass_list(c, k)
        while True:
            pick = int(_rng(self.seed, 0xFA11, step, rank, j).integers(len(arr)))
            yield int(arr[pick][0]), int(arr[pick][1])
            j += 1

    def assign(self, step: int, valid=None, max_tries: int = 4096) -> List[Tuple[int, int, int]]:
        """All ranks' windows for this generator step, collision-free: valid scheduled windows are kept; a rank whose
        scheduled window is invalid (``valid(ride, t)`` False, e.g. too early in the ride for this step's depth --
        rank-uniform) takes a random window of its class from the same pass list that no other rank holds (review
        2026-12-11 #2). Deterministic: every rank computes the same assignment."""
        sch = [self._scheduled(step, r) for r in range(self.world)]
        taken = {(i, t) for c, k, i, t in sch if valid is None or valid(i, t)}
        out = []
        for r, (c, k, i, t) in enumerate(sch):
            if valid is None or valid(i, t):
                out.append((c, i, t))
                continue
            for n, (i2, t2) in enumerate(self._fallbacks(step, r, c, k)):
                if (i2, t2) not in taken and valid(i2, t2):
                    taken.add((i2, t2))
                    out.append((c, i2, t2))
                    break
                if n >= max_tries:
                    raise RuntimeError(f"direction sampler: no valid {CLASSES[c]} window for step {step} rank {r}")
        return out

    def candidates(self, step: int, rank: int, valid=None):
        """This rank's assigned window, then (only if loading it fails locally) further random windows of the same
        class that no rank was assigned this step."""
        asg = self.assign(step, valid)
        c, i, t = asg[int(rank)]
        yield c, i, t
        taken = {(a[1], a[2]) for a in asg}
        _, k, _, _ = self._scheduled(step, rank)
        for i2, t2 in self._fallbacks(step + 0x10000000, rank, c, k):
            if (i2, t2) not in taken and (valid is None or valid(i2, t2)):
                taken.add((i2, t2))
                yield c, i2, t2

    def draw(self, step: int, rank: int, valid=None) -> Tuple[int, int, int]:
        """-> (class, ride index, trained-window start chunk) for this (generator step, rank)."""
        return self.assign(step, valid)[int(rank)]

    def window_chunk_classes(self, ride: int, t: int) -> np.ndarray:
        return np.asarray(self.ride_chunk_classes[ride][t:t + WIN_CHUNKS])

    def census(self) -> str:
        tot = {c: sum(self.class_sizes[c]) for c in range(5)}
        allc = np.concatenate([np.asarray(x) for x in self.ride_chunk_classes]) if self.ride_chunk_classes else np.zeros(0)
        lines = [f"rides {len(self.ride_chunk_classes)}  chunks {len(allc)}"]
        for c in range(5):
            lines.append(f"  {CLASSES[c]:<10} chunks {int((allc == c).sum()):>9} ({100 * float((allc == c).mean()):5.2f}%)"
                         f"  windows(all phases) {tot[c]:>8}  per pass ~{tot[c] / WIN_CHUNKS:9.0f}")
        lines.append(f"  {'other':<10} chunks {int((allc == OTHER).sum()):>9} ({100 * float((allc == OTHER).mean()):5.2f}%)")
        return "\n".join(lines)


def label_rides(dataset, metas: List[dict], npb: int = 3, active: float = 0.3, still: float = 0.1,
                back_active: Optional[float] = None, return_codes: bool = False):
    """Per-chunk classes for every ride, from the exact action codes training uses."""
    out, codes = [], []
    for m in metas:
        n = int(m["n_latent_frames"])
        path = m["zarr_path"]
        if path not in dataset._attrs_by_path:      # pylint: disable=protected-access
            from pathlib import Path
            path = str(Path(path).resolve())
        z = dataset.encode_z_actions_window(path, n, 0, n).numpy()   # [n, 8] squashed, constant within a chunk
        zc = z[::npb][: n // npb]
        out.append(chunk_classes(zc[:, 0], zc[:, 1], active, still, back_active))
        if return_codes:
            codes.append(zc[:, :2].astype(np.float32))
    return (out, codes) if return_codes else out
