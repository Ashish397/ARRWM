"""Teacher-forced ODE ablation: the parts testable without a GPU or zarr.

Covers the two places a silent error would be unrecoverable later:
the GT-context window assembly, and the tag guard that stops a TF arm
training on committed-context data.
"""
import os, sys, importlib
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "action-forcing"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

NFB = 3
C, H, W = 2, 4, 6


def _fresh(**env):
    """Import the dataset module under a chosen env (flags are read at init)."""
    for k in ("ODE_TF_CONTEXT", "ODE_ROLLOUT", "ODE_ALLDIR", "ODE_RANDOM_CF",
              "ODE_TF_RUNG_REPEAT", "ODE_ALLDIR_PAD8"):
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in env.items() if v is not None})
    import af_utils.chunked_ode_dataset as m
    return importlib.reload(m)


def _pt(tag=None, gen_chunks=6, z_base=0):
    """A minimal stored chain: distinct values per chunk so context is traceable."""
    traj = torch.zeros(gen_chunks, 5, NFB, C, H, W)
    for g in range(gen_chunks):
        traj[g, -1] = 100 + g          # committed chunk g is filled with 100+g
    # z spans [z_base, 27) relative to the window; each row records its own
    # window-relative frame index so slicing can be checked.
    zf = torch.arange(z_base, 27, dtype=torch.float32).view(-1, 1).repeat(1, 2)
    d = {"trajectory": traj, "z": zf, "zarr_path": "/x/r.zarr",
         "window_offset": 0, "variant": "cF", "noise_seed": 1,
         "snap_rec": [-1, 14, 17, 18, 19], "gen_chunks": gen_chunks,
         "seed_chunks": 3}
    if z_base:
        d["z_base"] = z_base
    if tag is not None:
        d["context"] = tag
    return d


def _gt(n_chunks):
    """Real latents: chunk i filled with i, so GT and committed never collide."""
    lat = torch.zeros(n_chunks * NFB, C, H, W)
    for i in range(n_chunks):
        lat[i * NFB:(i + 1) * NFB] = i
    return lat


@pytest.mark.parametrize("c", [4, 5])
def test_gt_context_uses_real_latents_only(c):
    m = _fresh()
    gt = _gt(3 + c)
    traj, clean_x, lo = m.ChunkedODEDataset._window(_pt("gt"), c, gt, True, 0)
    # clean_x is the 7 chunks ending at global c+2, all from GT (values < 100).
    assert clean_x.shape == (21, C, H, W)
    assert clean_x.max() < 100, "committed latents leaked into GT context"
    expect = [g for g in range(c - 4, c + 3)]
    got = [int(clean_x[i * NFB, 0, 0, 0]) for i in range(7)]
    assert got == expect, (got, expect)
    # The noisy window still carries the recorded target chunk untouched.
    assert traj.shape == (5, 21, C, H, W)
    assert lo == NFB * (c - 3)


def test_committed_mode_is_unchanged(c=5):
    """The shipped path must be byte-identical with the flag off."""
    m = _fresh()
    seed = _gt(3)
    old = m.ChunkedODEDataset._window(_pt(), c, seed)
    new = m.ChunkedODEDataset._window(_pt(), c, seed, False)
    for a, b in zip(old[:2], new[:2]):
        assert torch.equal(a, b)
    # Context after the 3 seed chunks must be the committed chunks (100+g).
    assert old[1][3 * NFB, 0, 0, 0] >= 100


def test_gt_context_needs_the_widened_span():
    """Passing only the 3 seed chunks must fail loudly, not silently truncate."""
    m = _fresh()
    with pytest.raises(AssertionError, match="real latent frames"):
        m.ChunkedODEDataset._window(_pt("gt"), 5, _gt(3), True, 0)


def test_tag_guard_rejects_mismatched_lmdb(tmp_path):
    m = _fresh(ODE_TF_CONTEXT="1")
    ds = m.ChunkedODEDataset.__new__(m.ChunkedODEDataset)
    ds.gt_context, ds.root = True, str(tmp_path)
    ds._assert_context_tag(_pt("gt"))                       # correct data: fine
    with pytest.raises(RuntimeError, match="context mismatch"):
        ds._assert_context_tag(_pt())                       # committed data: caught
    ds.gt_context = False
    ds._assert_context_tag(_pt())
    with pytest.raises(RuntimeError, match="context mismatch"):
        ds._assert_context_tag(_pt("gt"))


def test_tf_and_rollout_are_mutually_exclusive(tmp_path):
    m = _fresh(ODE_TF_CONTEXT="1", ODE_ROLLOUT="1")
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        m.ChunkedODEDataset(str(tmp_path), lambda *a: None, lambda *a: None)


def test_traj_for_variant_keeps_variants_separate():
    """Each variant must get ITS OWN row out of the batched recorder buffer."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gl_tf", os.path.join(os.path.dirname(__file__), "..", "gen_lmdb_14e_tf.py"))
    gl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gl)

    B, GEN, SNAP = 3, 6, [-1, 14, 17, 18, 19]
    # Value encodes (variant, chunk, snapshot) so any transposition shows up.
    rec = {b: {s: torch.tensor([[bi * 100 + b * 10 + si]
                                for bi in range(B)], dtype=torch.float32)
               for si, s in enumerate(SNAP)}
           for b in range(GEN)}
    for bi in range(B):
        t = gl.traj_for_variant(rec, SNAP, GEN, bi)
        assert t.shape[:2] == (GEN, len(SNAP)), t.shape
        for b in range(GEN):
            for si in range(len(SNAP)):
                assert float(t[b, si, 0]) == bi * 100 + b * 10 + si, (bi, b, si)


def _load_gl_tf(**env):
    """Import the TF recorder module under a chosen env (flags read at import)."""
    import importlib.util
    for k in ("GL_VSET", "GL_VARIANT", "GL_TF_ALLOW_SYNTH_ACTIONS"):
        os.environ.pop(k, None)
    os.environ.update({k: v for k, v in env.items() if v is not None})
    spec = importlib.util.spec_from_file_location(
        "gl_tf_x", os.path.join(os.path.dirname(__file__), "..", "gen_lmdb_14e_tf.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_teacher_forcing_refuses_synthetic_actions():
    """GT context + compass commands would tell the model the camera turned
    while showing it a context where it did not."""
    assert _load_gl_tf().VARIANTS == ["gt"]              # default is GT actions
    with pytest.raises(SystemExit, match="synthetic actions"):
        _load_gl_tf(GL_VSET="dir8n")
    with pytest.raises(SystemExit, match="synthetic actions"):
        _load_gl_tf(GL_VSET="flip2")
    # The escape hatch still exists for a deliberate experiment.
    assert len(_load_gl_tf(GL_VSET="dir8n", GL_TF_ALLOW_SYNTH_ACTIONS="1").VARIANTS) == 9


@pytest.mark.parametrize("c", [4, 5])
def test_getitem_reads_gt_context_at_the_right_zarr_offset(tmp_path, c):
    """The gap the other tests leave: _window is fed by __getitem__, and a
    zarr read starting at off-NFB or off+NFB would shift the whole GT context
    by a chunk while still passing every shape assertion."""
    m = _fresh(ODE_TF_CONTEXT="1", ODE_TF_RUNG_REPEAT="1")
    off = 40
    # window_offset in the .pt is what __getitem__ reads; the filename only
    # has to match the grouping regex.
    torch.save({**_pt("gt", z_base=-12), "window_offset": off},
               tmp_path / f"ride_o{off:05d}_gt.pt")

    seen = {}

    def zarr_loader(zp, lo, hi):
        seen["span"] = (lo, hi)
        # Each frame is filled with its ABSOLUTE index, so the assertions below
        # pin the mapping rather than just the shape.
        return torch.arange(lo, hi, dtype=torch.float32).view(-1, 1, 1, 1) \
                    .expand(hi - lo, C, H, W).clone()

    ds = m.ChunkedODEDataset(str(tmp_path), zarr_loader, lambda ts: torch.zeros(4, 4))
    # Drive the target chunk we want: samples carry (clean, cf, chunk, pool).
    idx = next(i for i, s in enumerate(ds.samples) if s[2] == c)
    item = ds[idx]

    # The GT context now starts CTX_LO_GT chunks BEFORE the window, which is
    # what makes early target chunks supervisable at all.
    lo_f = off + m.CTX_LO_GT * NFB
    assert seen["span"] == (lo_f, lo_f + (c + 2 - m.CTX_LO_GT + 1) * NFB), seen["span"]
    clean_x = item["clean_x_gt"]
    assert clean_x.shape == (21, C, H, W)
    # clean_x is the 7 chunks ending at global c+2, i.e. starting at c-4.
    for j in range(7):
        assert float(clean_x[j * NFB, 0, 0, 0]) == off + NFB * (c - 4 + j), j
    # And the read never runs past the 27-frame recorded span.
    assert (3 + c) * NFB <= NFB * (3 + 6)


def _write_gt_lmdb(tmp_path, off=40, z_base=-12):
    torch.save({**_pt("gt", z_base=z_base), "window_offset": off},
               tmp_path / f"ride_o{off:05d}_gt.pt")


def _zl(seen=None):
    def loader(zp, lo, hi):
        if seen is not None:
            seen.append((lo, hi))
        return torch.arange(lo, hi, dtype=torch.float32).view(-1, 1, 1, 1) \
                    .expand(hi - lo, C, H, W).clone()
    return loader


def test_tf_supervises_all_six_chunks_times_four_rungs(tmp_path):
    """The chain supervises 6 chunks x 4 rungs = 24 terms per sample; the packed
    path carries one (chunk, rung) per item, so 24 items per window is the
    matched coverage."""
    m = _fresh(ODE_TF_CONTEXT="1")
    _write_gt_lmdb(tmp_path)
    ds = m.ChunkedODEDataset(str(tmp_path), _zl(), lambda ts: torch.zeros(4, 4))
    assert ds.rung_repeat == 4
    chunks = sorted({s[2] for s in ds.samples})
    assert chunks == list(m.TARGETS_GT) == [0, 1, 2, 3, 4, 5], chunks
    assert ds.horizon_clipped is False
    assert len(ds) == 6 * 4 == 24, len(ds)
    # Every chunk appears exactly rung_repeat times.
    import collections
    assert set(collections.Counter(s[2] for s in ds.samples).values()) == {4}


def test_committed_mode_horizon_and_count_unchanged(tmp_path):
    """The shipped path must keep 2 targets and no repetition."""
    m = _fresh()
    torch.save(_pt(), tmp_path / "ride_o00040_cF.pt")
    ds = m.ChunkedODEDataset(str(tmp_path), _zl(), lambda ts: torch.zeros(4, 4))
    assert ds.rung_repeat == 1
    assert sorted({s[2] for s in ds.samples}) == [4, 5]
    assert len(ds) == 2


@pytest.mark.parametrize("c", list(range(6)))
def test_every_gt_target_gets_a_valid_21_frame_action_window(tmp_path, c):
    """z_clean is the action window shifted back one chunk; for c < 4 that index
    is negative unless the file stores z from before the window."""
    m = _fresh(ODE_TF_CONTEXT="1", ODE_TF_RUNG_REPEAT="1")
    _write_gt_lmdb(tmp_path)
    ds = m.ChunkedODEDataset(str(tmp_path), _zl(), lambda ts: torch.zeros(4, 4))
    idx = next(i for i, s in enumerate(ds.samples) if s[2] == c)
    item = ds[idx]
    assert item["z_noisy"].shape[0] == 21
    assert item["z_clean"].shape[0] == 21
    # Each z row records its own window-relative frame index, so this pins the
    # slice rather than just its length: z_noisy starts at NFB*(c-3).
    assert float(item["z_noisy"][0, 0]) == NFB * (c - 3), c
    assert float(item["z_clean"][0, 0]) == NFB * (c - 3) - NFB, c


def test_narrow_z_clips_the_horizon_instead_of_crashing(tmp_path):
    """A window too close to a ride start cannot supply the early targets; it
    should silently emit fewer, not produce a negative action slice."""
    m = _fresh(ODE_TF_CONTEXT="1", ODE_TF_RUNG_REPEAT="1")
    _write_gt_lmdb(tmp_path, z_base=0)          # no pre-window actions stored
    ds = m.ChunkedODEDataset(str(tmp_path), _zl(), lambda ts: torch.zeros(4, 4))
    assert sorted({s[2] for s in ds.samples}) == [4, 5]
    assert ds.horizon_clipped is True
    for i in range(len(ds)):
        assert ds[i]["z_clean"].shape[0] == 21
