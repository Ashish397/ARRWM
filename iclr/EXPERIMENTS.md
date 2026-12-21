# Evaluation experiment log

Last updated: 2026-09-24 04:18 BST

## Final v2 rerun (author-approved sources)

- The author-approved replacement set is now locked. Ego4D uses the seven
  selected files from review rounds 2--4 plus the retained `bristol-05`
  context; Sekai replaces the rejected views with Cheongju, Krakow, and
  Yerevan; SpatialVID uses the eight clean official `clip.mp4` sources.
- `grids/eval/panel32_locked_v2.json` is the authoritative manifest (SHA-256
  `9ca345b15b3fbdd2ed8e272065a67306b2d981aca1afe478aa5c533005444261`).
  Canonical extraction passes for 32/32 contexts at 33 frames, 20 Hz,
  832x480, with every model beginning generation immediately after the same
  source frame 32.
- The rerun replaces ten contexts for every row and the eight corrected
  SpatialVID inputs for every row. ODE and all DMD ablations are included.
  The provisional clean-SpatialVID Matrix-Game audit is complete locally at
  72/72: every conditioning frame is visible and all media/action fields pass,
  but five rollouts are black by six seconds and twelve by 30 seconds. These
  are not admitted as final model failures until the same-input/same-seed
  Isambard run establishes whether the collapse is cross-device consistent.
  Multi-timepoint inspection of two affected rollouts shows a visible matched
  start followed by progressive black masking/collapse, not an all-black input
  or failed video encode.
  The adapter has also been checked against the untouched released
  Matrix-Game commit `71c3cd7f741311f8100f6cf9cde942b6c1378d11` and its
  universal distilled configuration. The vendor streaming path replaces the
  action over one three-latent-frame block at a time; repeating a held command
  produces exactly the same 753-frame keyboard/mouse tensors as the batch
  runner for all nine commands. Contract tests pass locally and on Isambard
  (3/3). The runner now fails closed unless universal mode, three latent
  frames per block, four keyboard dimensions, both action channels, yaw
  magnitude 0.1, and an exact checkpoint key load all hold. A matched H100
  output comparison is still required before black states are classified as
  final model outcomes.
  The 72 local files are isolated at
  `panel32_v2_stage/cross_device/matrixgame2_rtx5090/` on Isambard and cannot
  be mistaken for final fleet outputs.
- Expected Isambard use is about 19.5 node-hours; 24 node-hours is the
  retry/headroom budget. The queue is deliberately capped at 30 four-GPU
  holders: the 27 oldest elements in arrays `6835312`, `6835313`, and
  `6835999`, plus `6836438_[0-2]`. The other 33 newly submitted elements were
  cancelled before allocation. One process per GPU is the maximum.
- `squeue -r` confirms exactly 30 individual holder elements remain pending;
  Slurm's ordinary display compresses these into four array rows. Pending
  holders have consumed no node-hours. The local RTX 5090 is being used only
  for provisional Matrix-Game work while the Isambard queue is idle. Those
  outputs are admitted only if an identical H100 job agrees on media validity,
  control outcome, and evaluation flags; otherwise the complete final row is
  taken from Isambard so device-dependent outputs are never mixed silently.
  At 04:12--04:16 BST, the eight oldest holders started. Seven are generating
  separate LingBot command rows and one is running the first four-way H100
  corrected-conjuration batch after completing the seed/reuse stage. The
  remaining 22 holders stay queued; no additional holders have been added.
- The minWM adapter has been re-audited against the released pose generator.
  DMD uses eight native seed latents (source frames 4--32), ODE uses four
  (frames 20--32), and both begin generation after the same frame-32 boundary.
  Common left maps to the release's `j`/negative-yaw pose and common right to
  `l`/positive yaw inside the generation input; output names and scores are
  never relabelled. The runner now also matches the release's rotate-then-local-
  translate update for diagonal commands and rejects unknown commands. All 20
  local and Isambard pose-contract tests pass for both native seed lengths.
  Because this corrected the diagonal pose order, the 56 previously reused
  diagonal videos (plus sidecars) were removed from each of the v2 minWM DMD
  and ODE rows. They will be regenerated on H100 rather than silently mixed
  with the corrected runner. Final acceptance additionally requires the
  measured CoTracker/PCA preflight to show positive throttle and yaw response
  for both minWM rows.
- Corrected conjuration will be run on all 4,320 final videos. The accepted
  14-context subset is already staged for audit; generated replacement
  contexts are added only after strict generation validation. The local 5090
  is now processing the 1,890 unchanged-video subset in an isolated audit
  directory. All 1,890 manifest paths are present after fetching the 126
  DreamX payloads that the first local stage had represented only by relative
  symlinks. A matched-device check on 110 identical-video records found 20
  disagreements in per-window proposal counts between RTX 5090 and H100. The
  local audit was therefore stopped at 436/1,890 and is quarantined as a
  diagnostic only. All final conjuration records, review sheets, decisions,
  and rates will come from H100; no local detector record will be reused.
- `iclr/rollout_videos/` now contains exactly the 32 approved v2 ground-truth
  timelines. Eighteen sources cover the full 45-second request; shorter
  published clips contain only the real frames available. All 32 hashes and
  media records pass, with maximum encoded boundary-frame MAE 4.18. The prior
  folder is recoverably archived as
  `iclr/rollout_videos_superseded_v1_20260924/`.
- Only the Evaluation section, Evaluation appendix material, metric tables,
  generated figures, and their captions will be edited from the final report.
  Numerically stale claims elsewhere in the manuscript will be listed below
  for author action, not silently changed.

## Current objective

Run the complete balanced evaluation on the author-approved v2 panel. Seven
Ego4D and three Sekai replacements are locked, and the clean SpatialVID
sources replace the symbol-bearing inputs. All affected generations must pass
the strict frame-32, native-context, action-adapter, duration, and provenance
gates before metrics are admitted.
The eight SpatialVID sources have been replaced by their official clean
`clip.mp4` counterparts; the symbol-bearing `output.mp4` inputs are excluded
from v2 generation and aggregation.

## Locked protocol

- FrodoBots pilot clips: `u31`, `u04`, `a20`, `m30`, `m38`, `m89`, `m128`,
  and `b36`. This is a deterministic subsample of the preregistered 32 clips,
  not a performance-selected subset.
- Each clip is evaluated under `F`, `FR`, `R`, `BR`, `B`, `BL`, `L`, `FL`,
  and `N`, giving 72 rollouts per model in the pilot.
- Every model starts generation immediately after the same source-video
  frame 32. Models retain the longest native context they support.
- Our model receives nine latent seed frames (source pixel frames 0--32),
  minWM DMD receives eight (frames 4--32), minWM ODE receives frames 20--32,
  all native one-image models, including YUME, receive frame 32.
- minWM left/right yaw is corrected to the common convention. Output and
  action checks must pass before any metric result is accepted.
- Failed or invalid generations are recorded; they are not silently removed.
- The final non-FrodoBots sources are visibly outdoors. Ego4D, Sekai, and
  SpatialVID acquisition is limited to individually addressable sample or
  preview clips; no full dataset or full archive was downloaded. Exactly eight
  visually verified outdoor clips are retained from each source.
- One locked 32-context manifest will be used for every model and every metric.
  Model-specific native context is permitted, but the last real input and the
  first generated instant must represent the same source-video boundary.
- Paper edits from the completed rerun are restricted to Evaluation material,
  metric tables, generated evaluation figures, and their captions. Other
  affected sections will be listed for the author rather than edited.

## Superseded v1 status (historical reference)

The table below records the completed v1 panel and replacement-selection
history. It is retained for provenance only; the authoritative live state is
the final-v2 block at the top of this file.

| Area | Status |
|---|---|
| FrodoBots sources | All eight pilot clips and matched frame-32 inputs are available. |
| Matrix-Game 2.0 | Complete: 72/72 aligned rollouts. All conditioning frames and all but one six-second checkpoint are non-black. Nine rollouts are black at 30 seconds; frame inspection confirms that these begin from the correct visible source and collapse during generation, so they are retained as model failures. |
| LingBot | Complete: the strict whole-fleet gate accepts 72/72 videos with no black outputs at six or 30 seconds. |
| DreamX | A determinism audit found that the vendor loop seeded once per process, making later clips depend on shard order and skipped outputs. It now reseeds from a stable context-only hash before every item, so all nine actions share a stochastic path and resume/order cannot change it. The clean four-GPU pilot rerun passes strict whole-fleet validation for 72/72 videos, with no black outputs at six or 30 seconds. Its maximum frame-32 reconstruction MAE is 29.10, below the fixed gate of 40; old DreamX metrics will not be accepted. |
| minWM DMD | Complete: the repaired fleet passes whole-fleet validation for 72/72 videos, with the correct eight-latent frames 4--32 span and no black six- or 30-second checkpoints. |
| minWM ODE | Complete and strictly validated: 72/72 rollouts, common frame-32 boundary, and no black outputs at six seconds. Nine outputs are black at 30 seconds and remain recorded as model failures. |
| YUME-5B | Complete and independently audited: 72/72 videos are exactly 481 frames at 16 fps; frame 0 matches canonical source frame 32, frame 1 matches vendor generated frame 0, all action tuples and per-context seeds are correct, and no audited checkpoint is black. |
| Isambard capacity | Holder arrays `6835312_[0-11]`, `6835313_[0-11]`, and `6835999_[0-2]` are queued: 27 independent one-node jobs and 108 GPUs when allocated. Slurm's default `squeue` display compresses each array to one row; `squeue -r` expands all 27 elements. They must not be cancelled while the queue is long. Every eventual GPU payload uses at most one process per GPU. Separate lock-coordinated dispatchers cover the original arrays and the additional three-node array, so a holder is assigned an unclaimed four-shard batch as soon as it starts. |
| Evaluation | Generation, alignment, and five metric families are complete. Conjuration is under mandatory re-audit after a confirmed false negative in minWM: a persistent person materialises in `frodobots-u31_F` near four seconds, but the deployed rule excluded `person`; the reporting conversion also discarded onsets after the first six-second window. Current conjuration rates and cumulative-clean curves are therefore provisional. The long-relocation scan produced 485 sparse proposals; 42 survived the native-frame gate and were individually reviewed. Four are persistent scene replacements and 38 are turns/reveals, corruption, collapse, or continuous travel. |
| Balanced source layer | Complete and locked: exactly 8 contexts per dataset, 32/32 source hashes verified, and 32/32 lossless 33-frame/20-Hz/832x480 canonical streams extracted. Each stream ends at canonical frame 32 and all selected boundaries are visibly outdoors. |
| Balanced generation | Complete at 15 rows × 288 videos. LingBot's initial short fleet was preserved in an archive and replaced: all 288 corrected files independently pass at 493 total frames, 16 fps, and 492 generated frames (30.75 seconds). YUME's 288 videos also independently pass the corrected validator; its first rejection was only a metadata-key compatibility bug. Failed or collapsed model outputs remain in the panel rather than being regenerated or removed. |
| Complete DMD row | `ours_recovery_base` is complete and has passed the strict 288/288 gate: common canonical frame-32 boundary, full 30-second duration, exact prompt/provenance, one context-only seed across all nine actions, and all sidecars present. |
| ARRWM seed bundles | Complete and independently validated for all 32 contexts: exactly 33 source pixels become nine latent frames, with seed action spans `[0,9]`, `[9,21]`, and `[21,33]` and the locked neutral prompt embedding. One-context DMD and ODE smokes both produced the required 513-frame videos. |
| ODE checkpoints | Local-KL and pointwise-MSE arms are both complete at 288/288. The missing 5.6-GB MSE checkpoint was copied from its authoritative local run and accepted only after its local and remote SHA-256 hashes matched (`2d9649f8...6825`). |
| Balanced evaluation | Complete at 48/48 shards for all six metric families. The audited report, observation tables, figures, and rollout panels are in `analysis/panel32_v1/final/`; report SHA-256: `9c6d53c329d25828a715901229fb020bd46d7807d700cbcd2f46b30432f410d1`. |
| Source replacement review | Round 2 remains available for author review. The first Round 3 was rejected in full because it was dominated by hand-centric and person-doing activity and is archived as ineligible. Fresh 50-video review pools are ready in `iclr/replacement_candidates/ego4d_round3/` and `iclr/replacement_candidates/ego4d_round4/`; their file-level manifests contain 100 distinct EgoSchema clip IDs with zero overlap. Round 3 draws one excerpt from each of 50 distinct Ego4D source recordings; Round 4 adds 50 different excerpts while the author filters them. These are candidate pools rather than accepted inputs; reject indoor, hand-centric, object-task, person-doing, and unsuitable-viewpoint clips. No replacement is locked without author approval and no dataset archive was downloaded. `iclr/replacement_candidates/sekai/` retains Cheongju, Krakow, and Yerevan as the three requested replacements. |
| SpatialVID cleanup | Complete at source level. All eight symbol-bearing project-page `output.mp4` files have exact official clean `clip.mp4` counterparts in `analysis/panel32_v1/sources/spatialvid_clean/` and review copies in `iclr/replacement_candidates/spatialvid_clean/`. Resolution, duration, and frame count match sample-by-sample; hashes of source and review copies match. Start, middle, and end frames from all eight were visually checked in `analysis/panel32_v1/review/spatialvid_clean_multiframe_contact.jpg`; no control symbols remain. `grids/eval/spatialvid_clean_source_patch_v2.json` is the hash-checked source contract for the rerun, and the old source directory carries an explicit invalid-input marker. The frame-32-locked working source layer passes for all 32 contexts; clean-SpatialVID Matrix-Game regeneration is now running locally while final Ego4D selection remains open. Working outputs are not promoted to final provenance until the final panel manifest is locked. |
| Conjuration re-audit | The old-panel audit stopped after 12/48 shards because the source panel changed; no old-panel rate will be used. A corrected accepted-context manifest contains 1,890 videos from the 14 sources not under replacement, and its 48 shards are armed for automatic dispatch across the 24 queued holders. The local RTX 5090 completed the full 72-video FrodoBots/minWM proposal audit with 83 candidates and no processing errors. The sampled check recovers the true person apparitions in `u31_F` and `m128_F`, while `u04_F` and `m89_F` are correctly adjudicated as bottom-boundary hand entries rather than conjuration; details are in `analysis/panel32_v1/conjuration_v2_audit_local_frodo_minwm/sample_validation_frodo.csv`. |
| Six-axis figures | Structurally complete but numerically superseded by source replacement. They will be regenerated only after approved replacement contexts are generated, scored, and the conjuration audit is adjudicated. |
| Ground-truth review videos | The eight SpatialVID files in `iclr/rollout_videos/` have been rebuilt from the clean official clips and no longer show the control UI. Files contain only available real footage: no padding, loops, frozen tails, or black filler. All 32 remain 832x480 at 20 Hz. The revised review manifest is valid and its file hashes match (manifest SHA-256 `b2fcee3ec6e15a1be9d377b08fecd8cb07908d9107657bba5382fbf3fa5ed12e`); clean canonical-boundary fields for SpatialVID are deliberately null until the revised panel is locked. |

## Balanced panel source lock

- The immutable selection manifest is
  `grids/eval/panel32_locked_v1.json`, SHA-256
  `a3ad921e0edb7e0ff5bef62a50b6809b378b6a7cf1cd96121a9770d65bb6ce1a`.
  It records every source URL, local source hash, licence, selection rule,
  outdoor verification, and exact source boundary.
- CPU-only canonical extraction completed for 32/32 sources under
  `analysis/panel32_v1/canonical/`. Its aggregate provenance is
  `panel32_source_provenance.json`, SHA-256
  `ef83e44852ef6d914c17f7c79f55c4aec13718d2f5b1ce6661b77855166fda7f`.
  Every FFV1 stream round-trips losslessly, contains exactly 33 frames at
  20 Hz and 832x480, and has a separately hashed frame-32 boundary PNG.
- The final canonical boundaries were manually inspected in
  `analysis/panel32_v1/review/panel32_canonical_boundaries.jpg` (SHA-256
  `06dd434d0f5af838af97844f49ef2992273d99250c61aaee3238e889929def72`).
  The four columns are FrodoBots, Ego4D, Sekai, and SpatialVID; all 32
  boundaries are visibly outdoors.
- FrodoBots retains the deterministic preregistered subsample `u31`, `u04`,
  `a20`, `m30`, `m38`, `m89`, `m128`, and `b36`. No new FrodoBots media was
  downloaded. The upstream dataset is
  `https://huggingface.co/datasets/frodobots/Berkeley-FrodoBots-7K`.
- Ego4D acquisition was limited to 40 small, individually addressable videos
  embedded on the official project page (13 MiB total), not the gated dataset.
  Exactly eight visibly outdoor previews were accepted: `bristol/1`,
  `bristol/5`, `cmu/5`, `iiith/2`, `kaust/2`, `kaust/3`, `losandes/3`, and
  `losandes/4`. Four candidate-pool sheets and the accepted-source sheet are
  retained under `analysis/panel32_v1/review/`; exact official asset URLs are
  recorded per row in the lockfile.
- Sekai acquisition used only the official Walking-HQ annotation CSV and eight
  six-second YouTube ranges (28 MiB total), never the full videos or an archive.
  The accepted set is balanced between four official `outdoor-natural` and
  four official `outdoor-urban` rows. Exact row identifiers, annotated
  locations, source ranges, source hashes, and URLs are in the lockfile; the
  annotation source is the pinned official
  `https://huggingface.co/datasets/Lixsp11/Sekai/resolve/91cd3a32ba320c8968f868d86dbc59771c786038/train/sekai-real-walking-hq.csv`,
  and the retained CRLF-normalised metadata CSV hash is
  `e9a9e5d0b56cdda7da5f1eb9d84c6825728855e7ad4814b672e45da6141842cb`.
- SpatialVID acquisition consists of eight individually downloadable official
  project-page samples (samples 4, 7, 10, 13, 15, 18, 20, and 22). The first
  selection mistakenly used each sample directory's rendered `output.mp4`,
  which has baked-in W/A/S/D and camera-control glyphs. It is superseded by the
  corresponding official `clip.mp4` in the same directory. These clean clips
  match the rendered files' dimensions, durations, and frame counts without
  cropping or inpainting. The official project page is
  `https://nju-3dv.github.io/projects/SpatialVID/`. The v1 lockfile remains
  immutable provenance; a revised lockfile will point to the clean hashes.
- Dataset-specific selected-source contact sheets are retained as
  `frodobots_selected_contact.jpg`, `ego4d_selected_contact.jpg`,
  `sekai_selected_contact.jpg`, and `spatialvid_selected_contact.jpg` in the
  same review directory. Source selection was completed before any model was
  run on the mixed panel and did not use model outputs or metric scores.

## Resolved issues

The strict balanced-panel setup exposed one real generation fault before any
metric was admitted: LingBot's requested 481 frames were rounded down by the
vendor pipeline to 477 total frames. All nine actions have now been rerun at
the smallest native four-latent-aligned request covering the common endpoint,
493 frames, and pass at 288/288. The same gate rejected YUME because its
correct shared prompt is stored as `scene_prompt`; the validator now recognises
that key and its SHA-256 field, and YUME passes at 288/288 without regeneration.

The original FrodoBots smoke remains useful only as a pipeline check. Its
metrics are superseded by the balanced-panel run, and the interrupted
DreamX-seed-fixed metric shards have no `COMPLETE` marker and are ineligible for
aggregation. The final balanced results use only fresh, complete metric
outputs.

The provisional zero conjuration rate for minWM is rejected. The prior AAAI
evaluation reported a substantially more sensitive minWM response, and direct
inspection of the new aligned fleet confirms at least two missed events:
`frodobots-u31_F` materialises a persistent person near four seconds and
`frodobots-m38_N` materialises a large foreground person near 4.1 seconds. The
new audit preserves candidate evidence for every model and every endpoint;
neither `person` exclusions nor first-window-only conversion can suppress an
event from the final adjudication.

A separate 12-video sampled validation set is locked in
`analysis/panel32_v1/conjuration_v2_audit/user_sampled_validation.csv`. Six
minWM forward rollouts contain interior human materialisation and must be
recovered; six contain hands entering continuously from the bottom boundary
and must remain negative. The latter are legitimate boundary entries under the
same principle that excludes objects entering from the sides. This set is used
to verify proposal recall and final adjudication, not to select fleet labels.

Black or collapsed generated frames are not treated as pipeline failures when
their source boundary, duration, and provenance are valid. They remain in the
denominator and are scored as model outcomes. Conversely, a missing sidecar,
wrong frame-32 boundary, action-dependent seed, reversed action adapter, short
video, or incomplete metric shard is a hard failure that blocks paper updates.

## Final paper handoff

- Evaluation text, onset tables, appendix protocol, ablation discussion,
  evaluation figures, rollout panels, and associated captions remain
  provisional until the conjuration re-audit is adjudicated and the report is
  regenerated.
- The three overall shaded figures and their green cumulative-clean curves now
  use all six evaluation axes, including persistent conjuration and relocation.
- `iclr/rollout_videos/` contains the 32 requested ground-truth review videos;
  `README.md` states the short-source policy and `manifest.json` records exact
  per-video coverage, boundary alignment, source kind, and hash.
- Claims outside Evaluation that still quote the superseded FrodoBots-only
  numbers are intentionally left untouched and are listed in the handoff.
