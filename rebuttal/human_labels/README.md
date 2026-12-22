# Human motion labels for FrodoBots-2K clips

About 1 hour of real FrodoBots-2K front-camera video (60 clips x 60 s, 20 fps, 1024x576,
60 different rides: Wellington 16, Perth 15, Stockholm 9, Madrid 9, Rome 6, Auckland 5)
for labelling the rover's realised motion by hand. The labels are human ground truth for
the CoTracker -> PCA throttle/yaw codes and for the recorded commands, gyro and wheel speeds
(AAAI-27 rebuttal).

## Start

    cd ~/ARRWM/rebuttal/human_labels && python3 serve.py

**First, the reaction test** (about 2 minutes): open http://localhost:8765/reaction. Dots start
moving like the camera (forward, backward, turn left, turn right; fast or slow) and then stop. Hold
the labelling key while they move and let go when they stop. It measures how long you take to press
and to release, and the labelling page then shifts every label earlier by that delay (the average of
the two, times the playback speed). The most recent test is used; rerun it any time.

Then open http://localhost:8765/ in Chrome or Firefox. Keep the browser tab focused while
labelling: if it loses focus, playback pauses and all keys are released. Stop with Ctrl+C;
everything saved so far stays saved. Starting again resumes at the first clip not yet accepted.

**After each clip** the labels are saved at once as a draft, and the clip replays with your labels:
a timeline under the video (throttle and yaw rows, one cell per 0.6 s), the label at the playhead
on the video and on the key pads. Correct anything that is off, then press Enter to accept.

## Face check (do this first)

Clips with visible human faces must not be used (~/ARRWM/CLAUDE.md). Every candidate went
through an automatic face detector (OpenCV YuNet, score >= 0.6, any face size, 2 fps over the
window +-1 s). Any hit excluded the candidate: 340 of the 400 candidate windows checked were
excluded (list in `meta/face_excluded.json`), and the first 60 clean ones in rank order were
kept. The detector
can miss small or side-on faces, so **glance at each clip and press X on any clip that shows
a face**. Skipped clips are left out of the comparison.

## Keys

Hold keys for as long as the rover is doing the motion. Combinations are allowed (W+D,
Up+Right, W+Right, ...).

| key | meaning | value |
|---|---|---|
| W / S | small (slow) forward / backward | throttle +1 / -1 |
| Up / Down | big forward / backward | throttle +2 / -2 |
| A / D | small turn left / right | yaw +1 / -1 |
| Left / Right | big turn left / right | yaw +2 / -2 |
| I / K | tertiary (third speed) forward / backward | throttle +3 / -3 |
| J / L | tertiary turn left / right | yaw +3 / -3 |
| (nothing held) | stopped / straight | 0 |

(Key rule v3, from 2026-10-25: arrows are big, W/A/S/D small, I/J/K/L tertiary, a third speed for clips
that have one; +-3 is a code, the clip's ratings say how fast it is.) On one axis tertiary wins over big,
and big over small (W+Up = +2). Opposite keys on one level cancel
(W+S = 0).

| control | action |
|---|---|
| Space | start / pause / resume. Nothing is recorded while paused. |
| Backspace | go back 2 s and discard the labels from those 2 s (keeps playing if it was playing) |
| R | restart the clip from 0 and discard its labels so far |
| N or Enter | finish the clip and go to the replay. Before the clip ends, press it twice to finish early. |
| P | go back to the previous clip (it opens in the replay). Saving it again replaces the old label; the old file goes to `labels/.history/`. |
| X (hold) | unclear motion (bounces, up-and-down): those chunks get no value and are left out of the comparison |
| Shift+X | face visible / clip unusable: skip the whole clip (saved with `skipped: true`) |
| 1 / 5 | playback speed 1x / 0.5x (the buttons work too) |

In the replay:

| control | action |
|---|---|
| Space | play / pause the replay (a selection plays on a loop) |
| click or drag on the timeline | select chunks (shift-click extends) |
| , / . | step one chunk back / forward |
| W S Up Down | set throttle of the selection (no selection: the chunk under the playhead) |
| A D Left Right | set yaw of the selection |
| Q / E / 0 | throttle 0 / yaw 0 / both 0 |
| X | mark the selection unclear (no value); press again to un-mark |
| Z | undo the last correction |
| Esc | clear the selection |
| Backspace | back 2 s |
| N or Enter | accept and go to the next clip |
| R | throw the labels away and label the clip again |
| P | previous clip (or pick any clip in the list under the clip number) |
| Shift+X | skip the whole clip |

**Speed ratings (per clip, in the replay panel):** weak and strong mean different speeds in different
clips, so rate each clip's weak and strong speed from 1 (very slow) to 5 (very fast), separately for
throttle and yaw. Leave a row empty if that strength never occurs. Enter asks once if a strength used
in the clip has no rating. Clips 1-20 can be rated later: pick them in the list.

The page shows only the clip number, the keys you are holding and the resulting
throttle/yaw. Clip order is shuffled with a fixed seed. No sensor or PCA values are shown.

**Time:** 60 min of video at 1x, so about 1 to 1.5 h with pauses and redos. At 0.5x it
takes twice as long. You can stop anywhere and resume later.

## What is saved

`labels/clip_NNN.json` per clip:
- `samples`: `[video_time_s, key_mask, playback_rate]` at every animation frame while playing (about 60 per
  second). Mask bits: W 1, A 2, S 4, D 8, Up 16, Down 32, Left 64, Right 128.
- `events`: every key down/up, with video time, wall-clock ms, whether the video was playing,
  and the mask after the event.
- `chunks_live`: 100 entries, one per 0.6 s motion chunk k (clip time [0.6k, 0.6k+0.6)), with
  `throttle` and `yaw` in {-2..2} (the majority value over that chunk's samples, after shifting
  each sample earlier by `reaction_lag_s` x its playback rate), the per-chunk value histograms,
  means, sample count and coverage. `null` means not watched.
- `chunks`: the same after the replay corrections (corrected chunks have `edited: true`); this is
  what `compare_labels.py` uses. `edits`: every correction and undo.
- `reaction_lag_s`, `reaction_test`: the delay applied and the test it came from.
- `magnitude_ratings`: `{throttle: {weak, strong, tertiary}, yaw: {weak, strong, tertiary}}`, each 1-5 or null.
- Unclear chunks: `unclear: true`, `throttle`/`yaw` null (the key values are kept as `throttle_keys`/`yaw_keys`).
- Clips 1-20: labelled with W/A/S/D as weak and the arrows as strong; their chunk values were swapped
  to the page's meaning on 2026-10-25 (`magnitude_swap_applied`, backups `labels/.history/<clip>.preswap.json`).
- `reviewed` (false = draft saved at clip end, not yet accepted; `compare_labels.py` leaves drafts
  out), `skipped`, `complete` (the clip was played to the end), `playback_rates`, `seconds_on_clip`.

`labels/reaction/reaction_<time>.json`: each reaction test (every trial, every key event, summary).

## Files

- `clips/clip_NNN.mp4` and `clips/clips.json` (the blind order). `clips/manifest.csv` maps each
  clip to its ride, part, city/GPS cluster, start chunk, start/end seconds and sensor-derived
  category counts. The labelling page never reads it.
- Time base: clip frame f is frame `start_frame + f` of the ride's playlist decoded with
  `ffmpeg -vf fps=20` from the stream start, the same decode as motion.npy. Clip second t
  belongs to motion chunk `start_chunk + floor(t / 0.6)`. Checked frame by frame against a
  reference decode.
- **Grid correction:** motion.npy chunk k (k >= 3) covers frames [12k+12, 12k+24), not
  [1+12k, 13+12k). `pre_encode_motion.py` reads 48-frame blocks and drops frame 0, so the first
  block keeps 3 chunks (frames 1 to 36) and throws away frames 37 to 47. Every later chunk is
  therefore 11 frames (0.55 s) later than the grid in `analysis/timebase.py`. The clips use
  the corrected grid (`start_frame = 12*start_chunk + 12`). `check_alignment.py` checks this
  on the pixels: frame-difference energy is correlated with |motion|, and the correlation
  should peak at offset 0 (`meta/alignment_check.json`). `compare_labels.py` averages the
  sensors on the corrected grid as well.
- `select_segments.py`: candidate windows from the sensor summaries (stratified by city;
  enriched for reverse, spins, turns both ways, drive+turn, stops, three forward speeds).
  `prepare_clips.py`: fetch from Isambard, face filter, cut.
  `raw/`: the source .ts segments (stream start to clip end) of the kept rides.
- `compare_labels.py`: run after labelling with `python3 compare_labels.py` (CPU only, about
  5 s). It reports, per axis, direction agreement, Cohen's kappa, signed and magnitude Spearman,
  and confusion matrices for the PCA codes tanh(PC0/93.7) and tanh(PC1/57.7), the recorded
  commands, wheel speed/differential and gyro yaw. It also prints a lag scan, because humans
  react late, and clip-bootstrap CIs. Output goes to `compare_results.json`.

## Blind label set (`labels_blind/`)
Copy of `labels/` with clip_008 and clip_033 restored to their last versions saved before the labeller saw
the per-chunk list of yaw disagreements with optical flow / PCA (clip_008 saved 18:42:09, clip_033 19:43:13 on
2026-10-25; from `labels/.history/`). Every chunk in this set was labelled without access to PCA, flow or
sensor values. Rebuttal numbers use this set (`auc_tables_blind.csv`).

## Labellers B and C (2026-10-27)

Labellers are named by the clip set they were assigned (`handout/assignment.json`). The zips came back with
swapped names: `handout/labels_c.zip` holds the B set (-> `labels_B/`), `handout/labels_b.zip` holds the C set
(-> `labels_C/`). C did the reaction test after labelling, so all 23 C clips were chunked with no reaction delay
(clip_014's file records 0.468 s but its chunks predate the test). `relag.py` re-chunks C from the raw key samples
with C's measured 0.468 s, keeping review corrections; it reproduces the tool's saved chunks exactly at the saved
delay. `labellers_abc.py` -> `labellers_abc_agreement.csv`, `labellers_abc_auc.csv` (C re-chunked, plus C as saved).
