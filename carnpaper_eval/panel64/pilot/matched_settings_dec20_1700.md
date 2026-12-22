# Matched settings, panel-64 external comparison — state of 2026-12-20 17:00 UTC

(Previous version: matched_settings_dec19.md. Matrix-Game 2.0 is out; Matrix-Game 3.0 replaces it.)

Turn criterion (paper 1, Action Forcing): Pi3X total camera yaw over a 6-s constant-command rollout; per side 8 rollouts
(4 contexts x pure turn + forward diagonal); matched if median |yaw| in 25-50 deg and >= 6 of 8 in 12.5-100 deg; measured step
closest to 37 deg is picked, never interpolated. Contexts: sekai-walk-02, spatialvid-sample13, ego4d-fe3d59ac, frodobots-u31.
60-s following: of 32 turn segments, right way (|flow steer| >= 150 units/s with the commanded sign) / wrong way / no turn.

| Model | Turn setting | Pi3X yaw L / R (deg per 6 s) | Turn status | 60-s following | Median flow steer (units/s) | Speed on the 5090 (x real time) |
|---|---|---|---|---|---|---|
| Ours (flagship s800) | steer 0.75, throttle 0.5 | 33.6 / 30.7 | target | 32 / 0 / 0 | 988 | 0.34 |
| LingBot-World 2.0 1.3B | left 0.60 / right 1.20 deg/frame (paper 1) | 32.2 / 48.7 | matched | 30 / 1 / 1 | 1117 | 0.256 |
| Matrix-Game 3.0 | mouse left 0.040 / right 0.030 (paper 1) | 31.5 / 28.5 | matched | 24 / 2 / 6 | 458 | 0.240 (T5 on CPU + vendor light VAE; 20.4 GB) |
| DreamX-World 5B | left 1.0 / right 0.9 deg/frame (release 1.5 -> 53.3 / 59.8) | 35.9 / 40.5 | matched | 31 / 0 / 1 | 670 | 0.193 (0.20 excl. generator off-load) |
| SANA-WM streaming 2.6B | 0.4 deg/frame (release 0.6 -> 56.8 / 52.1) | 39.4 / 35.3 | matched | 31 / 0 / 1 | 653 | 0.585 (4-bit, refiner window 7) |
| YUME 1.5 5B | caption turn level 4, no magnitude control | not measured | unmatched (as paper 1) | 32 / 0 / 0 | 2792 | 0.138 (below 0.2; measured Dec-19) |
| ABot-World-0-5B-LF | binary keys | not measured | unmatched (as paper 1) | 26 / 3 / 3 (Dec-19) | 1709 | 0.54-0.57 |
| minWM 1.3B (reference) | fixed | not measured | unmatched (as paper 1) | 32 / 0 / 0 (Dec-19) | 513 | 0.25 |

Forward speed (flow throttle over 8 held-forward 6-s rollouts; ours 1151 units/s, band 783-1554): calibrated for SANA-WM only.
SANA-WM translation 0.025 (release) -> 658 (not matched); 0.2 -> 784 (inside the band by 1 unit); 0.4 -> 863 on 4 rollouts (saturates).
At translation 0.2 the 60-s rollout stops responding after ~40 s in all 4 contexts (following 24 / 0 / 8, forward throttle 26);
at release translation with rotation 0.4 it responds to 60 s (31 / 0 / 1). => SANA-WM runs at rotation 0.4, translation 0.025,
turn-matched, forward NOT matched.

YUME: paper-1 wording, captions aligned to segments, 33 real start frames (was 23 / 8 / 1 with our wrong wording and late captions).
Prompts: one neutral sentence for all models ("A first-person view of an outdoor environment."); YUME uses its upstream wording.

Sources: out/calib_pi3x.csv, out/calib_flow_ours.csv, out/calib_flow_sana_t0.025.csv, out/calib_flow_sana_t0.2.csv,
out/verify_isambard60.csv, out/verify_dreamx60.csv, out/verify_yume_p1video.csv, out/verify_sana60.csv, out/verify_sana60b.csv,
out/verify_v2.csv; summary scripts calib_summary.py, follow_count.py, turn_table.py.
