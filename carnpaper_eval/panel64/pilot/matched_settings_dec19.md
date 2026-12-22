# Turn-matched settings and speed, pilot of 2026-12-19 (RTX 5090, 60-s rollouts, four seeds, ten 6-s commands)

Readout: CoTracker3 grid flow -> frozen PCA basis (PC1 steer) x fps, median per command, first chunk after a switch dropped.
Units are image-space (units/s); the units-per-degree factor differs between models with focal length.
Seeds: sekai-walk-02, spatialvid-sample13, ego4d-fe3d59ac, frodobots-u31. "Right way" = of 32 turn segments, |steer| >= 150 with the commanded sign.

| Model | Setting | L | R | FL | FR | Right way / wrong / none | Speed (video s per wall s) | Note |
|---|---|---|---|---|---|---|---|---|
| Ours (flagship s800) | steer 0.75, throttle 0.5 | -1054 | +1074 | -819 | +951 | 32 / 0 / 0 | 0.34 | target |
| DreamX-World 5B | vendor default 1.5 deg/frame | -950 | +975 | -997 | +1226 | 32 / 0 / 0 | 0.193 (0.20 excl. generator off-load) | at the 0.2 bar |
| LingBot-World 2.0 1.3B | left 0.72 / right 0.95 deg/frame | -659 | +926 | -844 | +794 | 29 / 0 / 3 | 0.256 | model turns right less readily than left |
| Matrix-Game 2.0 | mouse 0.03 (release 0.1) | -1317 | +831 | -1269 | +1043 | 29 / 0 / 3 | 0.66 | black frames from ~25 s on one seed |
| ABot-World-0-5B-LF | binary keys (no magnitude) | -2101 | +1741 | -1146 | +914 | 26 / 3 / 3 | 0.54-0.57 | caveat: in-place turns 1.8x ours; drifts to game-like scenes |
| YUME 1.5 5B | caption turn number 4 | -810 | +997 | -2094 | +1121 | 23 / 8 / 1 | 0.138 (0.158 denoise+decode only) | BELOW 0.2; text commands carry over |
| minWM 1.3B (reference row) | fixed | -542 | +474 | -494 | +466 | 32 / 0 / 0 | 0.25 | caveat: half the turn rate, no forward motion; cannot be changed |
| SANA-WM streaming 2.6B | vendor default 0.6 deg/frame; 4-bit mode, refiner window 7 (default 11 does not fit 32 GB) | -1125 | +848 | -1305 | +835 | 32 / 0 / 0 | 0.59 steady state (0.52 incl. first chunk) | caveat: reduced refiner window; forward motion about a fifth of ours; invents people |

Sources: pilot/out/verify_v2.csv (ours), readout_seed*.csv + verify_v1.csv (DreamX, minWM), verify_sana.csv, verify_lb_m2.csv (LingBot), verify_mg2.csv, verify_abot.csv, verify_yume.csv; timing/timing_log.md.
