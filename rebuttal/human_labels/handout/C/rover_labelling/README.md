# Labelling rover motion: instructions

You'll watch one-minute clips from a delivery rover's front camera and hold keys to show how the
rover itself is moving: forward or backward, turning left or right, and how fast. Your labels
are compared with an automatic motion estimate, so **label what you see, not what you think the
estimate would say**.

Total time: about 1 to 1.5 hours. You can stop at any point and pick up where you left off.

## Setup

You need Python 3 (nothing else to install) and Chrome or Firefox.

    cd rover_labelling     # this folder
    python3 serve.py       # leave this running; Ctrl+C to stop

Everything stays on your computer. The server only listens on localhost.

1. **Reaction test first** (under a minute): open http://localhost:8765/reaction and press Space.
   Dots start moving like the camera view. Hold the matching key while they move and let go when
   they stop. The labelling page uses your measured delay to line your labels up with the video.
2. **Then label:** open http://localhost:8765/ . Keep the browser tab focused while you label:
   if it loses focus, playback pauses and all keys are released.

## Keys while the clip plays

Hold a key for as long as the rover is doing that motion, and hold nothing while it's stopped or
driving straight. You can combine keys, e.g. forward plus turn (W+D, Up+Right).

| Key | Meaning |
|---|---|
| W / S | forward / backward, small (slower) speed |
| Up / Down | forward / backward, big (faster) speed |
| A / D | turn left / right, small (slower) |
| Left / Right | turn left / right, big (faster) |
| I / K, J / L | a third speed for forward/backward and left/right, only if a clip clearly has one |
| X (hold) | motion unclear (bouncing, shaking, can't tell): those moments are left out |
| Shift+X | skip the whole clip (use it if you see a human face) |
| Space | pause / resume (nothing is recorded while paused) |
| Backspace | go back 2 s and redo those 2 s |
| R | restart the clip |
| 1 / 5 | playback speed 1x / 0.5x |

Turning means the rover rotating. When the rover turns left, the scene slides to the right.

## After each clip: check and rate

The clip replays with your labels on a timeline below the video. Fix anything that's wrong:
- Click or drag on the timeline to select a stretch.
- Use the same keys to set the label, or Q / E / 0 to clear throttle / turn / both.
- Z undoes the last correction.

**Speed ratings (important).** In the panel, rate how fast each key level was, from 1 (very slow)
to 5 (very fast), separately for forward/backward and for turning. **The 1-5 scale is the same
across all clips:** a 3 in one clip should be the same speed as a 3 in any other clip. Small/big
are just "the slower and the faster speed in this clip". The ratings say what those speeds actually
were. Leave a row empty if that level never occurs in the clip.

Press Enter to accept the clip and go to the next one. Every clip is saved as soon as it ends. You
can go back with P.

## When you're done

Stop the server (Ctrl+C), zip the `labels` folder, and send it back. That folder is all we need.
