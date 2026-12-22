# Real-footage turn visibility: labelling session (planned 2026-12-11)

Same page, same two questions, same check and practice clips as the first study; built by ../build_study2.py.
322 one-second windows, each shown to two different people (644 clips), plus 10 practice and 30 check clips per person.
About 800 clips in total, roughly 30-40 minutes for five people at a few seconds a clip.

What is in it (blind, interleaved; people are not told which is which):
- 120 real windows: driving forward with a gentle turn (the size of Default's diagonal turns in readout units)
- 40 real: forward with a sharp turn; 40 real: straight forward; 11 real: gentle turn on the spot; 3 real: backward with a gentle turn
- 108 windows of Default's diagonal rollouts from the first study, shown again

## Run it

1. Stop the old study's server if it is still running (it uses the same port, 8766).
2. `cd ~/ARRWM/paper1_revision/human_direction/study2 && python3 serve.py`
3. Open http://localhost:8766 and take turns as before (20 clips each, then hand over).
4. Progress: http://localhost:8766/status

Answers go to study2/labels/answers.jsonl.
