# Human direction study: how to run it

1. Start the program in a terminal and leave it running:

       python3 ~/ARRWM/paper1_revision/human_direction/study/serve.py


2. Open http://localhost:8766 in Chrome or Firefox. Each person types their name the first time and taps it on
   later turns. Their first turn starts with 10 practice clips that show the answer. Each turn is 20 clips, then the
   page asks them to hand over. When the sample is complete the page says so.

3. Progress at any time: http://localhost:8766/status.

4. When the page says there's nothing left to label, score it:

       python3 ~/ARRWM/paper1_revision/human_direction/study/score.py

   Results go to labels/results/.

Answers are saved after every clip in labels/answers.jsonl. Don't open key/ or show it to anyone labelling:
it says which model made each clip.
