#!/bin/bash
# Mirror every code/text file (py sh sbatch yaml yml md tex bib ipynb cfg toml, <5 MB) under my Isambard /projects and /scratch dirs,
# minus envs/package caches, into this folder with full paths. Paper/ARRWM files first, then dream4. Retries 5x.
H=as1748.u6ye@u6ye.aip2.isambard; D=/home/ashish/CARNpaper/isambard_code_mirror
for L in list_paper list_dream4; do
  for t in 1 2 3 4 5; do rsync -a --files-from=$D/$L.txt -e "ssh -o BatchMode=yes -o ServerAliveInterval=30" $H:/ $D/root/ && { echo "$(date -u +%H:%M:%S) OK $L $(wc -l < $D/$L.txt) files"; break; }; echo "$(date -u +%H:%M:%S) RETRY $t $L"; sleep 20; done
done; echo "$(date -u +%H:%M:%S) CODE_DONE $(du -sh $D/root | cut -f1)"
