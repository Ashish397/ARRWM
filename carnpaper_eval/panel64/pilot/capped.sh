#!/bin/bash
# usage: capped.sh <cap, e.g. 40G> <memory trace file> <command...>
# Runs the command inside a systemd scope with a hard host-memory cap (no swap). A sampler logs anon / pinned(shmem) / GPU memory
# every 2 s and stops when the command exits, so nothing is left behind. Prints the peaks at the end.
cap=$1; trace=$2; shift 2; mkdir -p "$(dirname "$trace")"
exec systemd-run --user --scope -q -p MemoryMax=$cap -p MemorySwapMax=0 -- bash -c '
trace=$1; shift; cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
"$@" & pid=$!
( while kill -0 $pid 2>/dev/null; do echo "$(date +%T) cur=$(( $(cat $cg/memory.current)/1048576 ))MB $(awk "/^(anon|shmem) /{printf \"%s=%dMB \", \$1, \$2/1048576}" $cg/memory.stat) gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MB"; sleep 2; done ) > $trace 2>&1 &
wait $pid; rc=$?; sleep 3
awk "{split(\$3,a,\"=\"); split(\$4,b,\"=\"); split(\$5,g,\"=\"); s=a[2]+b[2]; if (s>ms) ms=s; if (b[2]+0>mb) mb=b[2]+0; if (g[2]+0>mg) mg=g[2]+0} END{printf \"CAPPED rc='"'"'$rc'"'"' max anon+pinned %.1f GB, max pinned %.1f GB, max gpu %.1f GB\n\", ms/1024, mb/1024, mg/1024}" $trace
exit $rc' _ "$trace" "$@"
