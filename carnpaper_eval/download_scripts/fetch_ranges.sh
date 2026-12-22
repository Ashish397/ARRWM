#!/bin/bash
# Finish one big file from Isambard with N parallel byte-range streams. The local file must be a correct prefix of the remote
# file (an rsync --partial leftover is). Range i goes to <local>.part<i>; each stream resumes from what its part already holds,
# retrying until complete. Then the parts are appended in order (part files are left for deletion by hand), the size is checked against Isambard and md5 compared.
# usage: fetch_ranges.sh <remote path> <local file> <N streams>
H=as1748.u6ye@u6ye.aip2.isambard; SRC=$1; DST=$2; N=$3; S="ssh -o BatchMode=yes -o ServerAliveInterval=30 $H"
RS=$($S stat -c %s "$SRC") || { echo "no remote size"; exit 1; }
P=$(stat -c %s "$DST" 2>/dev/null || echo 0); REM=$((RS-P)); CH=$(( (REM+N-1)/N ))
echo "$(date -u +%H:%M:%S) START $DST remote=$RS have=$P remaining=$REM streams=$N"
( $S md5sum "$SRC" > "$DST.remote_md5" ) &
fetch() { i=$1; off=$((P+i*CH)); len=$CH; [ $((off+len)) -gt $RS ] && len=$((RS-off)); [ $len -le 0 ] && return 0; part=$DST.part$i
  for try in $(seq 200); do
    got=$(stat -c %s "$part" 2>/dev/null || echo 0); [ $got -ge $len ] && return 0
    $S "dd if='$SRC' bs=4M iflag=skip_bytes,count_bytes skip=$((off+got)) count=$((len-got)) status=none" >> "$part"
    got=$(stat -c %s "$part"); [ $got -ge $len ] && return 0; echo "$(date -u +%H:%M:%S) stream $i retry $try ($got/$len)"; sleep 10
  done; return 1; }
for i in $(seq 0 $((N-1))); do fetch $i & done; wait
for i in $(seq 0 $((N-1))); do [ -e "$DST.part$i" ] && cat "$DST.part$i" >> "$DST"; done
LS=$(stat -c %s "$DST"); [ "$LS" = "$RS" ] && echo "$(date -u +%H:%M:%S) SIZE_OK $DST $LS" || { echo "$(date -u +%H:%M:%S) SIZE_BAD $DST local=$LS remote=$RS"; exit 1; }
R=$(cut -d' ' -f1 "$DST.remote_md5"); L=$(md5sum "$DST" | cut -d' ' -f1)
[ -n "$R" ] && [ "$R" = "$L" ] && echo "$(date -u +%H:%M:%S) MD5_OK $DST $L" || echo "$(date -u +%H:%M:%S) MD5_CHECK local=$L remote=$R $DST"
