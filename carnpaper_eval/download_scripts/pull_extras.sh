#!/bin/bash
# Small paper-2 extras from Isambard (all text/code/bundles, files <= 50 MB each): eval seed bundles, analysis code,
# training logs + run folders' small files, panel source provenance.
H=as1748.u6ye@u6ye.aip2.isambard; D=/home/ashish/CARNpaper; A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
R="rsync -a --partial --max-size=50m -e ssh"
go() { $R "${@:3}" "$H:$1" "$2" && echo "$(date -u +%H:%M:%S) OK $2" || echo "$(date -u +%H:%M:%S) FAILED $1"; }
mkdir -p $D/seed_contexts $D/eval_code $D/train_logs
go $A/out/eval64_dec15/bundles/ $D/seed_contexts/eval64_frodobots_bundles/
go $A/bundles/ $D/seed_contexts/analysis_bundles/
go /projects/u6ye/as1748.u6ye/u6qf_copy/panel32_v3_stage/ $D/seed_contexts/panel32_v3_stage_meta/ --include=*/ --include=*.json --include=*.csv --include=*.txt --include=*.md --exclude=*
go $A/ $D/eval_code/tn_explore_analysis/ --exclude=out/ --exclude=ckpt/ --exclude=bundles/ --exclude=__pycache__/ --include=*/ --include=*.py --include=*.sh --include=*.sbatch --include=*.json --include=*.md --include=*.txt --include=*.yaml --exclude=*
L=/scratch/u6ye/as1748.u6ye/ARRWM/logs
for r in dmd10k_phase3_pureroll_asdesigned_dec11_2n_R1d_TNFM_b8_dec18 dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOTN_b8_dec18 dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_NOCARN_b8_dec18 dmd10k_phase3_pureroll_asdesigned_dec11_2n_FMabl_GAUSS_b8_dec18 dmd10k_phase3_pureroll_asdesigned_dec11_1n_FMabl_MSEODE_b4_dec18; do
  go $L/$r/ $D/train_logs/$r/ --exclude=*.pt
done
go /projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/logs/ $D/train_logs/job_logs/ --include=*9578458* --include=*9600275* --include=*9600329* --include=*9600332* --include=*9615865* --exclude=*/ --exclude=*
echo "$(date -u +%H:%M:%S) EXTRAS_DONE $(du -sh $D --exclude=checkpoints | cut -f1)"
