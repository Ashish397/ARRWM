# conddisc tester env (sourced by every tn_tst_* sbatch). Same environment as the eval sbatches (tn_eval_r1d_dec13).
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
export TORCH_HOME=/scratch/u6ye/as1748.u6ye/torch_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T=$A/code/conddisc_tester                      # copy of scratchpad conddisc/tester/*.py
O=$A/out/conddisc_test                         # every output of the test lives here (inside as1748.u6ye)
R1D=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13
r1d_ckpt() { local s=$1 j=9353519; [ "$s" -gt 700 ] && j=9374431; printf "%s/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d3_dec13_j%s/phase1_step%07d.pt" "$R1D" "$j" "$s"; }
# GH200: keep host allocations / page cache on the 4 Grace NUMA nodes (memory note gh200-numa-hbm-spill)
NUMA=""; command -v numactl >/dev/null 2>&1 && NUMA="numactl --membind=0-3"
VC=(fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-street-20240322202353 fb-urban_other-20240502010603 fb-indoor-20240312072506 ego4d-bristol-05 sekai-walk-03)
mkdir -p $O
