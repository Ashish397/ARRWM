# sourced by rb-score-*.sbatch  (rebuttal: new panel-A baselines, inference/scoring only)
R=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_scoring
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python      # read-only use of the arrwm env
C=$R/code; Q=$C/evaluation/quality
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TORCH_HOME=$R/torch_home
export AF_FLEET_DIR=$R/data AF_TILES_DIR=$R/data/tiles:$R/data/tiles_new OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
mkidx() {  # model out.csv [scenes-regex]
  $PY -c "import pandas as pd,re,sys;S=[f'r{w:02d}_{d}' for w in range(32) for d in 'F FR R BR B BL L FL'.split()];S=[s for s in S if re.match(sys.argv[3],s)];pd.DataFrame([(s,sys.argv[1]) for s in S],columns=['scene','model']).to_csv(sys.argv[2],index=False)" "$1" "$2" "${3:-.}"
}
scenes() { for w in $(seq -w 0 31); do for d in F FR R BR B BL L FL; do echo -n "r${w}_$d "; done; done; }
vlm() {  # gpu model out
  (cd $Q && CUDA_VISIBLE_DEVICES=$1 AF_VLM_MODELS=$2 AF_VLM_OUT=$3 $PY vlm_external.py $(scenes))
}
style() { # gpu index out
  (cd $Q && CUDA_VISIBLE_DEVICES=$1 AF_FLEET_INDEX=$2 AF_STYLE_OUT=$3 $PY fleet_style_6s.py)
}
popin() { # gpu index models outdir
  (cd $Q && CUDA_VISIBLE_DEVICES=$1 AF_FLEET_INDEX=$2 AF_POPIN_MODELS=$3 AF_POPIN_OUT=$4 $PY popin_fleet_all.py --span 6 --backend rtdetr)
}
h2h() {   # gpu model windows(csv) out
  (cd $C && CUDA_VISIBLE_DEVICES=$1 AF_ROOT=$C HH_BASE=$R/data/baselines HH_MODELS=$2 HH_WINDOWS=$3 HH_OUT=$4 $PY evaluation/headtohead_extract.py)
}
