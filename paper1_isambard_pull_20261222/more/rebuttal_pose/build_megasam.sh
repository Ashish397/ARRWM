#!/bin/bash
# login-node build of MegaSaM CUDA extensions (sm_90), light: MAX_JOBS=4
module load cuda/12.6 gcc-native/13.2 2>&1
export CC=gcc CXX=g++ CUDA_HOME=${CUDA_HOME:-$(dirname $(dirname $(which nvcc)))}
export MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=9.0
source /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/venv/bin/activate
export PYTHONPATH=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/sysconf
cd /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/src/mega-sam/base
sed -i "s/-gencode=arch=compute_70,code=sm_70/-gencode=arch=compute_90,code=sm_90/; /compute_75\|compute_80\|compute_86/d" setup.py
which nvcc gcc; nvcc --version | tail -2; gcc --version | head -1; echo CUDA_HOME=$CUDA_HOME
time nice -n 10 python setup.py install 2>&1 | grep -v "^copying\|^creating" | tail -60
python -c "import torch, lietorch, droid_backends; print(\"OK ext\")"
