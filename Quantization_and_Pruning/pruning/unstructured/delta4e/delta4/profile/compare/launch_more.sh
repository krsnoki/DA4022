#!/bin/bash
# Remaining ncu runs for one role on one GPU (as root on the GPU node): all matrices x all batches not yet profiled.
#   ROLE=<role> G=<gpu uuid> launch_more.sh
set -u
H="$(cd "$(dirname "$0")" && pwd)"; OWNER=$(stat -c %U "$H")
O=/tmp/cmp/${ROLE}_more; mkdir -p $O /tmp/cmp_home_${ROLE}_more
setsid nohup env ROLE=$ROLE OUT=$O CUDA_VISIBLE_DEVICES=$G PROF_SO=1 OMP_NUM_THREADS=8 HOME=/tmp/cmp_home_${ROLE}_more \
  PYTHONPATH=/home/$OWNER/.local/lib/python3.12/site-packages PATH=/usr/local/cuda-13.3/bin:$PATH \
  bash -c "MATRIX=gateup BATCHES='1 16 32' $H/run_role.sh; for m in qkv o down; do MATRIX=\$m BATCHES='1 8 16 32 64' $H/run_role.sh; done \
           > $O/run.log 2>&1; chmod -R a+rX $O; su - $OWNER -c 'cp -r $O/. $H/reports/'" < /dev/null > /dev/null 2>&1 &
echo "started $ROLE on $G"
