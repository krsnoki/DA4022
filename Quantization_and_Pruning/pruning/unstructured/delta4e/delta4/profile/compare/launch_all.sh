#!/bin/bash
# Launch the 4 comparative profiles in parallel, one role per bare-metal GPU (run as root on the GPU node).
#   GPUS="uuid_ours uuid_spinfer uuid_flashllm uuid_zipgemm" launch_all.sh
# Each role writes to /tmp/cmp/<role> (root cannot write the NFS home), then copies into reports/ as the owner.
set -u
: "${GPUS:?}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OWNER=$(stat -c %U "$HERE")
set -- $GPUS
i=0
for ROLE in ours spinfer flashllm zipgemm; do
  i=$((i+1)); G=${!i}
  mkdir -p /tmp/cmp/$ROLE /tmp/cmp_home_$ROLE
  setsid nohup env ROLE=$ROLE OUT=/tmp/cmp/$ROLE CUDA_VISIBLE_DEVICES=$G PROF_SO=1 OMP_NUM_THREADS=8 HOME=/tmp/cmp_home_$ROLE \
    PYTHONPATH=/home/$OWNER/.local/lib/python3.12/site-packages PATH=/usr/local/cuda-13.3/bin:$PATH \
    bash -c "$HERE/run_role.sh > /tmp/cmp/$ROLE/run.log 2>&1; chmod -R a+rX /tmp/cmp/$ROLE; \
             su - $OWNER -c 'cp -r /tmp/cmp/$ROLE/. $HERE/reports/'" < /dev/null > /dev/null 2>&1 &
  echo "started $ROLE on $G"
done
