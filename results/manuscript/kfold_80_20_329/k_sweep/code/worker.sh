#!/bin/bash
# worker: claims (seed,k,fold) tasks in order and trains them; resumable
EP=30; R=/home/user/kcv/runs; SYNC=/mnt/project-files/blueberry-cv/manuscript/kfold_80_20_329/k_sweep/runs
mkdir -p $R/claims $SYNC
for s in 0 1 2; do for k in 2 3 4 5 6 7 8 9 10; do for ((f=0; f<k; f++)); do
  t=k${k}_s${s}_f${f}
  [ -f $R/k${k}_s${s}/fold$f/final.json ] && continue
  mkdir $R/claims/$t 2>/dev/null || continue
  NT=${NT:-2} python3 -I /home/user/kcv/scripts/kcv.py --k $k --seed $s --epochs $EP --only_fold $f --out $R >> $R/log_k${k}_s${s}.txt 2>&1
  mkdir -p $SYNC/k${k}_s${s}/fold$f; cp $R/k${k}_s${s}/folds.json $SYNC/k${k}_s${s}/ ; cp $R/k${k}_s${s}/fold$f/{final.json,pred_val.csv,pred_test.csv,log.jsonl} $SYNC/k${k}_s${s}/fold$f/ 2>/dev/null
  echo "$(date -u +%FT%T) DONE $t" >> $R/progress.txt
done; done; done
echo "$(date -u +%FT%T) WORKER_EXIT $1" >> $R/progress.txt
