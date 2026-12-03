#!/bin/bash
cd /home/user/work; mkdir -p runs logs
SYNC=/mnt/project-files/blueberry-cv/manuscript/kfold_80_20_329/arch_sweep_lc/runs
sync(){ mkdir -p $SYNC/$1; cp runs/$1/{args.json,params.json,log.jsonl,final.json,pred_val.csv,pred_test.csv,norm.json,split_used.json} $SYNC/$1/ 2>/dev/null; }
for a in resnet18 efficientnet_b0 googlenet alexnet; do for k in 0 1 2 3 4; do r=${a}_f$k
  [ -f runs/$r/final.json ] || python3 train.py --arch $a --split fold$k.json --out runs/$r --seed 0 >> logs/$r.out 2>&1; sync $r; echo DONE $r; done; done
for f in 0.25 0.5 0.75; do e=$(python3 -c "print(int(min(60/$f,120)))"); for k in 0 1 2 3 4; do r=lc_scnn_${f}_f$k
  [ -f runs/$r/final.json ] || python3 train.py --arch smallcnn --epochs $e --lr 1e-3 --blr 1.0 --frac $f --split fold$k.json --out runs/$r --seed 0 >> logs/$r.out 2>&1; sync $r; echo DONE $r; done; done
echo CHAIN_DONE
