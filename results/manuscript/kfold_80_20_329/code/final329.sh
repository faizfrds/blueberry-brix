cd /tmp/claude-0/-home-user/c7e3b087-ed35-5911-a22f-586dfcd9eb42/scratchpad/work329
for k in 2 3 4; do [ -f runs/scnn_$k/final.json ] || python3 train_scratch.py --arch smallcnn --epochs 60 --lr 1e-3 --blr 1.0 --split fold$k.json --out runs/scnn_$k --seed 0 >> runs/scnn_$k.out 2>&1; echo SCNN_$k; done
for k in 2 3 4; do
  [ -f preds_kf/fold$k/ridge_test.csv ] || python3 -I baselines_feat.py fold$k.json preds_kf/fold$k >> runs/feat_$k.out 2>&1
  [ -f preds_kf/fold$k/frozenvgg_test.csv ] || python3 -I frozen.py fold$k.json preds_kf/fold$k >> runs/frozen_$k.out 2>&1
done
echo FINAL_DONE
