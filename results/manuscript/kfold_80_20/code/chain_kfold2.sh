cd /tmp/claude-0/-home-user/c7e3b087-ed35-5911-a22f-586dfcd9eb42/scratchpad/work
for k in 0 1 2 3 4; do [ -f runs/kfold/vgg_$k/final.json ] || { python3 train.py --split fold$k.json --out runs/kfold/vgg_$k --seed 0 >> runs/kfold/vgg_$k.out 2>&1; }; echo VGG_$k; done
for k in 0 1 2 3 4; do [ -f runs/kfold/scnn_$k/final.json ] || { python3 train_scratch.py --arch smallcnn --epochs 60 --lr 1e-3 --blr 1.0 --split fold$k.json --out runs/kfold/scnn_$k --seed 0 >> runs/kfold/scnn_$k.out 2>&1; }; echo SCNN_$k; done
echo CHAIN_DONE
