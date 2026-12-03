cd /tmp/claude-0/-home-user/c7e3b087-ed35-5911-a22f-586dfcd9eb42/scratchpad/work329
for k in 0 1 2 3 4; do [ -f runs/vgg_$k/final.json ] || python3 train.py --split fold$k.json --out runs/vgg_$k --seed 0 >> runs/vgg_$k.out 2>&1; echo VGG_$k; done
echo VGG_DONE
