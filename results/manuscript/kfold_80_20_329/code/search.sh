cd /tmp/claude-0/-home-user/c7e3b087-ed35-5911-a22f-586dfcd9eb42/scratchpad/work329
mkdir -p runs/search
run(){ n=$1; shift; for k in 0 1; do [ -f runs/search/${n}_f$k/final.json ] || python3 train_scratch.py --arch smallcnn --epochs 60 --lr 1e-3 --blr 1.0 --split fold$k.json --seed 0 --out runs/search/${n}_f$k "$@" >> runs/search/${n}_f$k.out 2>&1; done; echo DONE_$n; }
run c0_base
run c1_lr3e-3 --lr 3e-3
run c2_wbrix4 --wbrix 4
run c3_reg --drop 0.5 --wd 1e-3
# c4 skipped (2x slower)
echo SEARCH_DONE
