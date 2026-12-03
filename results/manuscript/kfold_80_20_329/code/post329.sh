set -e
cd /tmp/claude-0/-home-user/c7e3b087-ed35-5911-a22f-586dfcd9eb42/scratchpad/work329
python3 agg_kfold.py > agg.out
mkdir -p out/fig
python3 metrics.py '{"Small CNN (scratch, tuned)":"kf_preds/smallcnn","VGG16-BN (fine-tuned)":"kf_preds/vgg","Frozen VGG16-BN + ridge":"kf_preds/frozenvgg","Features + ridge":"kf_preds/ridge","Features + random forest":"kf_preds/rf","Training mean":"kf_preds/mean"}' out/final > out/metrics.out
cp kf_preds/smallcnn_val.csv out/pred_val.csv; cp kf_preds/smallcnn_test.csv out/pred_test.csv
cd out && python3 ../tables329.py > tables.out && python3 ../plotsKF.py
echo POST_OK
