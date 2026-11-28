@echo off
REM Single-graph open-set commands. Copy one line; do not run this file as a whole.
REM 1) Prepare data from IMLGAD-OS\  (Weibo is not re-downloaded)
REM 2) Detection from IMLGAD-OS\src
REM 3) Explanation from IMLGAD-OS\
REM Open-set split is the Weibo leak-free split: anomaly clustering into
REM seen/unseen, unseen nodes removed from the train graph, ratios 0.4/0.2.

REM ---------- prepare ----------
python scripts/prepare_single_graph_datasets.py --datasets amazon,yelp,tolokers,questions,reddit
REM T-Finance: put the BWGNN/GADBench graph at datasets\raw\tfinance first
python scripts/prepare_single_graph_datasets.py --datasets tfinance

REM ---------- detection (run inside src\) ----------
REM Reddit (hid_dim 64). Degree subtypes are orthogonal in attribute space,
REM so the recipe turns on the normal-deviation head (not the raw-feature skip).
REM Retrain before explaining; old checkpoints do not contain those statistics.
REM One-shot script: scripts\run_reddit.bat or scripts/run_reddit.sh
python main.py --datasets reddit --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM Amazon (YelpChi companion, homo union; hid_dim 64)
python main.py --datasets amazon --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM YelpChi (hid_dim 64)
python main.py --datasets yelp --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM Tolokers: rebuild tolokers-els first. main.py only turns on the raw-feature
REM skip. Subtypes come from degree, attributes stay 10-d. Weibo is unchanged.
python main.py --datasets tolokers --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM Questions: rebuild questions-els first. 301-d text plus one log-degree
REM column; cluster on text; raw-feature skip and class-balanced loss.
python main.py --datasets questions --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM T-Finance (hid_dim 64)
python main.py --datasets tfinance --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM ---------- explanation (run inside IMLGAD-OS\) ----------
python scripts/run_single_graph_explain.py --dataset reddit --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag reddit_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_single_graph_explain.py --dataset amazon --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag amazon_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_single_graph_explain.py --dataset yelp --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag yelpchi_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_single_graph_explain.py --dataset tolokers --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag tolokers_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_single_graph_explain.py --dataset questions --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag questions_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_single_graph_explain.py --dataset tfinance --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag tfinance_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls
