@echo off
REM Reddit only: open-set detection, then node explanations.
REM Other datasets are not trained and their result files are not changed.
REM Retrain before explaining. An old Reddit checkpoint has no
REM normal-deviation statistics and the explainer will reject it.
setlocal
set "ROOT=%~dp0.."

echo === Reddit detection ===
pushd "%ROOT%\src"
python main.py --datasets reddit --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 64 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb
if errorlevel 1 (
  popd
  exit /b 1
)
popd

echo === Reddit explanation ===
pushd "%ROOT%"
python scripts/run_single_graph_explain.py --dataset reddit --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.7 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag reddit_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
