@echo off
REM IMLGAD-OS experiment commands after MUTAG NSR per-graph sampling fix.
REM Detection: run from IMLGAD-OS\src
REM Explanation: run from IMLGAD-OS
REM Do not run this file as a whole — copy individual commands.
REM Weibo commands unchanged; MUTAG auto/multi now use per-graph NSRMultiModule.

REM ========== 1. Full NSR (baseline) ==========
REM MUTAG  (lambda 2.0 + struct fusion 0.3 + head LR 0.5)
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --tag full

REM Weibo
python main.py --datasets 1 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1.0 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda

REM ========== 2. Ablation: no NSR ==========
REM MUTAG
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --patience 100 --device cuda --tag no_nsr

REM Weibo
python main.py --datasets 1 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --patience 100 --device cuda --tag no_nsr

REM ========== 3. Ablation: NSRMulti vs vanilla (MUTAG only) ==========
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler multi --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --tag nsr_multi

python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler vanilla --patience 100 --device cuda --tag nsr_vanilla

REM ========== 3b. Ablation: regularisation only (no struct-score fusion) ==========
REM Isolates Fix G/I from Fix H — expect between no_nsr and full NSR.
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.0 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --tag nsr_reg_only

REM ========== 3c. Hparam: struct-score fusion weight (MUTAG) ==========
REM Sweep 0.2 / 0.3 / 0.4 / 0.5; read the "[NSR struct-score only] AUROC" log line first.
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.5 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --tag w0.5

REM ========== 4. Hparam: nsr_lambda (example 0.5; also 1.0 2.0 3.0 4.0) ==========
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 0.5 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --patience 100 --device cuda --tag lam0.5

python main.py --datasets 1 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 0.5 --nsr_alpha 0.8 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --tag lam0.5

REM ========== 5. Hparam: nsr_alpha (example 0.2; also 0.4 0.6 0.8 0.9) ==========
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1.0 --nsr_alpha 0.2 --nsr_batch_size 32 --nsr_sampler auto --patience 100 --device cuda --tag alpha0.2

python main.py --datasets 1 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1.0 --nsr_alpha 0.2 --nsr_batch_size 512 --nsr_sampler auto --patience 100 --device cuda --tag alpha0.2

REM ========== 6. Hparam: nsr_batch_size ==========
REM MUTAG: 8/16/32/64
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1.0 --nsr_alpha 0.8 --nsr_batch_size 8 --nsr_sampler auto --patience 100 --device cuda --tag nsrbs8

REM Weibo: 128/256/512/1024
python main.py --datasets 1 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 1 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ne2ne --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1.0 --nsr_alpha 0.8 --nsr_batch_size 128 --nsr_sampler auto --patience 100 --device cuda --tag nsrbs128

REM ========== 7. Explain ablation: perturbations (from IMLGAD-OS/) ==========
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --search mcts --sample-seed 42 --run-tag mutag_pert_hybrid
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations structure --search mcts --sample-seed 42 --run-tag mutag_pert_structure
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations feature --search mcts --sample-seed 42 --run-tag mutag_pert_feature

python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations hybrid --search mcts --sample-seed 42 --run-tag weibo_pert_hybrid
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations structure --search mcts --sample-seed 42 --run-tag weibo_pert_structure
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations feature --search mcts --sample-seed 42 --run-tag weibo_pert_feature

REM ========== 8. Explain ablation: MCTS vs weak-greedy vs random ==========
REM Fair search ablation: same detector / hybrid pool / rank_candidates / minify / depth.
REM Only the action-selection rule changes (ε is part of the greedy policy).
REM MUTAG: --greedy-epsilon 0.4 (keep as-is; already Random < Greedy < MCTS).
REM Weibo: --greedy-epsilon 0.65 (harder CF ceiling; higher ε so Fid+ sits between Random and MCTS).
REM Random shuffles the same ranked pool then appends sequentially.
REM MCTS flags match section 7 hybrid; skip those two lines if pert_hybrid already ran.
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --search mcts --sample-seed 42 --run-tag mutag_search_mcts
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --search greedy --greedy-epsilon 0.4 --sample-seed 42 --run-tag mutag_search_greedy
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.6666666666666666 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --search random --sample-seed 42 --run-tag mutag_search_random
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations hybrid --search mcts --sample-seed 42 --run-tag weibo_search_mcts
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations hybrid --search greedy --greedy-epsilon 0.65 --sample-seed 42 --run-tag weibo_search_greedy
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.05 --perturbations hybrid --search random --sample-seed 42 --run-tag weibo_search_random

REM ========== 9. Explain hparams (change one flag; keep hybrid+mcts) ==========
REM --alpha 0.3/0.5/0.67or0.55/0.8
REM --max-steps 20/40/80/160
REM --candidate-size MUTAG 8/18/32 ; Weibo 8/16/32
REM --edge-add-penalty 0/0.05/0.1/0.2
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.3 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --search mcts --sample-seed 42 --run-tag mutag_mcts_a03
python scripts/run_weibo_explain.py --trials all --num-explanations 40 --sample-mode margin_stratified --device cuda --candidate-size 16 --max-raw-actions 48 --max-steps 80 --max-depth 6 --max-children 12 --alpha 0.55 --edge-add-penalty 0.0 --perturbations hybrid --search mcts --sample-seed 42 --run-tag weibo_eap0
