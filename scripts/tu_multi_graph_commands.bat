@echo off
REM TU multi-graph commands. Copy one line; do not run this file as a whole.
REM 1) Prepare data from IMLGAD-OS\  (does not touch mutag)
REM 2) Detection from IMLGAD-OS\src
REM 3) Explanation from IMLGAD-OS\
REM Open-set split is the existing MUTAG leak-free multi-graph split.
REM Label 1 is the minority TU class, matching stored mutag/dgl/mutag0.

REM ---------- prepare ----------
python scripts/prepare_tu_multi_graph_datasets.py --datasets mutagenicity,nci1,aids,proteins --check-open-set

REM ---------- detection (run inside src\) ----------
python main.py --datasets mutagenicity/dgl/mutagenicity0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

python main.py --datasets nci1/dgl/nci1_0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

python main.py --datasets aids/dgl/aids0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM PROTEINS: main.py keeps dropout 0.2, sets l2 to 1e-4, nsr_score_weight 0,
REM and adds a graph-only linear readout. The command line below is unchanged.
REM Subtypes come from secondary structure. Node/graph, same as MUTAG.
python main.py --datasets proteins/dgl/proteins0 --pretrain_model graphmae --kernels gcn --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng --metric AUROC --trials 5 --open_set --use_nsr --nsr_lambda 1 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 --patience 100 --device cuda --report-avg-train-time --report-avg-infer-time --report-num-params --report-model-size-mb

REM ---------- explanation (run inside IMLGAD-OS\) ----------
python scripts/run_tu_multi_explain.py --dataset mutagenicity --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.8 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag mutagenicity_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_tu_multi_explain.py --dataset nci1 --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.8 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag nci1_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_tu_multi_explain.py --dataset aids --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.8 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag aids_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls

python scripts/run_tu_multi_explain.py --dataset proteins --trials all --num-explanations -1 --sample-mode all --device cuda --candidate-size 18 --max-raw-actions 72 --max-steps 80 --max-depth 6 --max-children 14 --alpha 0.8 --context-hops 1 --edge-add-penalty 0.05 --perturbations hybrid --sample-seed 42 --run-tag proteins_paper_honest_gpu --report-avg-explain-time --report-avg-oracle-calls
