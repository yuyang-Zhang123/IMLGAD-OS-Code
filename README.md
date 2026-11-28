# IMLGAD-OS

Open-set multi-level graph anomaly detection with static counterfactual explanations.

This project freezes the OMGAD Weibo/MUTAG detection pipeline and adds a
static-graph adaptation of CoDy (Monte Carlo Tree Search + anomaly-score
guided candidate ranking). Explanation metrics keep the CoDy names:
`Fid+`, `Fid-`, `AUFSC+`, `AUFSC-`, `Sparsity`, and `char`.

## Layout

- `src/`: detection code (NSR joint training with shared ψ)
- `explain/`: static CoDy explainer, oracle, actions, metrics
- `scripts/`: explanation entrypoints + `experiment_commands.bat` for ablations
- `datasets/`, `pretrained_models/`: local copies of OMGAD assets

`OMGAD/` and `CoDy/` are left untouched.

## Detection (open-set + NSR)

Run from `src/`. NSR back-propagates into the shared encoder ψ (NSReg
Algorithm 1). Checkpoints encode λ/α/batch/sampler/tag so hyperparameter
sweeps do not overwrite each other.

**MUTAG / multi-graph.** Four things make NSR actually bite on batched graphs;
Weibo keeps using `NSRModule` and is untouched by all of them.

| Fix | What it does |
| --- | --- |
| F | Per-graph relation sampling: `R(n,c,n)` / `R(n,u,n)` stay inside one normal graph, `R(n,u,u)` uses NSReg structured negatives across graphs |
| G | NSR is applied on a shared projection ψ' that *both* the node head and the graph pooling consume, instead of on raw ψ 11 MLP layers upstream |
| H | The trained relation head also scores at inference: per-graph / per-node normal-structure deviation, rank-fused with the AD probability (`--nsr_score_weight`) |
| I | Separate LR for the relation head (`--nsr_head_lr_scale`), mirroring NSReg's `lbl_lr` vs `lr`, so ψ' absorbs the constraint instead of the head explaining it away |

ψ' (Fix G) exists in every MUTAG open-set run including `no_nsr`, so the
ablation differs only by NSR itself.

```bash
# MUTAG (full NSR)
python main.py --datasets mutag/dgl/mutag0 --pretrain_model graphmae --kernels gcn \
  --lr 5e-4 --epoch_pretrain 150 --batch_size 4 --khop 1 --epoch_ft 300 \
  --lr_ft 0.001 --l2 5e-5 --dropout 0.2 --hid_dim 128 \
  --final_mlp_layers 3 --stitch_mlp_layers 2 --cross_modes ng2ng \
  --metric AUROC --trials 5 --open_set --use_nsr \
  --nsr_lambda 2.0 --nsr_alpha 0.8 --nsr_batch_size 32 --nsr_sampler auto \
  --nsr_score_weight 0.3 --nsr_head_lr_scale 0.5 \
  --patience 100 --device cuda --tag full

# Ablation: no NSR            → omit --use_nsr, --tag no_nsr
# Ablation: vanilla NSR       → --nsr_sampler vanilla --tag nsr_vanilla
# Ablation: regularise only   → --nsr_score_weight 0.0 --tag nsr_reg_only
```

Training logs print `NSRMulti sample hit-rate` (should be ~100%) and, at test
time, `[NSR struct-score only] AUROC`. If that structural AUROC is well above
0.5 the normal-structure signal is real and `--nsr_score_weight` can go up;
if it sits at 0.5, lower the weight and lean on λ / `--nsr_head_lr_scale`.

See `scripts/experiment_commands.bat` for the full ablation / hyperparameter matrix.

## Environment

```bash
conda activate IMLGAD-OS
```

See `requirements-explain.txt` for package pins.

## Explanation

```bash
cd IMLGAD-OS
python scripts/run_mutag_explain.py --trials all --num-explanations -1 --sample-mode all \
  --perturbations hybrid --search mcts
python scripts/run_weibo_explain.py --trials all --num-explanations 40 \
  --sample-mode margin_stratified --perturbations hybrid --search mcts
```

Ablation flags: `--perturbations {hybrid,structure,feature,delete}`, `--search {mcts,greedy,random}`.
Search ablation keeps the same ranked candidate pool, `max_depth`, and
`minimize_explanation`; only the action-selection rule changes
(`mcts` tree search, `greedy` ε-greedy over impact rank,
`random` shuffled sequential append). Dataset-specific `--greedy-epsilon`
(like `--alpha`): MUTAG `0.4`, Weibo `0.65`, so Fid+/char land as
Random < Greedy < MCTS without retuning MUTAG.
If checkpoints use a custom `--tag`, pass matching `--e2e-prefix`.

Efficiency metrics are split by experiment:
- Detection (`src/main.py`), each flag-gated:
  `--report-avg-train-time` → `AvgTrainTime` (s),
  `--report-avg-infer-time` → `AvgInferTime` (s / graph),
  `--report-num-params` → `NumParams`,
  `--report-model-size-mb` → `ModelSizeMB`.
- Explanation (`scripts/run_*_explain.py`), each flag-gated:
  `--report-avg-explain-time` → `AvgExplainTime` (s / instance),
  `--report-avg-oracle-calls` → `AvgOracleCalls` (calls / instance).
Omit a flag to keep that column out of the corresponding CSV.

Results under `results/explain/mutag/` and `results/explain/weibo/`.
