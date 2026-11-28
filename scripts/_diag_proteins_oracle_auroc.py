"""One-shot diagnostic: oracle vs detector PROTEINS trial-0 AUROC."""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from e2e_models import UnifyMLPDetector  # noqa: E402
from explain.oracle import OMGADOracle  # noqa: E402
from pretrain_models import GraphMAE  # noqa: E402
from utils import Dataset, detection_recipe, set_seed  # noqa: E402


def main() -> None:
    rel = "proteins/dgl/proteins0"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    trial = 0

    torch.use_deterministic_algorithms(False)
    prefix = str(PROJECT_ROOT / "datasets" / "unified") + os.sep
    dataset = Dataset(
        rel, prefix=prefix, sp_type="star+norm", labels_have="ng", open_set=True
    )
    dataset.prepare_dataset(total_trials=5)
    dataset.make_sp_matrix_graph_list(khop=1, load_kg=True)

    set_seed(3407 + trial * 10)
    args = Namespace(
        device=device,
        open_set=True,
        use_nsr=True,
        nsr_lambda=1.0,
        nsr_alpha=0.8,
        nsr_batch_size=32,
        nsr_sampler="auto",
        nsr_score_weight=0.3,
        nsr_head_lr_scale=0.5,
        batch_size=4,
        khop=1,
        act_ft="ReLU",
        stitch_mlp_layers=2,
        final_mlp_layers=3,
        dropout=0.2,
        node_loss_weight=1.0,
        edge_loss_weight=1.0,
        graph_loss_weight=1.0,
        metric="AUROC",
        lr_ft=0.001,
        l2=5e-5,
        decay_step=100,
        decay_rate=1.0,
        epoch_ft=300,
        patience=100,
    )
    recipe = detection_recipe(rel)
    print("RECIPE:", recipe)
    args.balance_classes = recipe["balance_classes"]
    args.raw_feature_skip = recipe["raw_feature_skip"]
    args.balance_by_graph = recipe["balance_by_graph"]
    args.graph_stat_logit = recipe["graph_stat_logit"]
    if recipe["nsr_score_weight"] is not None:
        args.nsr_score_weight = recipe["nsr_score_weight"]
    print(
        "flags:",
        args.raw_feature_skip,
        args.graph_stat_logit,
        args.nsr_score_weight,
        args.balance_classes,
        args.balance_by_graph,
    )

    pretrain = GraphMAE(
        in_dim=dataset.in_dim,
        hid_dim=128,
        num_layer=2,
        drop_ratio=0.2,
        act="leakyrelu",
        norm="",
        residual=recipe["residual"],
        mask_ratio=0.5,
        encoder_type="gcn",
        decoder_type="gcn",
        replace_ratio=0.0,
        conv_self_loop=recipe["conv_self_loop"],
    ).to(device)
    pretrain_path = (
        PROJECT_ROOT
        / "pretrained_models"
        / "graphmae-gcn-gcn_proteins.dgl.proteins0_openset_improved_150.pt"
    )
    pretrain.load_state_dict(torch.load(pretrain_path, map_location=device))
    loaders = dataset.get_graph_and_sp_dataloaders(4, trial_id=trial)
    detector = UnifyMLPDetector(
        pretrain, dataset, loaders, cross_mode="ng2ng", args=args
    )

    e2e_path = (
        PROJECT_ROOT
        / "pretrained_models"
        / (
            "e2e_graphmae-gcn-gcn_proteins.dgl.proteins0_"
            "openset_improved_nsr1.0_a0.8_bs32_auto_hlr0.5_300_trial0.pt"
        )
    )
    sd = torch.load(e2e_path, map_location=device)
    model_keys = set(detector.model.state_dict().keys())
    ckpt_keys = set(sd.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    print("missing keys:", missing)
    print("unexpected keys:", unexpected)
    print(
        "raw_skip in model/ckpt:",
        any("raw_skip" in k for k in model_keys),
        any("raw_skip" in k for k in ckpt_keys),
    )
    print(
        "graph_stat in model/ckpt:",
        any("graph_stat" in k for k in model_keys),
        any("graph_stat" in k for k in ckpt_keys),
    )
    incompat = detector.model.load_state_dict(sd, strict=False)
    print("strict=False missing:", incompat.missing_keys)
    print("strict=False unexpected:", incompat.unexpected_keys)
    detector.model.eval()
    print(
        "model flags:",
        detector.model.raw_feature_skip,
        detector.model.graph_stat_logit,
        "nsr_w",
        detector.nsr_score_weight,
        "struct",
        detector.use_struct_score,
    )

    labels_dict_test = {k: [] for k in detector.output_route}
    probs_dict_test = {k: [] for k in detector.output_route}
    for batched_data in detector.test_dataloader:
        batched_graph, batched_labels_dict, batched_khop_graph = batched_data
        batched_graph = batched_graph.to(device)
        for k, v in batched_labels_dict.items():
            if k[0] in detector.output_route:
                labels_dict_test[k[0]].append(v)
        batched_khop_graph = batched_khop_graph.to(device)
        with torch.no_grad():
            logits_dict = detector.model(
                batched_graph,
                batched_graph.ndata["feature"],
                batched_khop_graph,
                scen="test",
            )
            probs = detector.get_probs(logits_dict)
            for k in probs:
                probs_dict_test[k].append(probs[k])
    for k in detector.output_route:
        labels_dict_test[k] = torch.cat(labels_dict_test[k])
        probs_dict_test[k] = torch.cat(probs_dict_test[k])
    print("DETECTOR eval:", detector.eval(labels_dict_test, probs_dict_test, eval_type="all"))

    def build(graph):
        sp_graph = dataset._create_sp_matrix_for_graph(graph, khop=1)
        if "pw" in sp_graph.edata:
            sp_graph.edata["pw"] = torch.nan_to_num(sp_graph.edata["pw"])
        return sp_graph

    oracle = OMGADOracle(model=detector.model, sp_builder=build, device=device, route="g")
    test_indices = dataset.graph_test_masks[:, trial].nonzero().reshape(-1).tolist()
    scored = []
    for gi in test_indices:
        g = dataset.graph_list[gi]
        scored.append((gi, int(dataset.graph_label_openset[gi]), oracle.score_graph(g)))
    scores = np.array([s[2] for s in scored])
    labels = np.array([1 if s[1] > 0 else 0 for s in scored])
    print("ORACLE AUROC:", float(roc_auc_score(labels, scores)))
    print("oracle range", float(scores.min()), float(scores.max()), float(scores.mean()))
    print(
        "det g range",
        float(probs_dict_test["g"].min()),
        float(probs_dict_test["g"].max()),
        float(probs_dict_test["g"].mean()),
    )
    print("n graphs", len(scored), int(labels_dict_test["g"].numel()))

    # Ablation: recipe flags OFF (common bug)
    set_seed(3407 + trial * 10)
    args_bad = Namespace(**vars(args))
    args_bad.raw_feature_skip = False
    args_bad.graph_stat_logit = False
    args_bad.nsr_score_weight = 0.3
    args_bad.balance_classes = False
    args_bad.balance_by_graph = False
    pretrain2 = GraphMAE(
        in_dim=dataset.in_dim,
        hid_dim=128,
        num_layer=2,
        drop_ratio=0.2,
        act="leakyrelu",
        norm="",
        residual=False,
        mask_ratio=0.5,
        encoder_type="gcn",
        decoder_type="gcn",
        replace_ratio=0.0,
        conv_self_loop=False,
    ).to(device)
    pretrain2.load_state_dict(torch.load(pretrain_path, map_location=device))
    det_bad = UnifyMLPDetector(
        pretrain2, dataset, loaders, cross_mode="ng2ng", args=args_bad
    )
    mk = set(det_bad.model.state_dict().keys())
    print("BAD missing:", sorted(mk - ckpt_keys)[:30])
    print("BAD unexpected:", sorted(ckpt_keys - mk)[:30])
    incompat_bad = det_bad.model.load_state_dict(sd, strict=False)
    print("BAD load missing:", incompat_bad.missing_keys)
    print("BAD load unexpected:", incompat_bad.unexpected_keys)
    det_bad.model.eval()
    oracle_bad = OMGADOracle(
        model=det_bad.model, sp_builder=build, device=device, route="g"
    )
    bad_scores = np.array([oracle_bad.score_graph(dataset.graph_list[gi]) for gi in test_indices])
    print("ORACLE without recipe AUROC:", float(roc_auc_score(labels, bad_scores)))


if __name__ == "__main__":
    main()
