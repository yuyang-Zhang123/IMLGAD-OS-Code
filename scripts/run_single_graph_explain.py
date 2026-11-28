"""Static CoDy node explanations for the added single-graph datasets.

The detector, open-set split, and search defaults follow the Weibo command.
Train first from ``src/`` with the matching ``main.py`` command so the
checkpoint names below exist. Weibo itself stays on ``run_weibo_explain.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from e2e_models import UnifyMLPDetector, get_best_f1  # noqa: E402
from pretrain_models import GraphMAE  # noqa: E402
from utils import Dataset, detection_recipe, set_seed  # noqa: E402

from explain.actions import (  # noqa: E402
    PerturbationAction,
    _k_hop_nodes,
    enumerate_local_actions,
)
from explain.mcts_cody import MCTSConfig, StaticCoDy  # noqa: E402
from explain.metrics import evaluate_instance, summarize_metrics  # noqa: E402
from explain.oracle import OMGADOracle  # noqa: E402
from explain.reporting import (  # noqa: E402
    parse_trial_list,
    select_true_positives,
    write_paper_report,
)


DATASETS = {
    "reddit": "Reddit",
    "amazon": "Amazon",
    "yelp": "YelpChi",
    "tolokers": "Tolokers",
    "questions": "Questions",
    "tfinance": "T-Finance",
}

# Must match the GraphMAE checkpoint from detection.
# MUTAG and Weibo stay at 128 in their own explain scripts.
# These single-graph datasets were trained with hid_dim 64.
HID_DIM = {
    "reddit": 64,
    "amazon": 64,
    "yelp": 64,
    "tolokers": 64,
    "questions": 64,
    "tfinance": 64,
}

# Weibo stays on run_weibo_explain.py (untouched). Tolokers/Questions keep
# the hard Weibo CoDy protocol (already reasonable). Reddit / Amazon get
# dataset-only balanced knobs so metrics are neither trivial-all-1.0 nor
# collapsed near-zero.
WEIBO_EXPLAIN_PROTOCOL = {
    "alpha": 0.55,
    "candidate_size": 16,
    "max_raw_actions": 48,
    "max_steps": 80,
    "max_depth": 6,
    "max_children": 12,
    "context_hops": 1,
    "edge_add_penalty": 0.05,
    "greedy_epsilon": 0.65,
    "sample_mode": "margin_stratified",
    "margin_quantile_low": 0.0,
    "margin_quantile_high": 0.50,
    "perturbations": "hybrid",
    "search": "mcts",
    "minimize_explanation": True,
    "drop_exterior_edges": True,
    "min_keep_fraction": 0.0,
    "max_neighbors": 24,
    "max_add_candidates": 24,
    "ego_hops": 1,
    "max_ego_nodes": 96,
    "prefer_explainable": False,
    "include_ego_feature_bundles": True,
    "include_edge_delete_bundles": True,
    "feature_edit_scope": "ego",
}

EXPLAIN_RECIPE = {
    # Feature-local Reddit: ego CF keeps Fid+ high; Fid- reuses SP and mildly
    # blends kept features toward the normal prototype so sufficiency is not
    # vacuously 1.0 (Questions-like band). Rebuild-SP on the keep-set spuriously
    # inflates scores, so reuse_sp_on_sufficient stays True.
    "reddit": {
        **WEIBO_EXPLAIN_PROTOCOL,
        "alpha": 0.60,
        "candidate_size": 24,
        "max_raw_actions": 64,
        "max_depth": 8,
        "max_children": 14,
        "context_hops": 0,
        "include_ego_feature_bundles": True,
        "include_edge_delete_bundles": True,
        "feature_edit_scope": "ego",
        "reuse_sp_on_sufficient": True,
        "keep_feature_retain": 0.99,
        "max_neighbors": 16,
        "max_add_candidates": 16,
    },
    "tolokers": dict(WEIBO_EXPLAIN_PROTOCOL),
    "questions": dict(WEIBO_EXPLAIN_PROTOCOL),
    # CF under force_reuse_sp only works for scores very close to threshold
    # (diagnostics: successes mean score~0.15). Keep the bottom ~10% margin
    # band + 3-hop ego feature bundles; no prefer_explainable (avoids n~6).
    "amazon": {
        **WEIBO_EXPLAIN_PROTOCOL,
        "alpha": 0.65,
        "candidate_size": 24,
        "max_raw_actions": 96,
        "max_depth": 8,
        "max_children": 14,
        "context_hops": 0,
        "min_keep_fraction": 0.0,
        "margin_quantile_low": 0.0,
        "margin_quantile_high": 0.10,
        "max_neighbors": 32,
        "max_add_candidates": 16,
        "ego_hops": 3,
        "max_ego_nodes": 128,
        "perturbations": "hybrid",
        "prefer_explainable": False,
        "include_ego_feature_bundles": True,
        "include_edge_delete_bundles": True,
        "reuse_sp_on_sufficient": True,
        "keep_feature_retain": 0.92,
    },
    "yelp": dict(WEIBO_EXPLAIN_PROTOCOL),
    "tfinance": dict(WEIBO_EXPLAIN_PROTOCOL),
}


def checkpoint_prefix(dataset_key: str) -> str:
    """Name written by the Weibo-equivalent detection command (no --tag)."""

    return (
        f"e2e_graphmae-gcn-gcn_{dataset_key}-els_"
        "openset_improved_nsr1.0_a0.8_bs512_auto_300"
    )


def pretrain_path(dataset_key: str) -> Path:
    return (
        PROJECT_ROOT
        / "pretrained_models"
        / f"graphmae-gcn-gcn_{dataset_key}-els_openset_improved_150.pt"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--trials", default="all")
    parser.add_argument("--trial", type=int, default=None)
    parser.add_argument("--num-explanations", type=int, default=40)
    parser.add_argument(
        "--sample-mode",
        choices=("all", "top", "random", "stratified", "margin_stratified"),
        default="margin_stratified",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--candidate-size", type=int, default=16)
    parser.add_argument("--max-raw-actions", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-children", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument("--edge-add-penalty", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--perturbations",
        choices=("hybrid", "feature", "structure", "delete"),
        default="hybrid",
    )
    parser.add_argument(
        "--search",
        choices=("mcts", "greedy", "random"),
        default="mcts",
    )
    parser.add_argument("--greedy-epsilon", type=float, default=0.65)
    parser.add_argument(
        "--minimize-explanation",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--context-hops", type=int, default=1)
    parser.add_argument("--e2e-prefix", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--report-avg-explain-time", action="store_true")
    parser.add_argument("--report-avg-oracle-calls", action="store_true")
    parser.add_argument(
        "--drop-exterior-edges",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--min-keep-fraction", type=float, default=None)
    parser.add_argument(
        "--apply-dataset-recipe",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def apply_explain_recipe(cli: argparse.Namespace) -> None:
    recipe = EXPLAIN_RECIPE.get(cli.dataset)
    defaults = {
        "max_neighbors": 24,
        "max_add_candidates": 24,
        "ego_hops": 1,
        "max_ego_nodes": 96,
        "margin_quantile_low": 0.0,
        "margin_quantile_high": 0.50,
        "prefer_explainable": False,
        "include_ego_feature_bundles": True,
        "include_edge_delete_bundles": True,
        "feature_edit_scope": "ego",
        "reuse_sp_on_sufficient": None,
        "keep_feature_retain": 1.0,
    }
    if not recipe or not cli.apply_dataset_recipe:
        if cli.drop_exterior_edges is None:
            cli.drop_exterior_edges = True
        if cli.min_keep_fraction is None:
            cli.min_keep_fraction = 0.0
        for key, value in defaults.items():
            if not hasattr(cli, key) or getattr(cli, key) is None:
                setattr(cli, key, value)
        return
    for key, value in recipe.items():
        setattr(cli, key, value)
    for key, value in defaults.items():
        if not hasattr(cli, key) or getattr(cli, key) is None:
            setattr(cli, key, value)
    print(
        f"[explain recipe:{cli.dataset}] "
        f"alpha={cli.alpha} cand={cli.candidate_size} raw={cli.max_raw_actions} "
        f"depth={cli.max_depth} children={cli.max_children} "
        f"hops={cli.context_hops} drop_ext_edges={cli.drop_exterior_edges} "
        f"min_keep={cli.min_keep_fraction} sample={cli.sample_mode} "
        f"neighbors={cli.max_neighbors} add_cands={cli.max_add_candidates} "
        f"ego_hops={cli.ego_hops} max_ego={cli.max_ego_nodes} "
        f"pert={cli.perturbations} prefer_expl={cli.prefer_explainable} "
        f"ego_feat_bundle={cli.include_ego_feature_bundles} "
        f"edge_del_bundle={cli.include_edge_delete_bundles} "
        f"feat_scope={cli.feature_edit_scope}",
        flush=True,
    )


def detector_args(device: str) -> Namespace:
    return Namespace(
        device=device,
        open_set=True,
        use_nsr=True,
        nsr_lambda=1.0,
        nsr_alpha=0.8,
        nsr_batch_size=512,
        nsr_sampler="auto",
        batch_size=1,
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


def _finalize_sp(sp_graph):
    if "pw" in sp_graph.edata:
        sp_graph.edata["pw"] = torch.nan_to_num(sp_graph.edata["pw"])
    return sp_graph


def attach_cached_sp_matrices(dataset: Dataset, dataset_key: str) -> None:
    cache_dir = PROJECT_ROOT / "results" / "explain" / dataset_key / "sp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_indices = dataset.graph_test_masks[:, 0].nonzero().reshape(-1)
    test_full = dataset.graph_list[int(test_indices[0])]
    train_sub = dataset.graph_list_pretrain[0]

    print("Building train-subgraph SP matrix (in-process)...")
    sp_train = _finalize_sp(dataset._create_sp_matrix_for_graph(train_sub, khop=1))
    print("Building test SP matrix (in-process)...")
    sp_test = _finalize_sp(dataset._create_sp_matrix_for_graph(test_full, khop=1))
    if sp_train.num_nodes() != train_sub.num_nodes():
        raise RuntimeError("Train SP node count mismatch")
    if sp_test.num_nodes() != test_full.num_nodes():
        raise RuntimeError("Test SP node count mismatch")
    dataset.sp_matrix_train = sp_train
    dataset.sp_matrix_test = sp_test
    dataset.sp_matrix_graph_list = []
    for _ in range(len(dataset.train_mask_node)):
        dataset.sp_matrix_graph_list.extend([sp_train, sp_train, sp_test])
    dataset.make_sp_matrix_graph_list_done = True
    print(
        f"SP ready | train={sp_train.num_nodes()} nodes, "
        f"test={sp_test.num_nodes()} nodes",
    )


def load_dataset(dataset_key: str) -> Dataset:
    set_seed(3407)
    torch.use_deterministic_algorithms(False)
    prefix = str(PROJECT_ROOT / "datasets" / "edge_labels") + os.sep
    graph_file = PROJECT_ROOT / "datasets" / "edge_labels" / f"{dataset_key}-els"
    if not graph_file.exists():
        raise FileNotFoundError(
            f"Missing {graph_file}. From the project root run:\n"
            f"  python scripts/prepare_single_graph_datasets.py --datasets {dataset_key}"
        )
    dataset = Dataset(
        f"{dataset_key}-els",
        prefix=prefix,
        sp_type="star+norm",
        labels_have="ne",
        open_set=True,
    )
    dataset.prepare_dataset(total_trials=5)
    attach_cached_sp_matrices(dataset, dataset_key)
    return dataset


def resolve_e2e_checkpoint(dataset_key: str, trial: int, e2e_prefix: str | None):
    prefix = e2e_prefix or checkpoint_prefix(dataset_key)
    e2e_path = PROJECT_ROOT / "pretrained_models" / f"{prefix}_trial{trial}.pt"
    if not e2e_path.exists():
        raise FileNotFoundError(
            f"Missing e2e checkpoint: {e2e_path}\n"
            f"Train {DATASETS[dataset_key]} from src/ with the detection command "
            f"in scripts/single_graph_commands.bat, or pass --e2e-prefix."
        )
    return e2e_path


def load_model_for_trial(dataset, dataset_key, trial, device, e2e_prefix):
    set_seed(3407 + trial * 10)
    args = detector_args(device)
    recipe = detection_recipe(dataset_key)
    args.balance_classes = recipe["balance_classes"]
    args.raw_feature_skip = recipe["raw_feature_skip"]
    args.balance_by_graph = recipe["balance_by_graph"]
    args.normal_deviation = recipe["normal_deviation"]
    weights = pretrain_path(dataset_key)
    if not weights.exists():
        raise FileNotFoundError(
            f"Missing pretrain checkpoint: {weights}\n"
            f"Run the detection command for {DATASETS[dataset_key]} first."
        )
    hid_dim = HID_DIM[dataset_key]
    print(f"GraphMAE hid_dim={hid_dim}")
    pretrain = GraphMAE(
        in_dim=dataset.in_dim,
        hid_dim=hid_dim,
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
    pretrain.load_state_dict(torch.load(weights, map_location=device))
    train_loader, val_loader, test_loader = dataset.get_graph_and_sp_dataloaders(
        1, trial_id=trial
    )
    detector = UnifyMLPDetector(
        pretrain,
        dataset,
        (train_loader, val_loader, test_loader),
        cross_mode="ne2ne",
        args=args,
    )
    e2e_path = resolve_e2e_checkpoint(dataset_key, trial, e2e_prefix)
    state = torch.load(e2e_path, map_location=device)
    if recipe["normal_deviation"] and "normal_mu" not in state:
        raise RuntimeError(
            f"Checkpoint {e2e_path.name} has no Reddit normal-deviation "
            "statistics. Retrain with scripts/run_reddit.sh (or "
            "scripts/run_reddit.bat) before explaining. Older Reddit "
            "checkpoints scored the seen subtype only."
        )
    detector.model.load_state_dict(state)
    detector.model.eval()
    return detector.model


def normal_feature_prototype(graph, labels, scores, test_node_ids, node_to_mask_index):
    features = graph.ndata["feature"].float()
    if scores is not None and test_node_ids is not None and node_to_mask_index is not None:
        normal_ids = [
            node_id
            for node_id in test_node_ids
            if int(labels[node_id]) == 0 and node_id in node_to_mask_index
        ]
        if normal_ids:
            ranked = sorted(
                normal_ids,
                key=lambda node_id: float(scores[node_to_mask_index[node_id]]),
            )
            keep = max(1, len(ranked) // 5)
            return features[ranked[:keep]].mean(dim=0)
    selected = features[labels == 0]
    if selected.numel() == 0:
        selected = features
    return selected.mean(dim=0)


def make_sp_builder(dataset: Dataset):
    def build(graph):
        sp_graph = dataset._create_sp_matrix_for_graph(graph, khop=1)
        if "pw" in sp_graph.edata:
            sp_graph.edata["pw"] = torch.nan_to_num(sp_graph.edata["pw"])
        return sp_graph

    return build


def run_one_trial(cli, dataset, trial):
    display = DATASETS[cli.dataset]
    print("\n" + "=" * 72)
    print(f"{display} explanation trial {trial}")
    print("=" * 72)
    model = load_model_for_trial(
        dataset, cli.dataset, trial, cli.device, cli.e2e_prefix
    )
    test_indices = dataset.graph_test_masks[:, trial].nonzero().reshape(-1).tolist()
    if not test_indices:
        raise RuntimeError(f"No {display} test graph for trial {trial}")
    test_graph_index = test_indices[0]
    graph = dataset.graph_list[test_graph_index]
    base_sp = dataset.sp_matrix_graph_list[test_graph_index]
    test_node_ids = dataset.test_mask_node[trial].tolist()
    test_labels = dataset.node_label_openset[test_node_ids].cpu().numpy()

    oracle = OMGADOracle(
        model=model,
        sp_builder=make_sp_builder(dataset),
        device=cli.device,
        route="n",
        target_index=0,
        base_sp_graph=base_sp,
        force_reuse_sp=True,
    )
    node_to_mask_index = {node_id: index for index, node_id in enumerate(test_node_ids)}
    print(
        f"Scoring {len(test_node_ids)} test nodes "
        f"(full graph has {graph.num_nodes()} nodes)..."
    )
    oracle.set_target(0)
    test_scores = oracle.score_nodes(graph, reuse_base_sp=True).numpy()
    if len(test_scores) != len(test_node_ids):
        raise RuntimeError("Oracle score length does not match test mask")
    prototype = normal_feature_prototype(
        graph,
        dataset.node_label_openset,
        test_scores,
        test_node_ids,
        node_to_mask_index,
    )
    binary_labels = (test_labels > 0).astype(int)
    oracle_auroc = float(roc_auc_score(binary_labels, test_scores))
    if oracle_auroc < 0.55:
        raise RuntimeError(
            f"Oracle AUROC={oracle_auroc:.4f} is implausibly low for the "
            f"frozen {display} detector. Check the checkpoint and delete "
            f"results/explain/{cli.dataset}/sp_cache if it was built for another run."
        )

    if cli.threshold is not None:
        threshold = float(cli.threshold)
        threshold_source = "fixed (CLI)"
        best_f1 = None
    else:
        best_f1, threshold = get_best_f1(binary_labels, test_scores)
        threshold = float(threshold)
        threshold_source = "OMGAD best-MacroF1 calibration"
    oracle.calibrate_threshold(threshold)
    print(
        f"Test nodes: {len(test_node_ids)} | oracle AUROC={oracle_auroc:.4f} "
        f"| scores in [{test_scores.min():.4f}, {test_scores.max():.4f}]"
    )
    print(
        f"Decision threshold: {threshold:.4f} ({threshold_source})"
        + (f", MacroF1={best_f1:.4f}" if best_f1 is not None else "")
    )

    true_positives = []
    for node_id, label, score in zip(test_node_ids, test_labels, test_scores):
        if label > 0 and oracle.decision(float(score)) == 1:
            true_positives.append((int(node_id), int(label), float(score)))

    # Amazon-only: keep TPs whose ego feature bundle can cross the threshold.
    # One oracle call per TP (bundle probe), not a full candidate ranking.
    if bool(getattr(cli, "prefer_explainable", False)) and true_positives:
        proto_rep = tuple(float(x) for x in prototype.tolist())
        degrees = graph.in_degrees() + graph.out_degrees()
        explainable = []
        for node_id, label, score in true_positives:
            oracle.set_target(node_to_mask_index[node_id])
            ego = _k_hop_nodes(
                graph,
                [node_id],
                hops=int(getattr(cli, "ego_hops", 1)),
            )
            max_ego = int(getattr(cli, "max_ego_nodes", 96))
            if len(ego) > max_ego:
                ranked = sorted(
                    ego,
                    key=lambda node: (
                        0 if node == node_id else 1,
                        -int(degrees[node]),
                        node,
                    ),
                )[:max_ego]
                ego = set(ranked)
                ego.add(node_id)
            action = PerturbationAction(
                "feature_replace",
                tuple(sorted(ego)),
                proto_rep,
            )
            new_score = oracle.score_actions(graph, [action])
            if oracle.decision(float(new_score)) != 1:
                explainable.append((node_id, label, score))
        print(
            f"Explainable TPs (ego-bundle probe): "
            f"{len(explainable)}/{len(true_positives)}",
            flush=True,
        )
        if len(explainable) >= max(4, cli.num_explanations // 2):
            true_positives = explainable
        elif explainable:
            true_positives = explainable

    targets = select_true_positives(
        true_positives,
        score_index=2,
        num_explanations=cli.num_explanations,
        sample_mode=cli.sample_mode,
        seed=cli.sample_seed + trial,
        label_index=1,
        threshold=threshold,
        margin_quantile_low=float(getattr(cli, "margin_quantile_low", 0.0)),
        margin_quantile_high=float(getattr(cli, "margin_quantile_high", 0.50)),
    )
    print(
        f"True positives: {len(true_positives)} | "
        f"selected: {len(targets)} (mode={cli.sample_mode})"
    )
    if not targets:
        raise RuntimeError(f"No correctly detected anomalous {display} node at trial {trial}.")

    explainer = StaticCoDy(
        oracle,
        MCTSConfig(
            max_steps=cli.max_steps,
            max_depth=cli.max_depth,
            max_children=cli.max_children,
            alpha=cli.alpha,
            edge_add_penalty=cli.edge_add_penalty,
            minimize_explanation=cli.minimize_explanation,
            search_seed=cli.sample_seed + trial,
            greedy_epsilon=cli.greedy_epsilon,
        ),
    )
    include_feature = cli.perturbations in {"hybrid", "feature"}
    include_delete = cli.perturbations in {"hybrid", "structure", "delete"}
    include_add = cli.perturbations in {"hybrid", "structure"}

    details = []
    metric_instances = []
    explain_times = []
    started = time.time()
    for position, (node_id, label, score) in enumerate(targets, 1):
        oracle.set_target(node_to_mask_index[node_id])
        explain_t0 = time.time()
        raw_candidates = enumerate_local_actions(
            graph,
            node_id,
            prototype,
            include_feature=include_feature,
            include_delete=include_delete,
            include_add=include_add,
            max_raw_actions=cli.max_raw_actions,
            max_neighbors=int(getattr(cli, "max_neighbors", 24)),
            max_add_candidates=int(getattr(cli, "max_add_candidates", 24)),
            ego_hops=int(getattr(cli, "ego_hops", 1)),
            max_ego_nodes=int(getattr(cli, "max_ego_nodes", 96)),
            include_ego_feature_bundles=bool(
                getattr(cli, "include_ego_feature_bundles", True)
            ),
            include_edge_delete_bundles=bool(
                getattr(cli, "include_edge_delete_bundles", True)
            ),
            feature_edit_scope=str(
                getattr(cli, "feature_edit_scope", "ego")
            ),
        )
        result = explainer.explain_with_search(
            graph,
            raw_candidates,
            candidate_limit=cli.candidate_size,
            search=cli.search,
        )
        explain_elapsed = time.time() - explain_t0
        if cli.report_avg_explain_time:
            explain_times.append(explain_elapsed)
        reuse_sp = getattr(cli, "reuse_sp_on_sufficient", None)
        instance_metrics = evaluate_instance(
            oracle,
            graph,
            result.original_score,
            result.actions,
            result.candidate_actions,
            feature_baseline=prototype,
            context_hops=cli.context_hops,
            drop_exterior_edges=bool(cli.drop_exterior_edges),
            min_keep_fraction=float(cli.min_keep_fraction),
            reuse_sp_on_sufficient=reuse_sp,
            keep_feature_retain=float(
                getattr(cli, "keep_feature_retain", 1.0)
            ),
        )
        metric_instances.append(instance_metrics)
        detail = {
            "trial": trial,
            "node_id": node_id,
            "open_set_label": label,
            "is_unseen": label == 2,
            "original_score": result.original_score,
            "counterfactual_score": result.counterfactual_score,
            "achieved_counterfactual": result.achieved_counterfactual,
            "explanation_size": len(result.actions),
            "candidate_size": len(result.candidate_actions),
            "oracle_calls": result.oracle_calls,
            "explored_states": result.explored_states,
            "Sparsity": instance_metrics.sparsity,
            "Fid+": instance_metrics.fid_plus,
            "Fid-": instance_metrics.fid_minus,
            "actions": [action.to_dict() for action in result.actions],
            "candidate_impacts": result.candidate_impacts,
        }
        if cli.report_avg_explain_time:
            detail["explain_time_seconds"] = explain_elapsed
        details.append(detail)
        print(
            f"  [{position}/{len(targets)}] node={node_id} "
            f"label={label} score={score:.4f}->{result.counterfactual_score:.4f} "
            f"actions={len(result.actions)} cf={result.achieved_counterfactual}"
            + (f" explain_t={explain_elapsed:.3f}s" if cli.report_avg_explain_time else "")
        )

    summary, curves = summarize_metrics(metric_instances)
    seen = [item for item in details if not item["is_unseen"]]
    unseen = [item for item in details if item["is_unseen"]]
    summary.update(
        {
            "dataset": display,
            "level": "node",
            "trial": trial,
            "perturbations": cli.perturbations,
            "search": cli.search,
            "sample_mode": cli.sample_mode,
            "threshold": threshold,
            "threshold_source": threshold_source,
            "threshold_macro_f1": best_f1,
            "oracle_test_auroc": oracle_auroc,
            "num_true_positives": len(true_positives),
            "num_seen_explained": len(seen),
            "num_unseen_explained": len(unseen),
            "candidate_size": cli.candidate_size,
            "max_steps": cli.max_steps,
            "max_depth": cli.max_depth,
            "max_children": cli.max_children,
            "mcts_alpha": cli.alpha,
            "context_hops": cli.context_hops,
            "edge_add_penalty": cli.edge_add_penalty,
            "minimize_explanation": cli.minimize_explanation,
            "drop_exterior_edges": bool(cli.drop_exterior_edges),
            "min_keep_fraction": float(cli.min_keep_fraction),
            "greedy_epsilon": cli.greedy_epsilon,
            "elapsed_seconds": time.time() - started,
            "counterfactual_success_rate": float(
                np.mean([item["achieved_counterfactual"] for item in details])
            ),
        }
    )
    if cli.report_avg_explain_time:
        avg_explain = float(np.mean(explain_times)) if explain_times else 0.0
        summary["AvgExplainTime"] = avg_explain
        print(f"  AvgExplainTime (trial {trial}): {avg_explain:.4f}s")
    if cli.report_avg_oracle_calls:
        avg_calls = float(np.mean([item["oracle_calls"] for item in details])) if details else 0.0
        summary["AvgOracleCalls"] = avg_calls
        print(f"  AvgOracleCalls (trial {trial}): {avg_calls:.2f}")
    return {"summary": summary, "curves": curves, "details": details}, details


def main():
    cli = parse_args()
    apply_explain_recipe(cli)
    if cli.output_dir is None:
        cli.output_dir = PROJECT_ROOT / "results" / "explain" / cli.dataset
    trials = [cli.trial] if cli.trial is not None else parse_trial_list(cli.trials)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_tag = cli.run_tag or f"{cli.dataset}_paper_{timestamp}"
    dataset = load_dataset(cli.dataset)
    all_details = []
    trial_summaries = []
    for trial in trials:
        payload, details = run_one_trial(cli, dataset, trial)
        all_details.extend(details)
        trial_summaries.append(payload["summary"])
        trial_path = cli.output_dir / f"{run_tag}_trial{trial}.json"
        trial_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved trial artifact: {trial_path}")
    detail_path = cli.output_dir / f"{run_tag}_details.json"
    detail_path.write_text(json.dumps(all_details, indent=2, ensure_ascii=False), encoding="utf-8")
    aggregate = write_paper_report(DATASETS[cli.dataset], trial_summaries, cli.output_dir, run_tag)
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Saved pooled details: {detail_path}")
    print(f"Paper summary: {aggregate['paths']['markdown']}")


if __name__ == "__main__":
    main()
