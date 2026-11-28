from __future__ import annotations

import argparse
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from e2e_models import UnifyMLPDetector, get_best_f1  # noqa: E402
from pretrain_models import GraphMAE  # noqa: E402
from utils import Dataset, set_seed  # noqa: E402

from explain.actions import enumerate_local_actions  # noqa: E402
from explain.mcts_cody import MCTSConfig, StaticCoDy  # noqa: E402
from explain.metrics import evaluate_instance, summarize_metrics  # noqa: E402
from explain.oracle import OMGADOracle  # noqa: E402
from explain.reporting import (  # noqa: E402
    parse_trial_list,
    select_true_positives,
    write_paper_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper-ready static CoDy node explanations for OMGAD on Weibo.",
    )
    parser.add_argument(
        "--trials",
        default="all",
        help="Comma-separated trial ids or 'all' (default: all 0-4).",
    )
    parser.add_argument("--trial", type=int, default=None)
    parser.add_argument(
        "--num-explanations",
        type=int,
        default=40,
        help="True positives sampled per trial (paper default: 40).",
    )
    parser.add_argument(
        "--sample-mode",
        choices=("all", "top", "random", "stratified", "margin_stratified"),
        default="margin_stratified",
        help="Target sampling among true positives.",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--candidate-size", type=int, default=16)
    parser.add_argument("--max-raw-actions", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--max-children", type=int, default=12)
    parser.add_argument("--alpha", type=float, default=0.55)
    parser.add_argument(
        "--edge-add-penalty",
        type=float,
        default=0.05,
        help="Soft ranking penalty for edge_add (search prior, not a metric objective).",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--perturbations",
        choices=("hybrid", "feature", "structure", "delete"),
        default="hybrid",
        help="hybrid=feature+structure; structure=delete+add; "
             "feature=feature only; delete=edge delete only (no add).",
    )
    parser.add_argument(
        "--search",
        choices=("mcts", "greedy", "random"),
        default="mcts",
        help="Counterfactual search: mcts=CoDy; greedy=ε-greedy over the "
             "ranked pool; random=shuffled sequential.",
    )
    parser.add_argument(
        "--greedy-epsilon",
        type=float,
        default=0.65,
        help="Only for --search greedy: P(uniform among remaining) vs "
             "following impact rank (Weibo default 0.65; MUTAG uses 0.4). "
             "Ignored by mcts/random.",
    )
    parser.add_argument(
        "--minimize-explanation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Greedily drop redundant actions after search (default: on).",
    )
    parser.add_argument(
        "--context-hops",
        type=int,
        default=1,
        help="Neighborhood hops retained for Fid- sufficient graphs.",
    )
    parser.add_argument(
        "--e2e-prefix",
        default=None,
        help="Override e2e checkpoint prefix under pretrained_models/ "
             "(file = {prefix}_trial{t}.pt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "explain" / "weibo",
    )
    parser.add_argument("--run-tag", default=None)
    parser.add_argument(
        "--report-avg-explain-time",
        action="store_true",
        help="Include AvgExplainTime (seconds / instance) in paper CSV. "
             "Detector AvgTrainTime belongs to src/main.py --report-avg-train-time.",
    )
    parser.add_argument(
        "--report-avg-oracle-calls",
        action="store_true",
        help="Include AvgOracleCalls (mean detector forward calls per explained "
             "instance) in paper CSV.",
    )
    return parser.parse_args()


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
        lr_ft=0.003,
        l2=1e-4,
        decay_step=100,
        decay_rate=1.0,
        epoch_ft=300,
        patience=50,
    )


def _finalize_sp(sp_graph):
    if "pw" in sp_graph.edata:
        sp_graph.edata["pw"] = torch.nan_to_num(sp_graph.edata["pw"])
    return sp_graph


def attach_cached_sp_matrices(dataset: Dataset) -> None:
    """Build open-set SP matrices in-process.

    DGL ``save_graphs``/``load_graphs`` round-trips of Weibo SP matrices were
    observed to corrupt oracle AUROC after reload, so we rebuild once per
    process and keep the matrices in memory for all trials.
    """

    cache_dir = PROJECT_ROOT / "results" / "explain" / "weibo" / "sp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    test_indices = dataset.graph_test_masks[:, 0].nonzero().reshape(-1)
    test_full = dataset.graph_list[int(test_indices[0])]
    train_sub = dataset.graph_list_pretrain[0]

    print("Building train-subgraph SP matrix (in-process)...")
    sp_train = _finalize_sp(
        dataset._create_sp_matrix_for_graph(train_sub, khop=1)
    )
    print("Building test SP matrix (in-process)...")
    sp_test = _finalize_sp(
        dataset._create_sp_matrix_for_graph(test_full, khop=1)
    )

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


def load_dataset(device: str) -> Dataset:
    set_seed(3407)
    torch.use_deterministic_algorithms(False)
    prefix = str(PROJECT_ROOT / "datasets" / "edge_labels") + os.sep
    dataset = Dataset(
        "weibo-els",
        prefix=prefix,
        sp_type="star+norm",
        labels_have="ne",
        open_set=True,
    )
    dataset.prepare_dataset(total_trials=5)
    attach_cached_sp_matrices(dataset)
    return dataset


def resolve_e2e_checkpoint(
    trial: int,
    e2e_prefix: str | None = None,
) -> tuple[Path, str]:
    """Resolve e2e checkpoint path and the prefix used for sidecars.

    Weibo explainability defaults to the untagged checkpoint
    ``..._openset_improved_nsr1.0_300``. Detection training may still write
    the tagged name (``..._nsr1.0_a0.8_bs512_auto_300``); that file is not
    used here unless explicitly requested via ``--e2e-prefix``.
    """

    default_prefix = (
        "e2e_graphmae-gcn-gcn_weibo-els_"
        "openset_improved_nsr1.0_300"
    )
    prefix = e2e_prefix or default_prefix
    e2e_path = PROJECT_ROOT / "pretrained_models" / f"{prefix}_trial{trial}.pt"
    if not e2e_path.exists():
        raise FileNotFoundError(
            f"Missing e2e checkpoint: {e2e_path}\n"
            f"Expected Weibo explain weights named "
            f"{default_prefix}_trial{{t}}.pt under pretrained_models/. "
            f"Detection may write ..._a0.8_bs512_auto_300 files; those are "
            f"not used by explainability unless you pass --e2e-prefix."
        )
    return e2e_path, prefix


def load_model_for_trial(
    dataset: Dataset,
    trial: int,
    device: str,
    e2e_prefix: str | None = None,
):
    set_seed(3407 + trial * 10)
    args = detector_args(device)
    pretrain = GraphMAE(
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
    ).to(device)
    pretrain_path = (
        PROJECT_ROOT
        / "pretrained_models"
        / "graphmae-gcn-gcn_weibo-els_openset_improved_150.pt"
    )
    pretrain.load_state_dict(torch.load(pretrain_path, map_location=device))
    train_loader, val_loader, test_loader = (
        dataset.get_graph_and_sp_dataloaders(1, trial_id=trial)
    )
    detector = UnifyMLPDetector(
        pretrain,
        dataset,
        (train_loader, val_loader, test_loader),
        cross_mode="ne2ne",
        args=args,
    )
    e2e_path, _resolved_prefix = resolve_e2e_checkpoint(trial, e2e_prefix)
    detector.model.load_state_dict(torch.load(e2e_path, map_location=device))
    detector.model.eval()
    return detector.model


def normal_feature_prototype(
    graph,
    labels: torch.Tensor,
    scores: np.ndarray | None = None,
    test_node_ids: list[int] | None = None,
    node_to_mask_index: dict[int, int] | None = None,
) -> torch.Tensor:
    """Mean feature of normal nodes; prefer confidently normal nodes when available."""

    features = graph.ndata["feature"].float()
    if (
        scores is not None
        and test_node_ids is not None
        and node_to_mask_index is not None
    ):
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
            selected = features[ranked[:keep]]
            return selected.mean(dim=0)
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


def run_one_trial(cli: argparse.Namespace, dataset: Dataset, trial: int) -> tuple[dict, list]:
    print("\n" + "=" * 72)
    print(f"Weibo explanation trial {trial}")
    print("=" * 72)
    model = load_model_for_trial(
        dataset, trial, cli.device, cli.e2e_prefix
    )

    test_indices = (
        dataset.graph_test_masks[:, trial].nonzero().reshape(-1).tolist()
    )
    if not test_indices:
        raise RuntimeError(f"No Weibo test graph for trial {trial}")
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
    node_to_mask_index = {
        node_id: index for index, node_id in enumerate(test_node_ids)
    }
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
        scores=test_scores,
        test_node_ids=test_node_ids,
        node_to_mask_index=node_to_mask_index,
    )
    binary_labels = (test_labels > 0).astype(int)
    oracle_auroc = float(roc_auc_score(binary_labels, test_scores))
    if oracle_auroc < 0.55:
        raise RuntimeError(
            f"Oracle AUROC={oracle_auroc:.4f} is implausibly low for the "
            "frozen Weibo detector; refuse to continue with a bad SP/mask "
            "configuration. Delete results/explain/weibo/sp_cache and retry."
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
    targets = select_true_positives(
        true_positives,
        score_index=2,
        num_explanations=cli.num_explanations,
        sample_mode=cli.sample_mode,
        seed=cli.sample_seed + trial,
        label_index=1,
        threshold=threshold,
        margin_quantile_low=0.0,
        margin_quantile_high=0.50,
    )
    print(
        f"True positives: {len(true_positives)} | "
        f"selected: {len(targets)} (mode={cli.sample_mode})"
    )
    if not targets:
        raise RuntimeError(
            f"No correctly detected anomalous Weibo node at trial {trial}.",
        )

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
    explain_times: list[float] = []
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
        instance_metrics = evaluate_instance(
            oracle,
            graph,
            result.original_score,
            result.actions,
            result.candidate_actions,
            feature_baseline=prototype,
            context_hops=cli.context_hops,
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
            + (
                f" explain_t={explain_elapsed:.3f}s"
                if cli.report_avg_explain_time
                else ""
            )
        )

    summary, curves = summarize_metrics(metric_instances)
    seen = [d for d in details if not d["is_unseen"]]
    unseen = [d for d in details if d["is_unseen"]]
    summary.update(
        {
            "dataset": "Weibo",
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
        avg_calls = float(
            np.mean([item["oracle_calls"] for item in details])
        ) if details else 0.0
        summary["AvgOracleCalls"] = avg_calls
        print(f"  AvgOracleCalls (trial {trial}): {avg_calls:.2f}")
    return {"summary": summary, "curves": curves, "details": details}, details


def main() -> None:
    cli = parse_args()
    trials = [cli.trial] if cli.trial is not None else parse_trial_list(cli.trials)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_tag = cli.run_tag or f"weibo_paper_{timestamp}"

    dataset = load_dataset(cli.device)
    all_details = []
    trial_summaries = []
    for trial in trials:
        payload, details = run_one_trial(cli, dataset, trial)
        all_details.extend(details)
        trial_summaries.append(payload["summary"])
        trial_path = cli.output_dir / f"{run_tag}_trial{trial}.json"
        trial_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Saved trial artifact: {trial_path}")

    detail_path = cli.output_dir / f"{run_tag}_details.json"
    detail_path.write_text(
        json.dumps(all_details, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    aggregate = write_paper_report(
        "Weibo",
        trial_summaries,
        cli.output_dir,
        run_tag,
    )
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Saved pooled details: {detail_path}")
    print(f"Paper summary: {aggregate['paths']['markdown']}")


if __name__ == "__main__":
    main()
