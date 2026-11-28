from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import dgl
import numpy as np
import torch

from .actions import PerturbationAction, build_sufficient_graph
from .oracle import OMGADOracle


@dataclass
class InstanceMetrics:
    sparsity: float
    fid_plus: float
    fid_minus: float
    path_sparsity: list[float]
    path_fid_plus: list[float]
    path_fid_minus: list[float]


def evaluate_instance(
    oracle: OMGADOracle,
    graph: dgl.DGLGraph,
    original_score: float,
    explanation: Sequence[PerturbationAction],
    candidate_actions: Sequence[PerturbationAction],
    feature_baseline: torch.Tensor | None = None,
    context_hops: int = 1,
    drop_exterior_edges: bool = True,
    min_keep_fraction: float = 0.0,
    reuse_sp_on_sufficient: bool | None = None,
    keep_feature_retain: float = 1.0,
) -> InstanceMetrics:
    """Evaluate CoDy metrics on all prefixes of one explanation.

    Fid+: apply the explanation edits; prediction should flip (necessity /
    counterfactual validity).

    Fid-: CoDy-aligned "keep explanation only" graph — retain explanation
    nodes plus a small local context, neutralize other features and optionally
    drop exterior edges; prediction should stay the original decision
    (sufficiency). Extra kwargs default to the Weibo/MUTAG protocol.

    ``reuse_sp_on_sufficient``: when None, follows ``oracle.force_reuse_sp``
    (Weibo/Tolokers/Questions default). Reddit/Amazon can set False so Fid-
    rebuilds SP on the sufficient subgraph instead of leaking the full-graph
    pooling weights after exterior edges are dropped.
    """

    if feature_baseline is None:
        raise ValueError("feature_baseline is required for Fid- evaluation")

    original_decision = oracle.decision(original_score)
    candidate_count = len(candidate_actions)
    path_sparsity = [0.0]
    path_fid_plus = [0.0]
    path_fid_minus = [0.0]
    if reuse_sp_on_sufficient is None:
        reuse_sufficient_sp = bool(oracle.force_reuse_sp)
    else:
        reuse_sufficient_sp = bool(reuse_sp_on_sufficient)

    for size in range(1, len(explanation) + 1):
        prefix = explanation[:size]
        perturbed_score = oracle.score_actions(graph, prefix)
        sufficient = build_sufficient_graph(
            graph,
            prefix,
            feature_baseline,
            context_hops=context_hops,
            drop_exterior_edges=drop_exterior_edges,
            min_keep_fraction=min_keep_fraction,
            keep_feature_retain=keep_feature_retain,
        )
        # Structure changed relative to the original graph when edges are dropped
        # or explanation adds edges; feature-only soft mode still rebuilds SP.
        sufficient_score = oracle.score_graph(
            sufficient,
            reuse_base_sp=reuse_sufficient_sp,
            structure_changed=True,
        )
        path_sparsity.append(size / max(candidate_count, 1))
        path_fid_plus.append(
            float(oracle.decision(perturbed_score) != original_decision)
        )
        path_fid_minus.append(
            float(oracle.decision(sufficient_score) == original_decision)
        )

    return InstanceMetrics(
        sparsity=path_sparsity[-1],
        fid_plus=path_fid_plus[-1],
        fid_minus=path_fid_minus[-1],
        path_sparsity=path_sparsity,
        path_fid_plus=path_fid_plus,
        path_fid_minus=path_fid_minus,
    )


def _fidelity_curve(
    instances: Sequence[InstanceMetrics],
    attribute: str,
    thresholds: np.ndarray,
) -> np.ndarray:
    values = []
    for threshold in thresholds:
        per_instance = []
        for instance in instances:
            sparsities = np.asarray(instance.path_sparsity)
            fidelities = np.asarray(getattr(instance, attribute))
            valid = fidelities[sparsities <= threshold]
            per_instance.append(float(valid.max()) if len(valid) else 0.0)
        values.append(float(np.mean(per_instance)) if per_instance else 0.0)
    return np.asarray(values)


def summarize_metrics(
    instances: Sequence[InstanceMetrics],
    threshold_step: float = 0.05,
) -> tuple[dict, dict]:
    """Aggregate Fid+/Fid-/AUFSC+/AUFSC-/Sparsity/char as in CoDy."""

    if not instances:
        raise ValueError("At least one explanation is required")
    thresholds = np.arange(0.0, 1.0 + threshold_step / 2, threshold_step)
    fid_plus_curve = _fidelity_curve(
        instances,
        "path_fid_plus",
        thresholds,
    )
    fid_minus_curve = _fidelity_curve(
        instances,
        "path_fid_minus",
        thresholds,
    )
    fid_plus = float(np.mean([item.fid_plus for item in instances]))
    fid_minus = float(np.mean([item.fid_minus for item in instances]))
    denominator = fid_plus + fid_minus
    char = 0.0 if denominator == 0 else 2 * fid_plus * fid_minus / denominator

    integrate = getattr(np, "trapezoid", None) or np.trapz
    summary = {
        "Fid+": fid_plus,
        "Fid-": fid_minus,
        "AUFSC+": float(integrate(fid_plus_curve, thresholds)),
        "AUFSC-": float(integrate(fid_minus_curve, thresholds)),
        "Sparsity": float(np.mean([item.sparsity for item in instances])),
        "char": char,
        "num_explanations": len(instances),
    }
    curves = {
        "sparsity_thresholds": thresholds.tolist(),
        "fid_plus_curve": fid_plus_curve.tolist(),
        "fid_minus_curve": fid_minus_curve.tolist(),
    }
    return summary, curves
