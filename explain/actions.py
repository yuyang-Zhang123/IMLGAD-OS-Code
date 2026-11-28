from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import dgl
import torch


@dataclass(frozen=True)
class PerturbationAction:
    """One feasible edit in a static graph counterfactual."""

    kind: str
    nodes: tuple[int, ...]
    replacement: tuple[float, ...] | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{','.join(map(str, self.nodes))}"

    def to_dict(self) -> dict:
        return asdict(self)


def _edge_ids_between(graph: dgl.DGLGraph, u: int, v: int) -> list[int]:
    src, dst = graph.edges()
    mask = ((src == u) & (dst == v)) | ((src == v) & (dst == u))
    return torch.where(mask)[0].cpu().tolist()


def apply_actions(
    graph: dgl.DGLGraph,
    actions: Sequence[PerturbationAction],
) -> dgl.DGLGraph:
    """Apply edits to a clone, leaving the detector's source graph untouched."""

    edited = graph.clone().to("cpu")
    # Ensure feature edits never mutate the detector's original graph storage.
    if "feature" in edited.ndata:
        edited.ndata["feature"] = edited.ndata["feature"].clone()
    for action in actions:
        if action.kind == "feature_replace":
            if action.replacement is None:
                raise ValueError("feature_replace requires a replacement")
            replacement = torch.tensor(
                action.replacement,
                dtype=edited.ndata["feature"].dtype,
            )
            for node_id in action.nodes:
                edited.ndata["feature"][node_id] = replacement
        elif action.kind == "edge_delete":
            edge_ids = _edge_ids_between(edited, *action.nodes)
            if edge_ids:
                edited = dgl.remove_edges(edited, torch.tensor(edge_ids))
        elif action.kind == "edge_delete_bundle":
            # nodes stores flattened endpoint pairs: (u1, v1, u2, v2, ...)
            drop_ids: list[int] = []
            for index in range(0, len(action.nodes), 2):
                drop_ids.extend(
                    _edge_ids_between(
                        edited,
                        action.nodes[index],
                        action.nodes[index + 1],
                    )
                )
            if drop_ids:
                edited = dgl.remove_edges(
                    edited,
                    torch.tensor(sorted(set(drop_ids))),
                )
        elif action.kind == "edge_add":
            u, v = action.nodes
            if not _edge_ids_between(edited, u, v):
                # MUTAG graphs are represented as bidirected molecular graphs.
                edited = dgl.add_edges(
                    edited,
                    torch.tensor([u, v]),
                    torch.tensor([v, u]),
                )
        else:
            raise ValueError(f"Unknown perturbation kind: {action.kind}")
    return edited


def _balanced_truncate(
    actions: list[PerturbationAction],
    max_raw_actions: int,
) -> list[PerturbationAction]:
    if len(actions) <= max_raw_actions:
        return actions
    groups = {
        kind: [action for action in actions if action.kind == kind]
        for kind in (
            "feature_replace",
            "edge_delete",
            "edge_delete_bundle",
            "edge_add",
        )
    }
    selected: list[PerturbationAction] = []
    while len(selected) < max_raw_actions and any(groups.values()):
        for kind in groups:
            if groups[kind] and len(selected) < max_raw_actions:
                selected.append(groups[kind].pop(0))
    return selected


def build_sufficient_graph(
    graph: dgl.DGLGraph,
    explanation: Sequence[PerturbationAction],
    feature_baseline: torch.Tensor,
    context_hops: int = 1,
    drop_exterior_edges: bool = True,
    min_keep_fraction: float = 0.0,
    keep_feature_retain: float = 1.0,
) -> dgl.DGLGraph:
    """CoDy-style 'explanation events only' graph for Fid-.

    Keep original features/edges of explanation-touched nodes and their local
    context (1-hop by default). Neutralize remaining node features to the
    normal prototype and optionally drop edges outside the retained subgraph.
    Defaults match the original Weibo/MUTAG protocol; AIDS/PROTEINS can soften
    sufficiency via ``drop_exterior_edges=False`` / ``min_keep_fraction``.

    ``keep_feature_retain`` in [0, 1] blends kept-node features toward the
    normal prototype (1 = original CoDy keep; <1 stresses feature-local
    detectors like Reddit so Fid- is not vacuously 1.0).
    """

    sufficient = graph.clone().to("cpu")
    if "feature" in sufficient.ndata:
        sufficient.ndata["feature"] = sufficient.ndata["feature"].clone()

    core_nodes: set[int] = set()
    for action in explanation:
        if action.kind == "edge_delete_bundle":
            core_nodes.update(action.nodes)
        else:
            core_nodes.update(action.nodes)

    keep_nodes = set(core_nodes)
    hops = max(int(context_hops), 0)
    if hops > 0 and keep_nodes:
        frontier = set(keep_nodes)
        for _ in range(hops):
            nxt: set[int] = set()
            for node_id in frontier:
                nxt.update(sufficient.predecessors(node_id).tolist())
                nxt.update(sufficient.successors(node_id).tolist())
            nxt -= keep_nodes
            keep_nodes |= nxt
            frontier = nxt

    n_nodes = max(int(sufficient.num_nodes()), 1)
    target_keep = min(1.0, max(float(min_keep_fraction), 0.0))
    if target_keep > 0.0 and keep_nodes and (len(keep_nodes) / n_nodes) < target_keep:
        frontier = set(keep_nodes)
        # Expand until fraction is met or the connected component is exhausted.
        while frontier and (len(keep_nodes) / n_nodes) < target_keep:
            nxt = set()
            for node_id in frontier:
                nxt.update(sufficient.predecessors(node_id).tolist())
                nxt.update(sufficient.successors(node_id).tolist())
            nxt -= keep_nodes
            if not nxt:
                break
            keep_nodes |= nxt
            frontier = nxt

    features = sufficient.ndata["feature"]
    baseline = feature_baseline.to(dtype=features.dtype, device=features.device)
    retain = float(min(1.0, max(keep_feature_retain, 0.0)))
    for node_id in range(sufficient.num_nodes()):
        if node_id not in keep_nodes:
            features[node_id] = baseline
        elif retain < 1.0:
            features[node_id] = retain * features[node_id] + (1.0 - retain) * baseline

    if drop_exterior_edges:
        src, dst = sufficient.edges()
        keep_ids = [
            edge_id
            for edge_id, (u, v) in enumerate(zip(src.tolist(), dst.tolist()))
            if u in keep_nodes and v in keep_nodes
        ]
        drop_ids = sorted(set(range(sufficient.num_edges())) - set(keep_ids))
        if drop_ids:
            sufficient = dgl.remove_edges(sufficient, torch.tensor(drop_ids))

    # Re-apply explanation edge additions if any (they may not exist originally).
    for action in explanation:
        if action.kind == "edge_add":
            u, v = action.nodes
            if not _edge_ids_between(sufficient, u, v):
                sufficient = dgl.add_edges(
                    sufficient,
                    torch.tensor([u, v]),
                    torch.tensor([v, u]),
                )
    return sufficient


def enumerate_actions(
    graph: dgl.DGLGraph,
    feature_baseline: torch.Tensor,
    include_feature: bool = True,
    include_delete: bool = True,
    include_add: bool = True,
    max_raw_actions: int = 128,
    include_star_bundles: bool = False,
    max_star_bundles: int = 8,
    include_feature_stars: bool = True,
    max_feature_star_nodes: int = 0,
) -> list[PerturbationAction]:
    """Generate a bounded, type-safe candidate pool for a static graph.

    ``include_star_bundles`` is opt-in (AIDS/PROTEINS). MUTAG/Weibo keep the
    historical candidate pool by leaving it False.
    ``include_feature_stars`` gates the all-changed-nodes feature wipe; edge
    hub bundles still follow ``include_star_bundles``.
    ``max_feature_star_nodes`` > 0 keeps only the highest-degree changed
    nodes in the feature star (0 = unlimited).
    """

    graph = graph.to("cpu")
    actions: list[PerturbationAction] = []
    priority: list[PerturbationAction] = []
    src, dst = graph.edges()
    existing_pairs = {
        tuple(sorted((u, v)))
        for u, v in zip(src.tolist(), dst.tolist())
        if u != v
    }

    if include_delete:
        actions.extend(
            PerturbationAction("edge_delete", pair)
            for pair in sorted(existing_pairs)
        )
        if include_star_bundles and graph.num_nodes() > 0:
            degrees = graph.in_degrees() + graph.out_degrees()
            hubs = sorted(
                range(graph.num_nodes()),
                key=lambda node: int(degrees[node]),
                reverse=True,
            )[: max(0, int(max_star_bundles))]
            for hub in hubs:
                neighbors = sorted(
                    (
                        set(graph.predecessors(hub).tolist())
                        | set(graph.successors(hub).tolist())
                    )
                    - {hub}
                )
                if len(neighbors) < 2:
                    continue
                flat_pairs: list[int] = []
                for neighbor in neighbors:
                    u, v = sorted((hub, neighbor))
                    flat_pairs.extend((u, v))
                priority.append(
                    PerturbationAction("edge_delete_bundle", tuple(flat_pairs))
                )

    if include_feature:
        features = graph.ndata["feature"]
        baseline = feature_baseline.to(
            dtype=features.dtype,
            device=features.device,
        )
        replacement = tuple(float(value) for value in baseline.tolist())
        for node_id, feature in enumerate(features):
            if not torch.allclose(feature, baseline):
                actions.append(
                    PerturbationAction(
                        "feature_replace",
                        (node_id,),
                        replacement,
                    )
                )
        if include_star_bundles and include_feature_stars:
            changed = [
                node_id
                for node_id, feature in enumerate(features)
                if not torch.allclose(feature, baseline)
            ]
            if len(changed) > 1:
                limit = int(max_feature_star_nodes)
                if limit > 0 and len(changed) > limit:
                    degrees = graph.in_degrees() + graph.out_degrees()
                    changed = sorted(
                        changed,
                        key=lambda node: int(degrees[node]),
                        reverse=True,
                    )[:limit]
                if len(changed) > 1:
                    priority.append(
                        PerturbationAction(
                            "feature_replace",
                            tuple(sorted(changed)),
                            replacement,
                        )
                    )

    if include_add:
        degrees = graph.in_degrees() + graph.out_degrees()
        missing_pairs = [
            (u, v)
            for u in range(graph.num_nodes())
            for v in range(u + 1, graph.num_nodes())
            if (u, v) not in existing_pairs
        ]
        missing_pairs.sort(
            key=lambda pair: int(degrees[pair[0]] + degrees[pair[1]]),
            reverse=True,
        )
        actions.extend(
            PerturbationAction("edge_add", pair)
            for pair in missing_pairs
        )

    return _balanced_truncate(priority + actions, max_raw_actions)


def _k_hop_nodes(
    graph: dgl.DGLGraph,
    seed_nodes: Sequence[int],
    hops: int,
) -> set[int]:
    keep = {int(node) for node in seed_nodes}
    frontier = set(keep)
    for _ in range(max(int(hops), 0)):
        nxt: set[int] = set()
        for node_id in frontier:
            nxt.update(int(x) for x in graph.predecessors(node_id).tolist())
            nxt.update(int(x) for x in graph.successors(node_id).tolist())
        nxt -= keep
        if not nxt:
            break
        keep |= nxt
        frontier = nxt
    return keep


def enumerate_local_actions(
    graph: dgl.DGLGraph,
    target_node: int,
    feature_baseline: torch.Tensor,
    include_feature: bool = True,
    include_delete: bool = True,
    include_add: bool = True,
    max_raw_actions: int = 64,
    max_neighbors: int = 24,
    max_add_candidates: int = 24,
    ego_hops: int = 1,
    max_ego_nodes: int = 96,
    include_ego_feature_bundles: bool = True,
    include_edge_delete_bundles: bool = True,
    feature_edit_scope: str = "ego",
) -> list[PerturbationAction]:
    """Candidate edits localized around one anomalous node (Weibo-style).

    ``ego_hops`` / ``max_ego_nodes`` default to the historical 1-hop Weibo
    protocol. Amazon may request 2-hop feature ego bundles without changing
    Weibo (separate entrypoint) or other datasets' defaults.
    Reddit can disable multi-node ego feature / star-delete bundles so
    explanations are not trivial single-bundle flips.

    ``feature_edit_scope``: ``ego`` (target+neighbors, default), ``target``
    (target only), or ``neighbors`` (neighbors only — useful when the
    detector is feature-local on the target so target edits make Fid-=1).
    """

    graph = graph.to("cpu")
    actions: list[PerturbationAction] = []
    priority: list[PerturbationAction] = []
    features = graph.ndata["feature"]
    baseline = feature_baseline.to(dtype=features.dtype, device=features.device)
    replacement = tuple(float(value) for value in baseline.tolist())
    degrees = graph.in_degrees() + graph.out_degrees()

    predecessors = graph.predecessors(target_node).tolist()
    successors = graph.successors(target_node).tolist()
    neighbors = sorted((set(predecessors) | set(successors)) - {target_node})
    if len(neighbors) > max_neighbors:
        neighbors = sorted(
            neighbors,
            key=lambda node: int(degrees[node]),
            reverse=True,
        )[:max_neighbors]

    ego_nodes = [target_node] + neighbors
    feature_nodes = set(ego_nodes)
    if int(ego_hops) >= 2:
        expanded = _k_hop_nodes(graph, [target_node], hops=int(ego_hops))
        if len(expanded) > int(max_ego_nodes):
            ranked = sorted(
                expanded,
                key=lambda node: (
                    0 if node == target_node else 1,
                    -int(degrees[node]),
                    node,
                ),
            )[: int(max_ego_nodes)]
            feature_nodes = set(ranked)
            feature_nodes.add(target_node)
        else:
            feature_nodes = expanded

    if include_feature:
        # Target / neighbor atoms plus ego-bundles (needed on Weibo/Amazon-scale
        # GNNs where single-node feature edits are washed out by message passing).
        scope = str(feature_edit_scope or "ego").lower()
        edit_target = scope in {"ego", "target"}
        edit_neighbors = scope in {"ego", "neighbors"}
        if edit_target and not torch.allclose(features[target_node], baseline):
            actions.append(
                PerturbationAction(
                    "feature_replace",
                    (target_node,),
                    replacement,
                )
            )
        if edit_neighbors:
            for neighbor in neighbors:
                if not torch.allclose(features[neighbor], baseline):
                    actions.append(
                        PerturbationAction(
                            "feature_replace",
                            (neighbor,),
                            replacement,
                        )
                    )
        hop1_feature_nodes = tuple(
            node
            for node in ego_nodes
            if not torch.allclose(features[node], baseline)
            and (
                (node == target_node and edit_target)
                or (node != target_node and edit_neighbors)
            )
        )
        if include_ego_feature_bundles and len(hop1_feature_nodes) > 1:
            priority.append(
                PerturbationAction(
                    "feature_replace",
                    hop1_feature_nodes,
                    replacement,
                )
            )
        if include_ego_feature_bundles and int(ego_hops) >= 2:
            hop2_feature_nodes = tuple(
                node
                for node in sorted(feature_nodes)
                if not torch.allclose(features[node], baseline)
            )
            if len(hop2_feature_nodes) > len(hop1_feature_nodes):
                priority.insert(
                    0,
                    PerturbationAction(
                        "feature_replace",
                        hop2_feature_nodes,
                        replacement,
                    ),
                )
            # Compact high-degree subset: often flips Amazon when the full
            # ego is diluted by low-degree leaves.
            if len(hop2_feature_nodes) > 4:
                compact = tuple(
                    sorted(
                        hop2_feature_nodes,
                        key=lambda node: (
                            0 if node == target_node else 1,
                            -int(degrees[node]),
                        ),
                    )[: max(4, len(hop2_feature_nodes) // 2)]
                )
                if len(compact) > 1 and compact != hop2_feature_nodes:
                    priority.insert(
                        1,
                        PerturbationAction(
                            "feature_replace",
                            compact,
                            replacement,
                        ),
                    )

    if include_delete:
        for neighbor in neighbors:
            actions.append(
                PerturbationAction(
                    "edge_delete",
                    tuple(sorted((target_node, neighbor))),
                )
            )
        if include_edge_delete_bundles and neighbors:
            flat_pairs: list[int] = []
            for neighbor in neighbors:
                u, v = sorted((target_node, neighbor))
                flat_pairs.extend((u, v))
            priority.append(
                PerturbationAction("edge_delete_bundle", tuple(flat_pairs))
            )

    if include_add:
        neighbor_set = set(neighbors) | {target_node}
        candidates = [
            node
            for node in range(graph.num_nodes())
            if node not in neighbor_set
        ]
        candidates.sort(key=lambda node: int(degrees[node]), reverse=True)
        for node in candidates[:max_add_candidates]:
            actions.append(
                PerturbationAction(
                    "edge_add",
                    tuple(sorted((target_node, node))),
                )
            )

    # Priority bundles first so truncation cannot drop them.
    remainder = [action for action in actions if action not in priority]
    return _balanced_truncate(priority + remainder, max_raw_actions)


def actions_change_structure(actions: Sequence[PerturbationAction]) -> bool:
    return any(
        action.kind in {"edge_add", "edge_delete", "edge_delete_bundle"}
        for action in actions
    )


def touched_elements(actions: Iterable[PerturbationAction]) -> set[str]:
    """Return unique explanation elements for sparsity accounting."""

    return {action.key for action in actions}
