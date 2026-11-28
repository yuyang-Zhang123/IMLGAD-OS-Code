from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager

import dgl
import torch

from .actions import PerturbationAction, actions_change_structure, apply_actions


class OMGADOracle:
    """Read-only bridge from static perturbations to a frozen OMGAD GNN."""

    def __init__(
        self,
        model: torch.nn.Module,
        sp_builder: Callable[[dgl.DGLGraph], dgl.DGLGraph],
        device: str,
        route: str = "g",
        target_index: int = 0,
        threshold: float = 0.5,
        base_sp_graph: dgl.DGLGraph | None = None,
        force_reuse_sp: bool = False,
    ):
        self.model = model
        self.sp_builder = sp_builder
        self.device = torch.device(device)
        self.route = route
        self.target_index = target_index
        self.threshold = threshold
        self.base_sp_graph = (
            None if base_sp_graph is None else base_sp_graph.to("cpu")
        )
        # On large single graphs (Weibo), rebuilding the khop SP matrix after
        # every structural edit is prohibitively expensive. The encoder still
        # sees the edited adjacency; only subgraph-pooling weights are reused.
        self.force_reuse_sp = force_reuse_sp
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def set_target(self, target_index: int) -> None:
        self.target_index = int(target_index)

    def calibrate_threshold(self, threshold: float) -> None:
        """Set the operating threshold (e.g. OMGAD's best-MacroF1 point)."""

        self.threshold = float(threshold)

    def decision(self, score: float) -> int:
        # Match OMGAD's `get_best_f1`, which predicts 1 for probs > threshold.
        return int(score > self.threshold)

    def _resolve_sp(self, graph: dgl.DGLGraph, reuse_base_sp: bool) -> dgl.DGLGraph:
        if reuse_base_sp and self.base_sp_graph is not None:
            if self.base_sp_graph.num_nodes() == graph.num_nodes():
                return self.base_sp_graph.to(self.device)
        return self.sp_builder(graph).to(self.device)

    @contextmanager
    def _edge_mask_for_edited_graph(self, structure_changed: bool):
        """Avoid stale edge-id masks after edge add/delete on single graphs.

        Weibo uses cross-mode ne2ne, so the detector always materializes an edge
        branch. After structural edits the original edge-id test mask is no
        longer valid. For node-route explanations we only need the node branch;
        an empty edge mask keeps the edge branch well-typed without affecting
        node logits stitching that reads node states.
        """

        restored = None
        if (
            structure_changed
            and self.route == "n"
            and hasattr(self.model, "mask_dicts")
            and "e" in getattr(self.model, "mask_dicts", {})
        ):
            restored = self.model.mask_dicts["e"].get("test")
            self.model.mask_dicts["e"]["test"] = torch.zeros(
                0,
                dtype=torch.long,
            )
        try:
            yield
        finally:
            if restored is not None:
                self.model.mask_dicts["e"]["test"] = restored

    def score_graph(
        self,
        graph: dgl.DGLGraph,
        reuse_base_sp: bool = False,
        structure_changed: bool = False,
    ) -> float:
        scores = self.score_nodes(
            graph,
            reuse_base_sp=reuse_base_sp,
            structure_changed=structure_changed,
        )
        return float(scores[self.target_index])

    def score_nodes(
        self,
        graph: dgl.DGLGraph,
        reuse_base_sp: bool = False,
        structure_changed: bool = False,
    ) -> torch.Tensor:
        cpu_graph = graph.to("cpu")
        sp_graph = self._resolve_sp(cpu_graph, reuse_base_sp=reuse_base_sp)
        device_graph = cpu_graph.to(self.device)
        with self._edge_mask_for_edited_graph(structure_changed):
            with torch.inference_mode():
                logits = self.model(
                    device_graph,
                    device_graph.ndata["feature"],
                    sp_graph,
                    scen="test",
                )[self.route]
                scores = torch.softmax(logits, dim=1)[:, 1]
        return scores.detach().cpu()

    def score_actions(
        self,
        graph: dgl.DGLGraph,
        actions: Sequence[PerturbationAction],
    ) -> float:
        edited = apply_actions(graph, actions)
        structure_changed = actions_change_structure(actions)
        reuse = self.force_reuse_sp or not structure_changed
        return self.score_graph(
            edited,
            reuse_base_sp=reuse,
            structure_changed=structure_changed,
        )
