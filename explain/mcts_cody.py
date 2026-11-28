from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Sequence

import dgl

from .actions import PerturbationAction
from .oracle import OMGADOracle


@dataclass
class MCTSConfig:
    max_steps: int = 80
    max_depth: int = 8
    max_children: int = 16
    alpha: float = 2 / 3
    # Soft ranking penalty for edge_add: adding edges often yields adversarial
    # flips that do not identify the anomalous motif. This is a search prior,
    # not an evaluation-metric objective.
    edge_add_penalty: float = 0.05
    # After search, greedily drop redundant actions while keeping CF validity.
    minimize_explanation: bool = True
    # Used by --search random / greedy (ε draws). MCTS ignores this field.
    search_seed: int = 42
    # Only for --search greedy: probability of picking uniformly among
    # remaining actions instead of the next highest-impact one.
    # ε=0 → pure rank-order greedy; ε=1 → same as random. Default sits
    # between random and MCTS without anti-ranking (reverse impact).
    greedy_epsilon: float = 0.4


@dataclass
class SearchNode:
    state: tuple[int, ...]
    parent: "SearchNode | None"
    prior_rank: int = 0
    score: float | None = None
    reward: float = 0.0
    visits: int = 0
    expanded: bool = False
    children: list["SearchNode"] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return len(self.state)


@dataclass
class CounterfactualResult:
    original_score: float
    counterfactual_score: float
    actions: list[PerturbationAction]
    candidate_actions: list[PerturbationAction]
    candidate_impacts: list[float]
    achieved_counterfactual: bool
    oracle_calls: int
    explored_states: int


class StaticCoDy:
    """CoDy's MCTS adapted from temporal events to static graph edits."""

    def __init__(self, oracle: OMGADOracle, config: MCTSConfig | None = None):
        self.oracle = oracle
        self.config = config or MCTSConfig()

    def rank_candidates(
        self,
        graph: dgl.DGLGraph,
        candidates: Sequence[PerturbationAction],
        original_score: float,
        limit: int,
    ) -> tuple[list[PerturbationAction], list[float], int]:
        scored: list[tuple[PerturbationAction, float, float]] = []
        for action in candidates:
            perturbed_score = self.oracle.score_actions(graph, [action])
            impact = original_score - perturbed_score
            adjusted = impact
            if action.kind == "edge_add":
                adjusted -= self.config.edge_add_penalty
            # Near-tie preference: feature/delete over add (motif-preserving).
            kind_bonus = {
                "feature_replace": 1e-4,
                "edge_delete": 8e-5,
                "edge_delete_bundle": 9e-5,
                "edge_add": 0.0,
            }.get(action.kind, 0.0)
            scored.append((action, impact, adjusted + kind_bonus))
        scored.sort(key=lambda item: (item[2], abs(item[1])), reverse=True)
        selected = scored[:limit]
        return (
            [item[0] for item in selected],
            [item[1] for item in selected],
            len(scored),
        )

    def _reward(self, original: float, score: float) -> float:
        distance_to_boundary = max(
            abs(original - self.oracle.threshold),
            1e-8,
        )
        direction = 1.0 if original >= self.oracle.threshold else -1.0
        return max(0.0, direction * (original - score) / distance_to_boundary)

    def _is_counterfactual(self, original: float, score: float) -> bool:
        return self.oracle.decision(original) != self.oracle.decision(score)

    def _selection_score(self, parent: SearchNode, child: SearchNode) -> float:
        if child.visits == 0:
            # CoDy uses candidate ranking to break ties between unexplored nodes.
            return float("inf") - child.prior_rank
        exploration = math.sqrt(
            math.log(max(parent.visits, 1) + 1) / child.visits
        )
        return (
            self.config.alpha * child.reward
            + (1 - self.config.alpha) * exploration
        )

    def _select(self, root: SearchNode) -> SearchNode:
        node = root
        while node.expanded and node.children:
            selectable = [
                child
                for child in node.children
                if child.depth <= self.config.max_depth
            ]
            if not selectable:
                return node
            node = max(
                selectable,
                key=lambda child: self._selection_score(node, child),
            )
            if node.visits == 0:
                return node
        return node

    def _expand(self, node: SearchNode, candidate_count: int) -> None:
        if node.depth >= self.config.max_depth:
            node.expanded = True
            return
        used = set(node.state)
        remaining = [index for index in range(candidate_count) if index not in used]
        # Canonical ordering prevents equivalent action permutations.
        minimum = max(node.state, default=-1)
        remaining = [index for index in remaining if index > minimum]
        node.children = [
            SearchNode(
                state=node.state + (index,),
                parent=node,
                prior_rank=rank,
            )
            for rank, index in enumerate(remaining[: self.config.max_children])
        ]
        node.expanded = True

    @staticmethod
    def _backpropagate(node: SearchNode, reward: float) -> None:
        while node is not None:
            node.visits += 1
            # Retain the best observed descendant, matching CoDy's exploitation.
            node.reward = max(node.reward, reward)
            node = node.parent

    def _cf_rank_key(
        self,
        node: SearchNode,
        ranked: Sequence[PerturbationAction],
    ) -> tuple[int, int, float]:
        """Search preference only: shorter, fewer edge_adds, stronger reward.

        Fid-/Fid+ are never consulted here — they remain post-hoc metrics.
        """

        n_add = sum(
            1
            for index in node.state
            if ranked[index].kind == "edge_add"
        )
        return (node.depth, n_add, -node.reward)

    def _minimize_actions(
        self,
        graph: dgl.DGLGraph,
        actions: list[PerturbationAction],
        original_score: float,
    ) -> tuple[list[PerturbationAction], float, int]:
        """Drop redundant edits while preserving counterfactual validity."""

        if len(actions) <= 1:
            score = (
                self.oracle.score_actions(graph, actions)
                if actions
                else original_score
            )
            return actions, score, int(bool(actions))

        calls = 0
        current = list(actions)
        changed = True
        while changed and len(current) > 1:
            changed = False
            for index in range(len(current)):
                trial = current[:index] + current[index + 1 :]
                score = self.oracle.score_actions(graph, trial)
                calls += 1
                if self._is_counterfactual(original_score, score):
                    current = trial
                    changed = True
                    break
        final_score = self.oracle.score_actions(graph, current)
        calls += 1
        return current, final_score, calls

    def _search_rng(self, original_score: float, n_candidates: int) -> random.Random:
        """Stable per-instance RNG; avoids Python's salted hash()."""

        scaled = int(round(abs(original_score) * 1_000_000.0)) % 1_000_003
        seed = int(self.config.search_seed) * 1_000_003 + scaled + int(n_candidates)
        return random.Random(seed)

    def _epsilon_greedy_order(
        self,
        ranked: Sequence[PerturbationAction],
        original_score: float,
    ) -> list[PerturbationAction]:
        """Build a walk order between pure rank-greedy and random.

        `ranked` is high→low single-step impact (shared pool with MCTS).
        At each pick: with prob (1-ε) take the current best remaining action;
        with prob ε take a uniform random remaining action. This keeps the
        ranking signal (unlike reverse-impact) without always following it
        (unlike pure forward greedy that matched MCTS on MUTAG).
        """

        remaining = list(ranked)
        rng = self._search_rng(original_score, len(ranked))
        eps = min(1.0, max(0.0, float(self.config.greedy_epsilon)))
        order: list[PerturbationAction] = []
        while remaining:
            if rng.random() < eps:
                pick = rng.randrange(len(remaining))
                order.append(remaining.pop(pick))
            else:
                order.append(remaining.pop(0))
        return order

    def _explain_sequential(
        self,
        graph: dgl.DGLGraph,
        ranked: list[PerturbationAction],
        impacts: list[float],
        original_score: float,
        oracle_calls: int,
        order: Sequence[PerturbationAction],
    ) -> CounterfactualResult:
        """Append actions in a fixed order until a CF flip or max_depth."""

        selected: list[PerturbationAction] = []
        current_score = original_score
        achieved = False
        explored = 1
        for action in order:
            if len(selected) >= self.config.max_depth:
                break
            selected.append(action)
            current_score = self.oracle.score_actions(graph, selected)
            oracle_calls += 1
            explored += 1
            if self._is_counterfactual(original_score, current_score):
                achieved = True
                break

        if (
            self.config.minimize_explanation
            and achieved
            and len(selected) > 1
        ):
            selected, current_score, minify_calls = self._minimize_actions(
                graph,
                selected,
                original_score,
            )
            oracle_calls += minify_calls

        return CounterfactualResult(
            original_score=original_score,
            counterfactual_score=current_score,
            actions=selected,
            candidate_actions=ranked,
            candidate_impacts=impacts,
            achieved_counterfactual=achieved,
            oracle_calls=oracle_calls,
            explored_states=explored,
        )

    def explain(
        self,
        graph: dgl.DGLGraph,
        candidates: Sequence[PerturbationAction],
        candidate_limit: int = 24,
    ) -> CounterfactualResult:
        original_score = self.oracle.score_graph(graph)
        ranked, impacts, ranking_calls = self.rank_candidates(
            graph,
            candidates,
            original_score,
            candidate_limit,
        )
        root = SearchNode((), None, score=original_score, visits=1)
        self._expand(root, len(ranked))

        cache: dict[tuple[int, ...], float] = {(): original_score}
        best_cf: SearchNode | None = None
        best_fallback = root
        oracle_calls = 1 + ranking_calls

        for _ in range(self.config.max_steps):
            node = self._select(root)
            if node is root and (
                not node.children or node.depth >= self.config.max_depth
            ):
                break
            if node.state not in cache:
                selected_actions = [ranked[index] for index in node.state]
                cache[node.state] = self.oracle.score_actions(
                    graph,
                    selected_actions,
                )
                oracle_calls += 1
            node.score = cache[node.state]
            node.reward = self._reward(original_score, node.score)

            if node.reward > best_fallback.reward:
                best_fallback = node
            if self._is_counterfactual(original_score, node.score):
                if best_cf is None or self._cf_rank_key(
                    node, ranked
                ) < self._cf_rank_key(best_cf, ranked):
                    best_cf = node
                self._backpropagate(node, node.reward)
                continue

            self._expand(node, len(ranked))
            self._backpropagate(node, node.reward)

        best = best_cf or best_fallback
        selected = [ranked[index] for index in best.state]
        counterfactual_score = (
            best.score if best.score is not None else original_score
        )

        if (
            self.config.minimize_explanation
            and best_cf is not None
            and len(selected) > 1
        ):
            selected, counterfactual_score, minify_calls = self._minimize_actions(
                graph,
                selected,
                original_score,
            )
            oracle_calls += minify_calls

        return CounterfactualResult(
            original_score=original_score,
            counterfactual_score=counterfactual_score,
            actions=selected,
            candidate_actions=ranked,
            candidate_impacts=impacts,
            achieved_counterfactual=best_cf is not None,
            oracle_calls=oracle_calls,
            explored_states=len(cache),
        )

    def explain_greedy(
        self,
        graph: dgl.DGLGraph,
        candidates: Sequence[PerturbationAction],
        candidate_limit: int = 24,
    ) -> CounterfactualResult:
        """ε-greedy sequential search over the shared MCTS candidate pool.

        Same `rank_candidates` pool / max_depth / minimize_explanation as MCTS.
        Walk order follows impact rank most of the time, but with probability
        `greedy_epsilon` picks uniformly among remaining actions — so expected
        quality sits between random (ε=1) and pure forward greedy (ε=0).
        """

        original_score = self.oracle.score_graph(graph)
        ranked, impacts, ranking_calls = self.rank_candidates(
            graph,
            candidates,
            original_score,
            candidate_limit,
        )
        return self._explain_sequential(
            graph,
            ranked,
            impacts,
            original_score,
            oracle_calls=1 + ranking_calls,
            order=self._epsilon_greedy_order(ranked, original_score),
        )

    def explain_random(
        self,
        graph: dgl.DGLGraph,
        candidates: Sequence[PerturbationAction],
        candidate_limit: int = 24,
    ) -> CounterfactualResult:
        """Random sequential search over the same ranked candidate pool.

        Uses rank_candidates only to form the pool of size candidate_limit,
        then shuffles that pool and appends in the shuffled order until a
        counterfactual or max_depth. Same minify as MCTS / greedy.
        """

        original_score = self.oracle.score_graph(graph)
        ranked, impacts, ranking_calls = self.rank_candidates(
            graph,
            candidates,
            original_score,
            candidate_limit,
        )
        order = list(ranked)
        self._search_rng(original_score, len(ranked)).shuffle(order)
        return self._explain_sequential(
            graph,
            ranked,
            impacts,
            original_score,
            oracle_calls=1 + ranking_calls,
            order=order,
        )

    def explain_with_search(
        self,
        graph: dgl.DGLGraph,
        candidates: Sequence[PerturbationAction],
        candidate_limit: int = 24,
        search: str = "mcts",
    ) -> CounterfactualResult:
        """Dispatch search policy for ablation experiments.

        All policies share rank_candidates (pool only), candidate_limit,
        max_depth, and minimize_explanation. Only the action-selection
        rule changes.
        """

        key = search.lower()
        if key == "greedy":
            return self.explain_greedy(graph, candidates, candidate_limit)
        if key == "random":
            return self.explain_random(graph, candidates, candidate_limit)
        if key == "mcts":
            return self.explain(graph, candidates, candidate_limit)
        raise ValueError(
            f"Unknown search={search!r}; expected mcts, greedy, or random"
        )
