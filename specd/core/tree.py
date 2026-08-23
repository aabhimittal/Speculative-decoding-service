"""Tree speculation: verify many candidate continuations in one target pass.

Chain speculation (`spec_decode.py`) proposes a single γ-token line; one bad
token throws away the whole tail. A *token tree* proposes several candidates
per position, so the target can accept a path through the tree even when the
draft's single best guess was wrong. Expected accepted length rises with
branching at the cost of more draft forwards and more verified positions —
which is exactly the trade the scheduler is here to learn.

The verification rule is multi-candidate speculative sampling (SpecInfer,
Miao et al. 2023): candidates x_1..x_k drawn iid from the draft's q are tested
in order against a *residual* target distribution that has q subtracted out
after each rejection. Accepting the first x_j that passes, and otherwise
sampling from the final residual, leaves the committed-token distribution
exactly equal to the target's — same guarantee as the chain case, verified
empirically in `tests/test_tree.py`.

Shape of a tree is a `widths` tuple: `(4, 2, 2)` means 4 candidates at depth 1,
each expanded with 2 children, each of those with 2 — 4 + 8 + 16 = 28 nodes,
verified against 29 target positions: one per node, plus the root context.
Every node needs a distribution, not just internal ones — a leaf's is what the
bonus token is drawn from when the whole path is accepted, exactly like the
γ+1'th position of a chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from specd.core.spec_decode import sample

ROOT = -1


@dataclass
class TreeNode:
    token: int
    parent: int          # index into Tree.nodes, or ROOT
    depth: int           # 1-based; depth-1 nodes hang off the prompt context
    q: np.ndarray        # draft distribution this token was sampled from
    children: list[int] = field(default_factory=list)


@dataclass
class SpecTree:
    """A speculative token tree rooted at the sequence's current context."""

    nodes: list[TreeNode] = field(default_factory=list)
    roots: list[int] = field(default_factory=list)

    def add(self, token: int, parent: int, q: np.ndarray) -> int:
        depth = 1 if parent == ROOT else self.nodes[parent].depth + 1
        self.nodes.append(TreeNode(token=token, parent=parent, depth=depth, q=q))
        idx = len(self.nodes) - 1
        if parent == ROOT:
            self.roots.append(idx)
        else:
            self.nodes[parent].children.append(idx)
        return idx

    def children_of(self, node: int) -> list[int]:
        return self.roots if node == ROOT else self.nodes[node].children

    def path_to(self, node: int) -> list[int]:
        """Token ids from the first depth-1 node down to and including `node`."""
        out: list[int] = []
        while node != ROOT:
            out.append(self.nodes[node].token)
            node = self.nodes[node].parent
        out.reverse()
        return out

    @property
    def size(self) -> int:
        return len(self.nodes)

    def internal_nodes(self) -> list[int]:
        """Nodes whose children must be verified (i.e. that need a target dist)."""
        return [i for i, n in enumerate(self.nodes) if n.children]

    def flatten(self) -> tuple[list[int], list[int]]:
        """Depth-first token order plus each token's parent index.

        This is what a fused tree-attention kernel consumes: one flat token
        run per sequence and a parent vector from which the causal mask
        (a node attends only to its ancestors) is built. Backends without
        such a kernel fall back to per-path evaluation.
        """
        order: list[int] = []

        def walk(node: int) -> None:
            for c in self.children_of(node):
                order.append(c)
                walk(c)

        walk(ROOT)
        return [self.nodes[i].token for i in order], [self.nodes[i].parent for i in order]


@dataclass(frozen=True)
class MultiResult:
    accepted_index: int | None   # index into the candidate list, or None
    extra_token: int | None      # resampled token when nothing was accepted


def verify_multi(
    tokens: list[int],
    q_dists: list[np.ndarray],
    p: np.ndarray,
    rng: np.random.Generator,
) -> MultiResult:
    """Multi-candidate speculative sampling against one target distribution.

    Tests candidates in order; on each rejection the candidate's proposal mass
    is subtracted from the running target residual, so a token already ruled
    out cannot be proposed again by the fallback draw. Distribution-preserving
    for any q, including a draft that is pure noise.
    """
    residual = p.astype(float).copy()
    for i, (x, q) in enumerate(zip(tokens, q_dists)):
        q_x = float(q[x])
        if q_x > 0.0 and rng.random() < min(1.0, float(residual[x]) / q_x):
            return MultiResult(i, None)
        residual = np.maximum(residual - q, 0.0)
        total = residual.sum()
        if total <= 1e-12:
            residual = p.astype(float).copy()
        else:
            residual = residual / total
    return MultiResult(None, sample(residual, rng))


@dataclass(frozen=True)
class TreeVerifyResult:
    accepted_path: list[int]     # committed tokens taken from the tree
    extra_token: int             # resampled or bonus token appended after them
    accepted_nodes: list[int]    # node indices of accepted_path
    verified_positions: int      # target positions consumed (cost accounting)


def verify_tree(
    tree: SpecTree,
    p_at: dict[int, np.ndarray],
    rng: np.random.Generator,
) -> TreeVerifyResult:
    """Walk the tree, committing the longest path the target will accept.

    `p_at` must map ROOT and *every* node index to the target's next-token
    distribution at that node. Descent stops at the first level where no
    candidate survives, or at a leaf, whose distribution supplies the bonus
    token. A missing entry is a programming error, not a recoverable state.
    """
    node = ROOT
    path: list[int] = []
    nodes: list[int] = []
    while True:
        children = tree.children_of(node)
        p = p_at.get(node)
        if p is None:
            # no target distribution here: stop without a bonus draw
            raise KeyError(f"missing target distribution for node {node}")
        if not children:
            return TreeVerifyResult(path, sample(p, rng), nodes, len(p_at))
        result = verify_multi(
            [tree.nodes[c].token for c in children],
            [tree.nodes[c].q for c in children],
            p,
            rng,
        )
        if result.accepted_index is None:
            return TreeVerifyResult(path, int(result.extra_token), nodes, len(p_at))
        node = children[result.accepted_index]
        path.append(tree.nodes[node].token)
        nodes.append(node)


def expected_positions(widths: tuple[int, ...]) -> tuple[int, int]:
    """(node count, verified target positions) for a tree shape.

    Verified positions is nodes + 1: every node is scored, plus the root
    context that the depth-1 candidates are tested against.
    """
    nodes, level = 0, 1
    for w in widths:
        level *= w
        nodes += level
    return nodes, nodes + 1
