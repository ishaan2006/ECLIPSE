"""Branch tree view (F89 / R89) [host].

Branches are nodes with one or more parent hashes (a soup has two parents, so the structure is a DAG). Missing parents
are flagged, not invented. Rankings are computed separately for each evaluation protocol, so scores from incompatible
protocols never share one axis.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BranchTreeView:
    nodes: dict[str, Mapping]
    parents: dict[str, tuple[str, ...]]
    missing_parents: list[tuple[str, str]] = field(default_factory=list)

    def ancestors(self, branch_hash: str) -> set[str]:
        """Every branch reachable through parent links (excluding the branch itself)."""
        if branch_hash not in self.nodes:
            raise KeyError(f"unknown branch {branch_hash}")
        found: set[str] = set()
        stack = list(self.parents[branch_hash])
        while stack:
            current = stack.pop()
            if current in found or current not in self.nodes:
                continue
            found.add(current)
            stack.extend(self.parents[current])
        return found

    def rank_by_protocol(self) -> dict[str, list[str]]:
        """Branch hashes per evaluation protocol, best selection accuracy first. Ties break on hash."""
        groups: dict[str, list[str]] = {}
        for branch_hash in sorted(self.nodes):
            groups.setdefault(self.nodes[branch_hash]["evaluation_protocol"], []).append(branch_hash)
        return {
            protocol: sorted(members, key=lambda h: (-self.nodes[h]["selection_accuracy"], h))
            for protocol, members in groups.items()
        }


def _check_acyclic(parents: Mapping[str, tuple[str, ...]]) -> None:
    state: dict[str, int] = {}  # 1 = visiting, 2 = done

    def visit(node: str) -> None:
        if state.get(node) == 1:
            raise ValueError(f"branch graph has a cycle through {node}")
        if state.get(node) == 2:
            return
        state[node] = 1
        for parent in parents.get(node, ()):
            if parent in parents:
                visit(parent)
        state[node] = 2

    for node in parents:
        visit(node)


def build_branch_tree(manifests: Iterable[Mapping]) -> BranchTreeView:
    nodes: dict[str, Mapping] = {}
    parents: dict[str, tuple[str, ...]] = {}
    for manifest in manifests:
        branch_hash = manifest["branch_hash"]
        if branch_hash in nodes:
            raise ValueError(f"duplicate branch hash {branch_hash}")
        nodes[branch_hash] = dict(manifest)
        parents[branch_hash] = tuple(manifest["parent_hashes"])
    missing = [(child, parent) for child, parent_hashes in parents.items()
               for parent in parent_hashes if parent not in nodes]
    _check_acyclic({child: tuple(p for p in parent_hashes if p in nodes) for child, parent_hashes in parents.items()})
    return BranchTreeView(nodes=nodes, parents=parents, missing_parents=missing)
