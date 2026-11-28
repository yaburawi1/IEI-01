"""Curriculum sequencing: evidence-based pairwise precedence + partial order.

Preparation != precedence: preparation hypotheses are *candidates*; a
recommended precedence (i AFTER b) is proposed only when at least one
eligible preparation hypothesis supports it (k<=1 by default), no opposing
evidence blocks it, and no institutional constraint or conflict contradicts
it. Conflicts and abstentions are reported unresolved. Cyclic constraint
sets are detected and reported — no DAG is forced.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .kg import KnowledgeGraph
from .reason import ReasoningResult, Hypothesis


@dataclass
class PairDecision:
    source: str
    target: str
    decision: str            # PRECEDES | PRECEDES_CONSTRAINT | CONFLICT | ABSTAIN
    supporting_hypotheses: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    constraint_refs: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class SequencingOutput:
    courses: list[str]
    decisions: list[PairDecision] = field(default_factory=list)
    partial_order: list[list[str]] = field(default_factory=list)  # topological tiers
    cycles: list[list[str]] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


def sequence_courses(kg: KnowledgeGraph, courses: list[str],
                     hypothesis_results: list[ReasoningResult],
                     institutional_constraints: list[tuple[str, str, str]] | None = None,
                     local_teaches_expects_allowed: bool = True) -> SequencingOutput:
    """courses: the supplied input set C_u. Nothing outside it is introduced.

    institutional_constraints: list of (after_course, before_course, source).
      An institutional constraint alone is NOT an evidence-based preparation
      hypothesis; it is used as a constraint on the final order and recorded.
    """
    constraints = []
    for after, before, src in (institutional_constraints or []):
        if after in courses and before in courses:
            constraints.append((after, before, src))

    hyp_by_pair: dict[tuple[str, str], list[Hypothesis]] = {}
    for r in hypothesis_results:
        for h in r.hypotheses:
            if h.status != "eligible_for_sequencing":
                continue
            hyp_by_pair.setdefault((h.source_course, h.target_course), []).append(h)

    decisions: list[PairDecision] = []
    pair_list = [(a, b) for i, a in enumerate(courses) for b in courses[i + 1:]]

    for a, b in pair_list:
        fw = hyp_by_pair.get((a, b), [])          # a prepares b  (a before b)
        bw = hyp_by_pair.get((b, a), [])          # b prepares a  (b before a)
        # constraint tuple (after, before): 'before' precedes 'after'
        const_ba = [(x, y, s) for x, y, s in constraints if (x, y) == (a, b)]  # b before a
        const_ab = [(x, y, s) for x, y, s in constraints if (x, y) == (b, a)]  # a before b
        ev = sorted({e for h in fw + bw for e in h.basis_evidence})
        hyp_ids = [h.id for h in fw + bw]

        if fw and bw:
            decisions.append(PairDecision(
                a, b, "CONFLICT", hyp_ids, ev, [],
                "preparation hypotheses in both directions; conflict preserved, no precedence proposed"))
            continue
        if const_ab and const_ba:
            decisions.append(PairDecision(
                a, b, "CONFLICT", [], [], [s for _, _, s in const_ab + const_ba],
                "cyclic institutional constraints; reported unresolved"))
            continue
        if fw and not const_ba:
            decisions.append(PairDecision(
                a, b, "PRECEDES", [h.id for h in fw], ev,
                [s for _, _, s in const_ab],
                "eligible preparation hypothesis (k<=1) supports a BEFORE b" +
                ("; consistent institutional constraint" if const_ab else "")))
            continue
        if bw and not const_ab:
            decisions.append(PairDecision(
                b, a, "PRECEDES", [h.id for h in bw], ev,
                [s for _, _, s in const_ba],
                "eligible preparation hypothesis (k<=1) supports b BEFORE a" +
                ("; consistent institutional constraint" if const_ba else "")))
            continue
        if fw and const_ba or bw and const_ab:
            side = "a-before-b" if fw else "b-before-a"
            decisions.append(PairDecision(
                a, b, "ABSTAIN", hyp_ids, ev,
                [s for _, _, s in const_ab + const_ba],
                f"preparation hypothesis ({side}) contradicted by institutional constraint; "
                "conflict reported, no precedence proposed"))
            continue
        if const_ab:   # constraint says a before b
            decisions.append(PairDecision(
                a, b, "PRECEDES_CONSTRAINT", [], [], [s for _, _, s in const_ab],
                "institutional constraint only (no evidence-based preparation hypothesis)"))
            continue
        if const_ba:   # constraint says b before a
            decisions.append(PairDecision(
                b, a, "PRECEDES_CONSTRAINT", [], [], [s for _, _, s in const_ba],
                "institutional constraint only (no evidence-based preparation hypothesis)"))
            continue
        decisions.append(PairDecision(
            a, b, "ABSTAIN", [], [], [],
            "no eligible preparation hypothesis in either direction; insufficient information"))
    return _finish(courses, decisions)


def _finish(courses, decisions) -> SequencingOutput:
    out = SequencingOutput(courses=list(courses), decisions=decisions)
    # precedence graph only from PRECEDES decisions
    adj: dict[str, set[str]] = {c: set() for c in courses}
    for d in decisions:
        if d.decision in ("PRECEDES", "PRECEDES_CONSTRAINT"):
            adj[d.source].add(d.target)
    # cycle detection (DFS)
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {c: WHITE for c in courses}
    cycles = []

    def dfs(u, stack):
        color[u] = GRAY
        stack.append(u)
        for v in sorted(adj[u]):
            if color[v] == GRAY:
                i = stack.index(v)
                cycles.append(stack[i:] + [v])
            elif color[v] == WHITE:
                dfs(v, stack)
        stack.pop()
        color[u] = BLACK

    for c in courses:
        if color[c] == WHITE:
            dfs(c, [])
    out.cycles = cycles
    # topological tiers (Kahn) over acyclic part; if cycles exist, tiers are
    # computed after removing cycle-internal edges is NOT attempted — report instead
    if not cycles:
        indeg = {c: 0 for c in courses}
        for u in courses:
            for v in adj[u]:
                indeg[v] += 1
        remaining = {c: set(adj[c]) for c in courses}
        tiers = []
        cur = [c for c in courses if indeg[c] == 0]
        placed = set(cur)
        while cur:
            tiers.append(sorted(cur))
            nxt = []
            for u in cur:
                for v in sorted(remaining[u]):
                    indeg[v] -= 1
                    if indeg[v] == 0 and v not in placed:
                        nxt.append(v)
                        placed.add(v)
            cur = sorted(set(nxt))
        out.partial_order = tiers
    out.summary = {
        "pairs": len(decisions),
        "precedence_evidence_based": sum(1 for d in decisions if d.decision == "PRECEDES"),
        "precedence_constraint_only": sum(1 for d in decisions if d.decision == "PRECEDES_CONSTRAINT"),
        "conflicts": sum(1 for d in decisions if d.decision == "CONFLICT"),
        "abstentions": sum(1 for d in decisions if d.decision == "ABSTAIN"),
        "constraint_cycles": len(out.cycles),
    }
    return out
