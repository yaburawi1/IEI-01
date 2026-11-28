"""Symbolic reasoning: bounded-path preparation hypotheses (KMR-05).

Single shared bounded-path mechanism over eligible EDUCATIONAL_DEPENDENCY
edges between concepts:

  k=0  direct match       T(ci,x) and Q(cj,x)  -> supply hypothesis H0
  k=1  direct dependency  T(ci,x), Q(cj,z), dep(x,z) -> contribution H1
  k>=2 bounded indirect   chains of qualified dependency edges up to k_max;
                          discovery-only, never used for precedence by default

Supply vs contribution is preserved: H0 says "ci potentially supplies the
knowledge cj expects"; H1 says "ci may contribute to *acquiring* z" — it is
never converted into "ci teaches z". BROADER_THAN edges are used only for
candidate retrieval, never inside dependency paths. No transitivity is
assumed; every hypothesis carries its full inferential basis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter

from .kg import (KnowledgeGraph, TEACHES, EXPECTS, EDUCATIONAL_DEPENDENCY,
                 FACILITATIVE, REQUIRED)

GENERICITY_THRESHOLD = 50   # decision D-08: dependency degree >= threshold -> too generic


def _context_compatible(c1: str, c2: str) -> bool:
    return c1 == c2 or c1 == "unspecified" or c2 == "unspecified"


def generic_concepts(kg: KnowledgeGraph, threshold: int = GENERICITY_THRESHOLD) -> set[str]:
    """Concepts whose (undirected) eligible dependency degree is at or above
    the threshold. Observed top ~1% of the CPR-Recover annotation network
    (e.g. 'Computer science' degree 146, 'Algorithm' 112). Used ONLY to block
    direct inference roles (k=0 supply, k=1 dependency endpoints); such
    concepts remain stored and usable for retrieval/candidate matching."""
    deg = Counter()
    for a in kg.assertions.values():
        if a.relation == EDUCATIONAL_DEPENDENCY and a.polarity == "positive":
            ok, _ = kg.eligible(a)
            if not ok:
                continue
            deg[a.subject] += 1
            deg[a.object] += 1
    return {cid for cid, d in deg.items() if d >= threshold}


@dataclass
class Hypothesis:
    id: str
    kind: str                 # SUPPLY (k=0) | CONTRIBUTE_DIRECT (k=1) | CONTRIBUTE_INDIRECT (k>=2)
    k: int
    source_course: str
    target_course: str
    path: list                # list of concept ids [x, ..., z]
    basis_assertions: list[str]
    basis_evidence: list[str]
    inferential_basis: str    # human-readable rule that fired
    status: str = "hypothesis"   # hypothesis | eligible_for_sequencing | discovery_only | blocked


@dataclass
class ReasoningResult:
    hypotheses: list[Hypothesis] = field(default_factory=list)
    blocked: list[dict] = field(default_factory=list)   # near-misses with reasons
    stats: dict = field(default_factory=dict)


def _eligible_dep_edges(kg: KnowledgeGraph, min_support: int = 1,
                        allow_derived: bool = False,
                        generic: set[str] | None = None):
    """Eligible, qualified educational dependency edges: concept -> successors.
    Edges touching generic concepts (degree filter, decision D-08) are excluded
    from direct inference."""
    edges: dict[str, list[tuple[str, str, str]]] = {}
    generic = generic if generic is not None else set()
    for a in kg.assertions.values():
        if a.relation != EDUCATIONAL_DEPENDENCY or a.polarity != "positive":
            continue
        if a.subject in generic or a.object in generic:
            continue
        ok, why = kg.eligible(a, min_support=min_support, allow_derived=allow_derived)
        if not ok:
            continue
        if a.qualifier not in (FACILITATIVE, REQUIRED):
            # UNSPECIFIED qualifier may support discovery but is recorded as such
            pass
        edges.setdefault(a.subject, []).append((a.object, a.id, a.qualifier or "UNSPECIFIED"))
    return edges


def _course_teaches(kg, course_id):
    return {a.object: a.id for a in kg.assertions.values()
            if a.relation == TEACHES and a.subject == course_id and a.polarity == "positive"}


def _course_expects(kg, course_id):
    out = {}
    for a in kg.assertions.values():
        if a.relation == EXPECTS and a.subject == course_id and a.polarity == "positive":
            ok, _why = kg.eligible(a, allow_derived=True)
            if ok:
                out[a.object] = a.id
    return out


def _expects_circular_for_source(kg, expects_assertion_id: str, source_course: str) -> bool:
    """True if the EXPECTS assertion was DERIVED from an institutional
    prerequisite via the source course's own TEACHES assertion (rule R-EX).
    Using it in a k=0 'supply' hypothesis with the same source would re-derive
    the premise — circular support (KMR-04)."""
    a = kg.assertions.get(expects_assertion_id)
    if not a or not a.derived_from:
        return False
    for ref in a.derived_from:
        base = kg.assertions.get(ref)
        if base is not None and base.relation == TEACHES and base.subject == source_course:
            return True
    return False


def prepare_hypotheses(kg: KnowledgeGraph, source_course: str, target_course: str,
                       k_max: int = 2, use_indirect: bool = False) -> ReasoningResult:
    """Produce preparation hypotheses for (source -> target) with bounded paths.

    use_indirect=False keeps k>=2 results discovery-only (excluded from
    sequencing) — the default operational choice for v1.
    """
    res = ReasoningResult()
    generic = generic_concepts(kg)
    dep_edges = _eligible_dep_edges(kg, generic=generic)
    teaches = {x: aid for x, aid in _course_teaches(kg, source_course).items()
               if x not in generic}
    expects = {x: aid for x, aid in _course_expects(kg, target_course).items()
               if x not in generic}
    # context compatibility (KMR-05): teach/expect contexts must match or be unspecified
    teaches_ctx = {kg.assertions[aid].context for aid in teaches.values()}
    expects_ctx = {kg.assertions[aid].context for aid in expects.values()}
    if teaches_ctx and expects_ctx and not any(
            _context_compatible(t, q) for t in teaches_ctx for q in expects_ctx):
        res.blocked.append({"pair": [source_course, target_course],
                            "reason": f"context mismatch: teach contexts {sorted(teaches_ctx)} "
                                      f"vs expect contexts {sorted(expects_ctx)}"})
    if not teaches:
        res.blocked.append({"pair": [source_course, target_course], "reason": "no eligible TEACHES for source"})
    if not expects:
        res.blocked.append({"pair": [source_course, target_course], "reason": "no eligible EXPECTS for target"})
    counter = 0

    def add_hyp(kind, k, path, basis_as, basis_ev, rule, status):
        nonlocal counter
        counter += 1
        res.hypotheses.append(Hypothesis(
            id=f"HP:{source_course}->{target_course}:{counter}",
            kind=kind, k=k, source_course=source_course, target_course=target_course,
            path=list(path), basis_assertions=basis_as, basis_evidence=basis_ev,
            inferential_basis=rule, status=status))

    # ---- k = 0: direct match (supply) ----
    matched = set(teaches) & set(expects)
    for x in sorted(matched):
        if _expects_circular_for_source(kg, expects[x], source_course):
            res.blocked.append({
                "pair": [source_course, target_course],
                "reason": (f"circular support blocked: EXPECTS({target_course}, x={x}) was derived "
                           "from this source course's own TEACHES via institutional prerequisite "
                           "(rule R-EX); reusing it as independent supply evidence is circular"),
            })
            continue
        ev = list(dict.fromkeys(
            _assertion_evidence(kg, teaches[x]) + _assertion_evidence(kg, expects[x])))
        add_hyp(
            "SUPPLY", 0, [x], [teaches[x], expects[x]], ev,
            "H0: T(ci,x) AND Q(cj,x) with compatible identity/context and adequate evidence "
            "-> potential contribution to supplying expected knowledge x (not mastery/sufficiency)",
            "eligible_for_sequencing")
    # ---- k >= 1: dependency paths ----
    for x in sorted(teaches):
        for z in sorted(expects):
            if z == x:
                continue  # covered by k=0
            paths = _bounded_paths(dep_edges, x, z, k_max)
            for path in paths:
                k = len(path) - 1
                dep_assert_ids = []
                for u, v in zip(path, path[1:]):
                    dep_assert_ids.append(next(aid for (vv, aid, q) in dep_edges[u] if vv == v))
                ev = list(dict.fromkeys(
                    _assertion_evidence(kg, teaches[x]) + _assertion_evidence(kg, expects[z])
                    + [e for aid in dep_assert_ids for e in _assertion_evidence(kg, aid)]))
                if k == 1:
                    rule = ("H1: T(ci,x) AND Q(cj,z) AND dep(x,z) qualified -> hypothesis of "
                            "contribution to learning z (no proof that ci teaches z)")
                    status = "eligible_for_sequencing"
                else:
                    rule = ("H2 indirect: chain of qualified dependencies (k=%d) -> indirect "
                            "contribution hypothesis; composition conditions NOT established, "
                            "discovery-only" % k)
                    status = "eligible_for_sequencing" if use_indirect else "discovery_only"
                add_hyp("CONTRIBUTE_DIRECT" if k == 1 else "CONTRIBUTE_INDIRECT",
                        k, path, [teaches[x], expects[z]] + dep_assert_ids, ev, rule, status)

    # ---- blocked dependency near-misses (why nothing fired) ----
    if not res.hypotheses and teaches and expects:
        # examine one-hop candidate deps that were ineligible, for diagnosis
        for x in sorted(teaches):
            for z in sorted(expects):
                if z in dep_edges.get(x, []) or any(v == z for v, _, _ in dep_edges.get(x, [])):
                    res.blocked.append({"pair": [source_course, target_course],
                                        "reason": "dependency edges present but ineligible (support/conflict)"})
    res.stats = {
        "k0_supply": sum(1 for h in res.hypotheses if h.k == 0),
        "k1_direct": sum(1 for h in res.hypotheses if h.k == 1),
        "k_ge2_indirect": sum(1 for h in res.hypotheses if h.k >= 2),
        "eligible_for_sequencing": sum(1 for h in res.hypotheses if h.status == "eligible_for_sequencing"),
        "discovery_only": sum(1 for h in res.hypotheses if h.status == "discovery_only"),
        "blocked_reasons": len(res.blocked),
    }
    return res


def _assertion_evidence(kg, assertion_id):
    a = kg.assertions.get(assertion_id)
    return list(a.evidence_refs) if a else []


def _bounded_paths(edges: dict, start: str, goal: str, k_max: int) -> list[list[str]]:
    """All simple dependency paths start->goal with at most k_max edges.
    BROADER_THAN is intentionally NOT traversable here."""
    out = []
    stack = [(start, [start])]
    while stack:
        node, path = stack.pop()
        if len(path) - 1 >= k_max:
            continue
        for nxt, _aid, _q in edges.get(node, []):
            if nxt in path:
                continue
            new = path + [nxt]
            if nxt == goal:
                out.append(new)
            else:
                stack.append((nxt, new))
    return out


def summarize(results: list[ReasoningResult]) -> dict:
    agg = {"hypotheses": 0, "k0_supply": 0, "k1_direct": 0, "k_ge2_indirect": 0,
           "eligible_for_sequencing": 0, "discovery_only": 0, "blocked_pairs": 0}
    for r in results:
        agg["hypotheses"] += len(r.hypotheses)
        agg["k0_supply"] += r.stats.get("k0_supply", 0)
        agg["k1_direct"] += r.stats.get("k1_direct", 0)
        agg["k_ge2_indirect"] += r.stats.get("k_ge2_indirect", 0)
        agg["eligible_for_sequencing"] += r.stats.get("eligible_for_sequencing", 0)
        agg["discovery_only"] += r.stats.get("discovery_only", 0)
        agg["blocked_pairs"] += 1 if r.blocked else 0
    return agg
