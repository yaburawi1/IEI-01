"""Explanation generation from *actually used* artifacts.

Every explanation is assembled from recorded objects only: the hypotheses
fired (with their k level and inferential rule), the specific assertions and
evidence items (with origins), institutional constraints, conflicts and
abstention reasons. No reasoning path is fabricated; if a recommendation has
no recorded basis, the explainer refuses to explain it.
"""
from __future__ import annotations

from .kg import KnowledgeGraph
from .sequence import SequencingOutput, PairDecision
from .reason import Hypothesis


def explain_pair(kg: KnowledgeGraph, out: SequencingOutput, d: PairDecision,
                 hypotheses_by_id: dict[str, Hypothesis]) -> dict:
    base = {
        "pair": [d.source, d.target],
        "decision": d.decision,
        "claim": _claim_text(d),
        "reason": d.reason,
        "constraints": d.constraint_refs,
        "hypotheses": [],
    }
    if d.decision == "ABSTAIN" and not d.supporting_hypotheses:
        base["hypotheses"] = []
        base["note"] = "no evidence-based claim is made for this pair"
        return base
    for hid in d.supporting_hypotheses:
        h = hypotheses_by_id.get(hid)
        if h is None:
            raise ValueError(f"explanation requested for unknown hypothesis {hid}: would be fabrication")
        entry = {
            "hypothesis_id": h.id,
            "kind": h.kind,
            "k": h.k,
            "inferential_rule": h.inferential_basis,
            "concept_path": h.path,
            "assertions": [],
        }
        for aid in h.basis_assertions:
            a = kg.assertions.get(aid)
            if a is None:
                continue
            ev_list = []
            for eid in a.evidence_refs:
                ev = kg.evidence.get(eid)
                if ev is not None:
                    ev_list.append({
                        "evidence_id": ev.id,
                        "origin_ref": ev.origin_ref,
                        "origin_kind": ev.origin_kind,
                        "content": ev.content[:200],
                    })
            entry["assertions"].append({
                "assertion_id": a.id,
                "relation": a.relation,
                "subject": a.subject,
                "object": a.object,
                "qualifier": a.qualifier,
                "status": a.verification_status,
                "evidence": ev_list,
            })
        base["hypotheses"].append(entry)
    return base


def explain_output(kg: KnowledgeGraph, out: SequencingOutput,
                   hypotheses_by_id: dict[str, Hypothesis]) -> dict:
    return {
        "courses": out.courses,
        "summary": out.summary,
        "pairs": [explain_pair(kg, out, d, hypotheses_by_id) for d in out.decisions],
        "partial_order": out.partial_order,
        "cycles": out.cycles,
    }


def _claim_text(d: PairDecision) -> str:
    if d.decision == "PRECEDES":
        return (f"Recommendation: {d.target} should come after {d.source} "
                "(evidence-based, conditional on the recorded hypotheses; not a proof of sufficiency)")
    if d.decision == "CONFLICT":
        return f"Conflicting information for the pair ({d.source}, {d.target}); no precedence proposed"
    if d.decision == "ABSTAIN":
        return f"Abstention for the pair ({d.source}, {d.target})"
    return ""
