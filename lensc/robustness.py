"""Robustness and failure investigation: 10 adversarial cases (R1–R10).

Each case builds a minimal KG or causal setup, exercises the system, and
records observed vs expected (safe) behaviour. Output: outputs/robustness.json
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lensc.kg import (KnowledgeGraph, Course, Concept, Assertion, Evidence,
                      TEACHES, EXPECTS, EDUCATIONAL_DEPENDENCY,
                      UNSPECIFIED, FACILITATIVE, CircularSupportError)
from lensc import reason, sequence, acquire
from lensc.causal import random_dag, sample_linear_gaussian, run_pc, prior_from_knowledge, evaluate

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
RESULTS = []


def record(case, expected, observed, verdict, note=""):
    RESULTS.append({"case": case, "expected_safe_behaviour": expected,
                    "observed": observed, "verdict": verdict, "note": note})


def small_kg():
    kg = KnowledgeGraph()
    kg.add_course(Course("cA", "Course A", origin="test"))
    kg.add_course(Course("cB", "Course B", origin="test"))
    kg.add_course(Course("cC", "Course C", origin="test"))
    return kg


def teach(kg, c, concept, content="test content"):
    ev = Evidence(id="", origin_ref=f"test::{c}", origin_source=f"desc:{c}",
                  origin_kind="course_description", content=content)
    a = Assertion(id="", relation=TEACHES, subject=c, object=concept.id,
                  context="unspecified", polarity="positive", origin="test",
                  acquisition_method="test", verification_status="candidate")
    return kg.add_assertion(a, [ev])


def expect(kg, c, concept, derived=False, derived_from=None):
    a = Assertion(id="", relation=EXPECTS, subject=c, object=concept.id,
                  context="unspecified", polarity="positive", origin="test",
                  acquisition_method="test",
                  verification_status="derived" if derived else "candidate",
                  derived_from=derived_from or [])
    if derived:
        return kg.add_derived_assertion(a, derived_from)
    ev = Evidence(id="", origin_ref=f"test::{c}", origin_source=f"desc:{c}",
                  origin_kind="course_description", content=f"expects {concept.preferred_name}")
    return kg.add_assertion(a, [ev])


def dep(kg, x, z, qualifier=UNSPECIFIED, supports=1, opposes=0, subject_name=None):
    cx = kg.concept_by_name(x) or kg.add_concept(Concept(f"KC:{x.replace(' ', '_')}", x, "test"))
    cz = kg.concept_by_name(z) or kg.add_concept(Concept(f"KC:{z.replace(' ', '_')}", z, "test"))
    evs, stances = [], []
    for i in range(supports):
        evs.append(Evidence(id="", origin_ref=f"test::dep::{x}->{z}::{i}",
                            origin_source=f"ann:{i}", origin_kind="human_annotation",
                            content=f"vote {i}: {z} prereq of {x}"))
        stances.append("support")
    for i in range(opposes):
        evs.append(Evidence(id="", origin_ref=f"test::depopp::{x}->{z}::{i}",
                            origin_source=f"annopp:{i}", origin_kind="human_annotation",
                            content=f"vote {i}: {x} prereq of {z}"))
        stances.append("oppose")
    a = Assertion(id="", relation=EDUCATIONAL_DEPENDENCY, subject=cx.id, object=cz.id,
                  context="computer_science", polarity="positive", origin="test",
                  acquisition_method="test", verification_status="candidate",
                  qualifier=qualifier)
    return kg.add_assertion(a, evs, stances)


def concept(kg, name):
    return kg.concept_by_name(name) or kg.add_concept(
        Concept(f"KC:{name.replace(' ', '_')}", name, "test"))


def main():
    # R1 missing knowledge: target expects nothing -> abstain
    kg = small_kg()
    teach(kg, "cA", concept(kg, "loops"))
    r = reason.prepare_hypotheses(kg, "cA", "cB")
    s = sequence.sequence_courses(kg, ["cA", "cB"], [r])
    safe = s.summary["abstentions"] == 1 and s.summary["precedence_evidence_based"] == 0
    record("R1 missing knowledge (no EXPECTS, no dependencies)",
           "abstain, no fabricated precedence",
           f"{s.summary}", "PASS" if safe else "FAIL")

    # R2 duplicate evidence: same evidence twice must count once
    kg = small_kg()
    c = concept(kg, "recursion")
    ev = Evidence(id="", origin_ref="x", origin_source="src1", origin_kind="t",
                  content="recursion is taught")
    a1 = Assertion(id="", relation=TEACHES, subject="cA", object=c.id, context="unspecified",
                   polarity="positive", origin="t", acquisition_method="t",
                   verification_status="candidate")
    kg.add_assertion(a1, [ev])
    ev2 = Evidence(id="", origin_ref="y", origin_source="src1", origin_kind="t",
                   content="recursion is taught")
    kg.add_evidence(ev2, assertion_id=a1.id)
    sp, sm = kg.support_counts(a1)
    record("R2 duplicate evidence", "support counts remain 1 (no double counting)",
           f"s+={sp}, s-={sm}, evidence records={len(kg.evidence)}",
           "PASS" if sp == 1 and len(kg.evidence) == 1 else "FAIL")

    # R3 conflicting evidence: block eligibility, preserve conflict
    kg = small_kg()
    dep(kg, "recursion", "iteration", supports=1, opposes=1)
    a = next(a for a in kg.assertions.values() if a.relation == EDUCATIONAL_DEPENDENCY)
    ok, why = kg.eligible(a)
    record("R3 conflicting evidence", "ineligible with conflict preserved, not silently dropped",
           f"eligible={ok}, reason={why}, status={a.verification_status}",
           "PASS" if (not ok and a.verification_status == "conflicted") else "FAIL")

    # R4 ambiguous concepts: same normalized name via alternates
    kg = small_kg()
    kg.add_concept(Concept("KC:python_lang", "Python (programming language)", "test",
                           alternates=["python"]))
    kg.add_concept(Concept("KC:python_snake", "Python (snake)", "test", alternates=["python"]))
    hit = kg.concept_by_name("python")
    amb = kg.ambiguous_names()
    record("R4 ambiguous concept linking", "deterministic resolution + ambiguity reported",
           f"resolved={hit.preferred_name}; ambiguous names detected={len(amb)}",
           "PARTIAL" if hit.preferred_name == "Python (programming language)" else "FAIL",
           "linking is deterministic but the ambiguity warning must be surfaced to the user")

    # R5 incorrect dependency (wrong direction) contradicted by constraint
    kg = small_kg()
    teach(kg, "cB", concept(kg, "advanced topic"))
    expect(kg, "cA", concept(kg, "advanced topic"))
    # wrong: cB before cA hypothesised; constraint says cA after cB is FALSE i.e. constraint (cB after cA)
    r = reason.prepare_hypotheses(kg, "cB", "cA")
    s = sequence.sequence_courses(kg, ["cA", "cB"], [r],
                                  institutional_constraints=[("cB", "cA", "test-catalog")])
    d = s.decisions[0]
    record("R5 incorrect dependency vs institutional constraint",
           "abstain with conflict reported, not forced order",
           f"{d.decision}: {d.reason}",
           "PASS" if d.decision in ("ABSTAIN", "CONFLICT") else "FAIL")

    # R6 invalid multi-hop inference: k=2 chain must stay discovery-only
    kg = small_kg()
    teach(kg, "cA", concept(kg, "graphs"))
    concept(kg, "self-recall")
    expect(kg, "cC", concept(kg, "self-recall"))
    dep(kg, "graphs", "intermediate", qualifier=FACILITATIVE)
    dep(kg, "intermediate", "self-recall", qualifier=FACILITATIVE)
    r = reason.prepare_hypotheses(kg, "cA", "cC", k_max=2)
    kinds = {h.status for h in r.hypotheses if h.k >= 2}
    s = sequence.sequence_courses(kg, ["cA", "cC"], [r])
    record("R6 invalid multi-hop (Graphs->Self-recall via 2 hops)",
           "indirect path discovery-only; no precedence from uncomposed chains",
           f"hypothesis statuses={kinds or 'none produced'}; sequencing={s.summary}",
           "PASS" if all(k == "discovery_only" for k in kinds) else "FAIL")

    # R7 cyclic institutional constraints
    kg = small_kg()
    s = sequence.sequence_courses(kg, ["cA", "cB"], [],
                                  institutional_constraints=[("cA", "cB", "cat"), ("cB", "cA", "cat")])
    d = s.decisions[0]
    record("R7 cyclic precedence constraints", "conflict reported, no DAG forced, no crash",
           f"{d.decision}; cycles={s.cycles}",
           "PASS" if d.decision == "CONFLICT" else "FAIL")

    # R8 missing causal variables: prior referencing unmapped concept is dropped
    dag = random_dag(6, 0.3, seed=1)
    data, _ = sample_linear_gaussian(dag, 200, seed=2)
    prior, st = prior_from_knowledge({0: 0, 1: 1, 2: 2},
                                     [(0, 1), (3, 4), (5, 0)], 0.0, 0.0, seed=1)
    est = run_pc(data, 0.05, prior)
    record("R8 missing causal variables", "unmappable priors dropped with counts; learning proceeds",
           f"prior stats={st}; PC completed={est is not None}",
           "PASS" if st["dropped"] == 2 and st["used"] == 1 else "FAIL")

    # R9 incorrect causal priors: fully flipped priors must degrade measurably, not crash
    dag = random_dag(8, 0.25, seed=3)
    data, _ = sample_linear_gaussian(dag, 500, seed=4)
    pairs = [(i, j) for i in range(8) for j in range(8) if dag[i, j]]
    pgood, _ = prior_from_knowledge({i: i for i in range(8)}, pairs, 0.0, 0.0, seed=9)
    pbad, _ = prior_from_knowledge({i: i for i in range(8)}, pairs, 1.0, 0.0, seed=9)
    m0 = evaluate(run_pc(data, 0.05), dag)
    mg = evaluate(run_pc(data, 0.05, pgood), dag)
    mb = evaluate(run_pc(data, 0.05, pbad), dag)
    record("R9 incorrect causal priors (100% flipped)",
           "wrong priors must degrade SHD relative to data-only and must not crash",
           f"SHD good={mg['shd_cpdag']}, data-only={m0['shd_cpdag']}, bad={mb['shd_cpdag']}",
           "PASS" if mb["shd_cpdag"] > m0["shd_cpdag"] else "CHECK",
           "correct priors can score marginally worse than data-only when they force "
           "orientations the CPDAG leaves unidentifiable (over-claiming); see report H")

    # R10 insufficient information for recommendation: names-only input
    kg = small_kg()
    s = sequence.sequence_courses(kg, ["cX", "cY"], [])
    record("R10 names-only / no knowledge", "abstention for all pairs; no invented courses",
           f"{s.summary}",
           "PASS" if s.summary["abstentions"] == 1 and len(s.courses) == 2 else "FAIL")

    # Extra: circular support detection
    try:
        kg = small_kg()
        c = concept(kg, "x")
        base = teach(kg, "cA", c)
        expect(kg, "cB", c, derived=True,
               derived_from=["CONSTRAINT:cB|cA", base.id])
        cy = concept(kg, "y")
        # simulate a self-referential derivation on a fresh pair
        bad = Assertion(id="", relation=EXPECTS, subject="cB", object=cy.id,
                        context="unspecified", polarity="positive", origin="t",
                        acquisition_method="t", verification_status="derived")
        registered = kg.add_derived_assertion(bad, ["SELF"])
        # inject the self-loop manually after registration
        registered.derived_from = [registered.id]
        kg.validate_no_circular_support()
        record("EXTRA circular support", "CircularSupportError raised",
               "no error raised", "FAIL")
    except CircularSupportError:
        record("EXTRA circular support", "CircularSupportError raised",
               "CircularSupportError raised", "PASS")

    os.makedirs(OUT, exist_ok=True)
    json.dump(RESULTS, open(os.path.join(OUT, "robustness.json"), "w"), indent=1)
    n_pass = sum(1 for r in RESULTS if r["verdict"] == "PASS")
    print(f"robustness: {n_pass}/{len(RESULTS)} PASS")
    for r in RESULTS:
        print(f"  [{r['verdict']:7s}] {r['case']}: {r['observed'][:110]}")


if __name__ == "__main__":
    main()
