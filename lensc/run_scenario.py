"""End-to-end scenario execution: writes one JSON artifact per pipeline stage.

Scenario (real educational data, CPR-Recover): a small CMU CS course set with
descriptions; institutional prerequisites from cs_edges.csv act as constraints;
human-annotated concept prerequisites act as (independently sourced) knowledge.

Input tiers tested:
  T1 names-only, T2 names+descriptions (default run), T3 full (T2 + annotations
  as enriched dependency knowledge). Tier switching is done by the experiments
  module; this script executes the T3 default pipeline with full trace.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lensc import acquire, reason, sequence, explain
from lensc.kg import KnowledgeGraph
from lensc.measure import Timer, peak_memory_mib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "raw", "cpr_recover")
OUT = os.path.join(BASE, "outputs")

SCENARIO_COURSES = [
    "cmu_15-122",   # Principles of Imperative Computation
    "cmu_15-112",   # Fundamentals of Programming
    "cmu_15-150",   # Principles of Functional Programming
    "cmu_15-210",   # Parallel and Sequential Data Structures
    "cmu_15-251",   # Great Ideas in Theoretical Computer Science
    "cmu_15-213",   # Introduction to Computer Systems
    "cmu_15-451",   # Algorithm Design and Analysis
    "cmu_15-455",   # Undergraduate Complexity Theory
]


def main():
    os.makedirs(OUT, exist_ok=True)
    trace = []

    # ---------------- Stage 1: acquisition ----------------
    kg = KnowledgeGraph()
    with Timer() as t:
        courses = acquire.load_courses(kg, os.path.join(DATA, "cs_courses.csv"))
        gazetteer = acquire.build_concept_gazetteer(os.path.join(DATA, "cs_preqs.csv"))
        scenario = [c for c in courses if c.id in SCENARIO_COURSES]
        teaches = []
        candidate_records = []
        for c in scenario:
            found = acquire.link_concepts_in_course(kg, c, gazetteer)
            counts = {}
            from lensc.lexicon import normalize
            dn = normalize(c.description or "")
            for concept, display in found:
                counts[concept.id] = counts.get(concept.id, 0) + 1
            for concept, display in found:
                teaches.append(acquire.make_teaches_assertion(
                    kg, c, concept, counts[concept.id]))
            cand = acquire.candidate_phrases(kg, c, gazetteer)
            candidate_records.append({"course": c.id, "candidates": cand})
            ex = acquire.extract_expects(kg, c, gazetteer)
    trace.append({
        "function": "5.1 acquisition",
        "actual_input": f"{len(scenario)} courses with descriptions (CPR-Recover cs_courses.csv)",
        "processing": "title extraction; Wikipedia-title gazetteer linking; lexical candidate generation; prereq-sentence regex",
        "actual_output": {"courses": len(scenario), "teaches_assertions": len(teaches),
                          "expects_assertions": len(ex),
                          "semantic_candidates_not_asserted": sum(len(r['candidates']) for r in candidate_records)},
        "downstream_use": "KG stage 2; candidates used only for inspection/E1",
        "limitations": "gazetteer inherited from dataset authors' wikification; regex EXPECTS very sparse (10/654 descriptions mention prerequisites)",
    })
    stage1 = {
        "scenario_courses": {c.id: {"name": c.name, "description": c.description}
                             for c in scenario},
        "teaches_assertions": len(teaches),
        "expects_assertions": len(ex),
        "semantic_candidates_only": candidate_records,
        "elapsed_s": round(t.elapsed, 4),
    }
    json.dump(stage1, open(os.path.join(OUT, "stage1_acquisition.json"), "w"), indent=1)

    # ---------------- Stage 2: knowledge model (add annotations + constraints) ----------------
    with Timer() as t:
        deps = acquire.import_dependency_annotations(
            kg, os.path.join(DATA, "cs_annotations.tsv"), gazetteer, majority=2)
        constraints = acquire.load_institutional_constraints(
            os.path.join(DATA, "cs_edges.csv"))
        derived_expects = acquire.derive_expects_from_constraints(kg, constraints)
        kg.validate_no_circular_support()
    trace.append({
        "function": "5.2 knowledge model",
        "actual_input": "TEACHES/EXPECTS assertions + cs_annotations.tsv + cs_edges.csv",
        "processing": "assertion registration, evidence dedup, origin-independence counting, conflict preservation, circular-support validation",
        "actual_output": dict(kg.summary(), derived_expects=len(derived_expects)),
        "downstream_use": "symbolic reasoning eligibility; sequencing constraints",
        "limitations": "annotation provenance is majority-of-3 crowdsourced votes; UNSPECIFIED dependency qualifiers block necessity claims; derived EXPECTS (rule R-EX) reuses institutional-prereq semantics and is excluded from circular reuse",
    })
    json.dump(kg.summary(), open(os.path.join(OUT, "stage2_kg_summary.json"), "w"), indent=1)
    kg.save(os.path.join(OUT, "stage2_kg.json"))

    # ---------------- Stage 3: symbolic reasoning ----------------
    with Timer() as t:
        results = []
        for src in SCENARIO_COURSES:
            for tgt in SCENARIO_COURSES:
                if src != tgt:
                    results.append(reason.prepare_hypotheses(kg, src, tgt, k_max=2))
    trace.append({
        "function": "5.3 symbolic reasoning",
        "actual_input": f"{len(SCENARIO_COURSES)}x{len(SCENARIO_COURSES)-1} ordered course pairs; eligible KG assertions",
        "processing": "bounded-path search k=0/1/2 over eligible EDUCATIONAL_DEPENDENCY edges; supply vs contribution kept distinct",
        "actual_output": reason.summarize(results),
        "downstream_use": "sequencing precedence candidates",
        "limitations": "k>=2 paths kept discovery-only; eligibility requires >=1 independent supporting origin and zero unresolved conflicts",
    })
    hyp_dump = []
    for r in results:
        for h in r.hypotheses:
            hyp_dump.append({
                "id": h.id, "kind": h.kind, "k": h.k,
                "source": h.source_course, "target": h.target_course,
                "path": h.path, "status": h.status,
                "inferential_basis": h.inferential_basis,
                "basis_assertions": h.basis_assertions,
                "basis_evidence": h.basis_evidence,
            })
    json.dump({"summary": reason.summarize(results), "hypotheses": hyp_dump,
               "elapsed_s": round(t.elapsed, 4)},
              open(os.path.join(OUT, "stage3_hypotheses.json"), "w"), indent=1)

    # ---------------- Stage 4: sequencing ----------------
    with Timer() as t:
        seq_out = sequence.sequence_courses(
            kg, SCENARIO_COURSES, results,
            institutional_constraints=[(a, b, s) for a, b, s in constraints
                                      if a in SCENARIO_COURSES and b in SCENARIO_COURSES])
    trace.append({
        "function": "5.5 sequencing",
        "actual_input": f"course set C_u (n={len(SCENARIO_COURSES)}), {seq_out.summary['pairs']} pairs, institutional constraints subset",
        "processing": "pairwise precedence from eligible preparation hypotheses; conflicts preserved; cycles detected; partial order via topological tiers",
        "actual_output": seq_out.summary,
        "downstream_use": "explanation stage",
        "limitations": "no optimization; no DAG forcing; institutional constraints alone never generate precedence",
    })
    json.dump({"summary": seq_out.summary,
               "decisions": [d.__dict__ for d in seq_out.decisions],
               "partial_order": seq_out.partial_order,
               "cycles": seq_out.cycles,
               "elapsed_s": round(t.elapsed, 4)},
              open(os.path.join(OUT, "stage4_sequencing.json"), "w"), indent=1)

    # ---------------- Stage 5: explanation ----------------
    with Timer() as t:
        hyp_by_id = {h.id: h for r in results for h in r.hypotheses}
        expl = explain.explain_output(kg, seq_out, hyp_by_id)
    trace.append({
        "function": "5.6 explanation",
        "actual_input": "sequencing decisions + hypotheses + KG records",
        "processing": "assembly of decisions from recorded hypotheses/assertions/evidence only; refusal on unknown hypothesis ids",
        "actual_output": f"{len(expl['pairs'])} pair explanations",
        "downstream_use": "user-facing output",
        "limitations": "explanations as rich as recorded provenance; sparse evidence yields sparse explanations",
    })
    json.dump(expl, open(os.path.join(OUT, "stage5_explanations.json"), "w"), indent=1)

    json.dump(trace, open(os.path.join(OUT, "stage0_dataflow_trace.json"), "w"), indent=1)
    json.dump({"peak_memory_mib": round(peak_memory_mib(), 1),
               "python": sys.version.split()[0]},
              open(os.path.join(OUT, "runtime_env.json"), "w"), indent=1)

    print(json.dumps({"stage1": stage1["teaches_assertions"],
                      "kg": kg.summary(),
                      "reasoning": reason.summarize(results),
                      "sequencing": seq_out.summary}, indent=1))


if __name__ == "__main__":
    main()
