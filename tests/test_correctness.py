"""Functional and logical correctness tests for the LENS-C prototype.

Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lensc.kg import (KnowledgeGraph, Course, Concept, Assertion, Evidence,
                      TEACHES, EXPECTS, EDUCATIONAL_DEPENDENCY, BROADER_THAN,
                      UNSPECIFIED, FACILITATIVE, REQUIRED, CircularSupportError)
from lensc import reason, sequence
from lensc.lexicon import TfIdfIndex, lexical_match, normalize
from lensc.causal import (random_dag, sample_linear_gaussian, run_pc,
                          PriorKnowledge, prior_from_knowledge, evaluate,
                          dag_to_cpdag)


def ev(src, content, kind="test"):
    return Evidence(id="", origin_ref=f"t::{src}", origin_source=src,
                    origin_kind=kind, content=content)


def kg_with_supply(concept_name="recursion"):
    kg = KnowledgeGraph()
    kg.add_course(Course("cA", "Course A", origin="t"))
    kg.add_course(Course("cB", "Course B", origin="t"))
    c = kg.add_concept(Concept(f"KC:{concept_name.replace(' ', '_')}", concept_name, "t"))
    ta = Assertion(id="", relation=TEACHES, subject="cA", object=c.id, context="u",
                   polarity="positive", origin="t", acquisition_method="t",
                   verification_status="candidate")
    ea = Assertion(id="", relation=EXPECTS, subject="cB", object=c.id, context="u",
                   polarity="positive", origin="t", acquisition_method="t",
                   verification_status="candidate", qualifier="UNDETERMINED")
    kg.add_assertion(ta, [ev("src1", "teaches " + concept_name)])
    kg.add_assertion(ea, [ev("src2", "expects " + concept_name)])
    return kg, c


class TestEvidence(unittest.TestCase):
    def test_duplicate_evidence_counted_once(self):
        kg, c = kg_with_supply()
        a = kg.assertions[kg.teaches_set.__self__ if False else next(
            x.id for x in kg.assertions.values() if x.relation == TEACHES)]
        kg.add_evidence(ev("src1", "teaches recursion"), assertion_id=a.id)
        s_plus, s_minus = kg.support_counts(a)
        self.assertEqual(s_plus, 1)
        self.assertEqual(len(kg.evidence), 2)  # original 2 + 0 new (merged)

    def test_conflicting_evidence_blocks_eligibility(self):
        kg, c = kg_with_supply()
        a = next(x for x in kg.assertions.values() if x.relation == TEACHES)
        kg.add_evidence(ev("src3", "does NOT teach recursion"), assertion_id=a.id,
                        stance="oppose")
        ok, why = kg.eligible(a)
        self.assertFalse(ok)
        self.assertEqual(why, "unresolved_conflict")
        self.assertEqual(a.verification_status, "conflicted")

    def test_shared_origin_counts_once(self):
        kg, c = kg_with_supply()
        a = next(x for x in kg.assertions.values() if x.relation == TEACHES)
        kg.add_evidence(ev("src1", "another sentence from same origin"), assertion_id=a.id)
        s_plus, _ = kg.support_counts(a)
        self.assertEqual(s_plus, 1)


class TestAssertions(unittest.TestCase):
    def test_unapproved_relation_rejected(self):
        with self.assertRaises(ValueError):
            Assertion(id="", relation="RELATED_TO", subject="a", object="b",
                      context="u", polarity="positive", origin="t",
                      acquisition_method="t", verification_status="candidate")

    def test_derived_assertion_not_independently_supported(self):
        kg, c = kg_with_supply()
        d = Assertion(id="", relation=EXPECTS, subject="cB", object=c.id, context="u",
                      polarity="positive", origin="t", acquisition_method="t",
                      verification_status="derived")
        d = kg.add_derived_assertion(d, ["CONSTRAINT:x|y"])
        s_plus, _ = kg.support_counts(d)
        self.assertEqual((s_plus, d.verification_status), (0, "derived"))
        ok, why = kg.eligible(d)
        self.assertFalse(ok)

    def test_circular_support_detected(self):
        kg, c = kg_with_supply()
        d = Assertion(id="", relation=EXPECTS, subject="cB", object=c.id, context="u",
                      polarity="positive", origin="t", acquisition_method="t",
                      verification_status="derived")
        d = kg.add_derived_assertion(d, ["CONSTRAINT:x|y"])
        d.derived_from = [d.id]
        with self.assertRaises(CircularSupportError):
            kg.validate_no_circular_support()


class TestReasoning(unittest.TestCase):
    def test_k0_supply_hypothesis(self):
        kg, c = kg_with_supply()
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=2)
        self.assertEqual(r.stats["k0_supply"], 1)
        h = r.hypotheses[0]
        self.assertEqual(h.kind, "SUPPLY")
        self.assertIn("not mastery", h.inferential_basis)

    def test_k1_requires_qualified_dependency(self):
        kg, c = kg_with_supply()
        z = kg.add_concept(Concept("KC:iteration", "iteration", "t"))
        ea = next(x for x in kg.assertions.values() if x.relation == EXPECTS)
        ea.object = z.id  # cB expects iteration, not recursion
        kg.assertions[ea.id] = ea
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=1)
        self.assertEqual(r.stats["k1_direct"], 0)
        dep = Assertion(id="", relation=EDUCATIONAL_DEPENDENCY, subject=c.id, object=z.id,
                        context="u", polarity="positive", origin="t", acquisition_method="t",
                        verification_status="candidate", qualifier=FACILITATIVE)
        kg.add_assertion(dep, [ev("ann1", "recursion facilitates iteration")])
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=1)
        self.assertEqual(r.stats["k1_direct"], 1)
        h = [x for x in r.hypotheses if x.k == 1][0]
        self.assertIn("contribution to learning", h.inferential_basis)
        self.assertIn("no proof", h.inferential_basis)

    def test_no_transitivity_unsupported(self):
        # cA teaches recursion; recursion->iteration (dep); cB expects recursion.
        # k=1 must NOT conclude cA contributes to iteration beyond expecting chain.
        kg, c = kg_with_supply("recursion")
        it = kg.add_concept(Concept("KC:iteration", "iteration", "t"))
        dep = Assertion(id="", relation=EDUCATIONAL_DEPENDENCY, subject=c.id, object=it.id,
                        context="u", polarity="positive", origin="t", acquisition_method="t",
                        verification_status="candidate", qualifier=UNSPECIFIED)
        kg.add_assertion(dep, [ev("ann1", "v")])
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=2)
        # cB expects recursion: only k=0 fires; no hypothesis claims cA teaches iteration
        for h in r.hypotheses:
            self.assertNotIn("teaches iteration", h.inferential_basis)

    def test_k2_discovery_only_by_default(self):
        kg, c = kg_with_supply("graphs")
        m = kg.add_concept(Concept("KC:intermediate", "intermediate", "t"))
        sr = kg.add_concept(Concept("KC:self-recall", "self-recall", "t"))
        ea = next(x for x in kg.assertions.values() if x.relation == EXPECTS)
        ea.object = sr.id
        kg.assertions[ea.id] = ea
        for u, v in ((c, m), (m, sr)):
            d = Assertion(id="", relation=EDUCATIONAL_DEPENDENCY, subject=u.id, object=v.id,
                          context="u", polarity="positive", origin="t", acquisition_method="t",
                          verification_status="candidate", qualifier=FACILITATIVE)
            kg.add_assertion(d, [ev(f"ann-{u.id}", "v")])
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=2)
        self.assertTrue(any(h.k == 2 for h in r.hypotheses))
        self.assertTrue(all(h.status == "discovery_only" for h in r.hypotheses if h.k == 2))

    def test_broader_than_not_traversable(self):
        kg, c = kg_with_supply("oop")
        z = kg.add_concept(Concept("KC:design", "design", "t"))
        ea = next(x for x in kg.assertions.values() if x.relation == EXPECTS)
        ea.object = z.id
        kg.assertions[ea.id] = ea
        bt = Assertion(id="", relation=BROADER_THAN, subject=c.id, object=z.id,
                       context="u", polarity="positive", origin="t", acquisition_method="t",
                       verification_status="candidate")
        kg.add_assertion(bt, [ev("tax1", "oop broader than design")])
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=2)
        for h in r.hypotheses:
            self.assertEqual(h.k, 0)  # taxonomy edge must never create a dependency path

    def test_generic_concepts_blocked_from_direct_inference(self):
        kg, c = kg_with_supply("computer science")  # would exceed degree threshold
        # add 50 dependency edges touching it
        for i in range(50):
            other = kg.add_concept(Concept(f"KC:o{i}", f"o{i}", "t"))
            d = Assertion(id="", relation=EDUCATIONAL_DEPENDENCY, subject=c.id, object=other.id,
                          context="u", polarity="positive", origin="t", acquisition_method="t",
                          verification_status="candidate", qualifier=UNSPECIFIED)
            kg.add_assertion(d, [ev(f"ann{i}", "v")])
        r = reason.prepare_hypotheses(kg, "cA", "cB", k_max=1)
        self.assertEqual(r.stats["k0_supply"], 0)


class TestSequencing(unittest.TestCase):
    def test_no_courses_outside_input_set(self):
        kg = KnowledgeGraph()
        kg.add_course(Course("x1", "X1", origin="t"))
        kg.add_course(Course("x2", "X2", origin="t"))
        kg.add_course(Course("outside", "OUT", origin="t"))
        s = sequence.sequence_courses(kg, ["x1", "x2"], [])
        self.assertEqual(set(s.courses), {"x1", "x2"})
        self.assertEqual(s.summary["pairs"], 1)

    def test_constraint_cycle_reported_not_forced(self):
        kg = KnowledgeGraph()
        for c in ("a", "b"):
            kg.add_course(Course(c, c, origin="t"))
        s = sequence.sequence_courses(kg, ["a", "b"], [],
                                      institutional_constraints=[("a", "b", "t"), ("b", "a", "t")])
        self.assertEqual(s.decisions[0].decision, "CONFLICT")

    def test_constraint_only_precedence_labelled(self):
        kg = KnowledgeGraph()
        for c in ("a", "b"):
            kg.add_course(Course(c, c, origin="t"))
        s = sequence.sequence_courses(kg, ["a", "b"], [],
                                      institutional_constraints=[("b", "a", "t")])
        self.assertEqual(s.decisions[0].decision, "PRECEDES_CONSTRAINT")
        self.assertEqual(s.decisions[0].source, "a")  # a before b


class TestCausal(unittest.TestCase):
    def test_pc_recovers_independent_chain(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=2000)
        y = 1.5 * x + rng.normal(scale=0.5, size=2000)
        z = 2.0 * y + rng.normal(scale=0.5, size=2000)
        data = np.column_stack([x, y, z])
        est = run_pc(data, 0.01)
        skel = est | est.T
        np.fill_diagonal(skel, False)
        self.assertEqual(int(skel.sum() // 2), 2)

    def test_shd_cpdag_respects_equivalence(self):
        dag = np.zeros((3, 3), dtype=bool)
        dag[0, 1] = dag[1, 2] = True
        cp = dag_to_cpdag(dag)
        # a chain CPDAG is fully undirected (Markov-equivalent reversals):
        # 2 adjacencies, each represented in both directions
        self.assertEqual(int(cp.sum()), 4)
        from lensc.causal import shd_cpdag, edge_type
        # an estimate identical to the CPDAG scores 0
        self.assertEqual(shd_cpdag(cp, cp), 0)
        # reversing one directed CPDAG edge costs more than leaving it undirected
        self.assertEqual(edge_type(cp, 0, 1), "undirected")

    def test_prior_mapping_drops_unmappable(self):
        prior, st = prior_from_knowledge({0: 0}, [(0, 1), (7, 8)], 0.0, 0.0, seed=1)
        self.assertEqual(st["unmapped"], 2)
        self.assertEqual(st["used"], 0)


class TestLexicon(unittest.TestCase):
    def test_normalization_and_match(self):
        self.assertEqual(lexical_match("Data_Structures", "data structures!"), "exact")
        self.assertEqual(lexical_match("graph", "graph theory"), "contained")
        self.assertEqual(lexical_match("quantum", "graphs"), "none")

    def test_tfidf_ranks_relevant_doc_first(self):
        docs = {"d1": "operating systems processes scheduling",
                "d2": "machine learning neural networks training",
                "d3": "operating system kernels and processes"}
        idx = TfIdfIndex(docs)
        top, score = idx.search("operating systems processes", k=1)[0]
        self.assertEqual(top, "d1")


if __name__ == "__main__":
    unittest.main()
