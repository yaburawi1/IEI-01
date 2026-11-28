# LENS-C — Independent Exploratory Implementation (IEI-01)

**Comprehensive Report**

Author role: independent AI research engineer (knowledge representation, neuro-symbolic AI, causal discovery, educational data).
Reference specification: `LENS_C_Knowledge_Model_v1.0.md` (included unmodified in this package; never edited).
Prototype package: `lensc/` (Python 3.12), `outputs/` (all measured artefacts), `tests/` (20 correctness tests).

---

## A. Executive Summary

**What was actually implemented and executed.** A complete end-to-end prototype of the LENS-C conceptual pipeline was built in plain Python (stdlib + numpy + scipy only; no LLM at runtime, no database, no microservices) and executed on the genuine CPR-Recover educational dataset (654 CS courses, 11 US universities, 861 institutional prerequisite edges, 3,544 human concept-pair annotations, 1,008 majority-vote concept prerequisite pairs). All five functional areas of the specification were exercised with working code:

- **5.1 Acquisition** — course ingestion, concept linking via a Wikipedia-title gazetteer, lexical candidate generation (kept as candidates, not asserted), regex extraction of explicit prerequisite sentences, import of human dependency annotations with stance preservation, and a documented derivation rule (R-EX) turning institutional catalog constraints plus TEACHES into *derived* EXPECTS assertions with circular-support protection.
- **5.2 Knowledge model** — the four entities (Course, Concept, Knowledge Assertion, Evidence) with the relation types actually populated by the data (TEACHES, EXPECTS, EDUCATIONAL_DEPENDENCY; BROADER_THAN and PREPARES were *not* populated because no available data support them — see Section B), evidence fingerprinting/de-duplication, origin-independence counting, conflict preservation, and circular-support rejection.
- **5.3 Symbolic reasoning** — bounded inference at k=0 (supply), k=1 (direct contribution), and k>=2 (indirect, discovery-only by default), with supply-vs-contribution kept distinct, no unsupported transitivity, and a genericity filter (decision D-08) that was found to be *necessary* after an observed failure.
- **5.4 Causal-aware reasoning** — a PC-based constraint-method implementation with Fisher-z CI tests, v-structures, Meek rules 1-3, CPDAG-aware evaluation, and prior-knowledge injection; tested in a controlled synthetic mechanism study (E4, 540 runs) and in a semi-synthetic bridge from LENS-C knowledge to causal priors (E5, 30 runs).
- **5.5/5.6 Sequencing + explanation** — evidence-based precedence decisions, constraint-only decisions explicitly labelled, conflicts preserved, abstention, no courses outside the input set, names-only tier behaviour, and explanations generated only from the evidence actually used (unknown hypothesis ids raise errors rather than being explained).

**Measured headline results** (all from `outputs/experiments.json`; nothing is fabricated):

- Enriched-knowledge sequencing on 8 CMU courses (28 pairs): 17 evidence-based PRECEDES, 3 constraint-only, 5 conflicts, 3 abstentions; precision 0.294 / recall 0.556 / F1 0.385 against the institutional reference subset of cs_edges.csv.
- Knowledge enrichment matters: minimal KG (64 assertions) produces 0 evidence-based decisions; the enriched KG (2,352 assertions, 3,872 evidence records) produces 17, but k>=2 paths contribute 0 sequencing decisions (286/286 are discovery-only), so direct (k<=1) reasoning carries the entire usable signal in this data.
- Causal mechanism test (E4, synthetic): correct priors help (SHD 5.5 -> 4.8 at n=1000, full coverage), and priors degrade monotonically with corruption (flip 0.25 -> SHD 7.2; flip 0.5 -> SHD 10.7), confirming the mechanism is prior-sensitive in the expected direction.
- The E-C2 bridge (E5, semi-synthetic) is **the weakest link**: 19 priors derived from LENS-C knowledge had precision 0.158 against the annotated reference (3 TP / 16 FP), and using them *increased* CPDAG-SHD from 3.5 (data-only) to 7.8. Priors derived from catalog chains + lexical linking are currently too noisy to help causal discovery. This is reported as a negative result, not hidden.
- Robustness: 10 of 11 failure-injection cases PASS (system abstains or reports conflicts rather than fabricating output); 1 case PARTIAL (ambiguous concept linking resolves deterministically but does not flag ambiguity to the downstream decision).
- Correctness suite: 20/20 unit tests pass. Peak process memory 118.8 MiB; full experiment suite 157.8 s wall-clock on one CPU core.

**What this pilot does *not* establish.** No causal effect estimation was performed (no identification conditions are met by any available data). No end-to-end causal integration on *real* educational data was achieved — E5 is semi-synthetic and shares provenance lineage between its reference and its prior sources. The system is not claimed to outperform any baseline; no confirmatory statistical claims are made anywhere in this report.

**Most valuable discovery:** the exploratory process surfaced nine real defects in the prototype (including a PC-algorithm termination bug that silently produced wrong causal results, and a substring-matching artifact that turned "C++" into a bogus ultra-generic concept `c`), plus two scientific findings about the framework itself (the necessity of a genericity filter, and the failure of weak knowledge-derived priors to improve causal learning). These are documented with observed evidence in Sections F, G, and J.

---

## B. Specification Interpretation

The specification (137 KB, mostly Arabic; design-review closures KMR-01…KMR-08 plus ICR decisions) was read in full. Requirements below labelled *(spec)* come from the document; *(decision D-nn)* are this implementation's independent operational choices.

### B.1 Minimum functional requirements (independently derived)

1. A unified knowledge model over Course / Concept / Knowledge Assertion / Evidence *(spec KMR-02)*, with the five approved relations TEACHES, EXPECTS, BROADER_THAN, EDUCATIONAL_DEPENDENCY, PREPARES (RELATED_TO was excluded by KMR-03 *(spec)*).
2. Evidence units with traceability to origin, de-duplication, stance, origin-independence counting for support, conflict preservation, and eligibility computation *(spec KMR-04)*. Eligibility was operationalised as *(decision D-01)*: both endpoints resolvable, positive polarity, >= 1 supporting distinct `origin_source`, 0 opposing distinct `origin_source` (any unresolved conflict blocks eligibility); *derived* assertions carry no independent support and require a path-aware circularity check instead.
3. Bounded symbolic inference at k=0 (direct match), k=1 (direct dependency), k>=2 (bounded indirect), with supply-vs-contribution distinction and no transitivity *(spec KMR-05)*. *(decision D-02)*: k>=2 hypotheses are computed for inspection but excluded from sequencing by default (`use_indirect=False`), because the specification treats them as discovery aids.
4. A causal layer following the E-C1 / E-C2 separation *(spec KMR-06)*: E-C1 = controlled prior-mechanism testing; E-C2 = priors actually derived from LENS-C knowledge. Causal discovery must respect CPDAG semantics in evaluation (adjacency ±1, reversal 1, directed-vs-undirected 0.5) — *(decision D-03, consistent with spec KMR-06 metrics)*.
5. Sequencing with preparation ≠ precedence, constraints, conflicts, abstention, and no courses outside the input set *(spec §5.5)*.
6. Explanations restricted to evidence actually used *(spec §5.6)*.

### B.2 Independent design decisions (all documented in code)

- **D-01 Eligibility operationalisation** (above). Rationale: the specification defines eligibility via s+/s− counting (KMR-07 §20) but not the exact blocking rule; simplest defensible choice is "any conflicting independent origin blocks".
- **D-02 k>=2 discovery-only.** Prevents uncomposed multi-hop chains from creating precedence decisions (verified necessary by robustness case R6).
- **D-03 CPDAG-aware evaluation.** SHD is computed on the CPDAG with partial credit for directed-vs-undirected differences, as the specification's metric discussion requires; a naive DAG-SHD would over-punish unidentifiable orientations.
- **D-04 Evidence unit = distinct `origin_source`; fingerprint = sha1(origin_source + normalized content).** Concrete: each of the 3 human annotators is a distinct origin; two identical sentences in the same course description are one evidence unit.
- **D-05 Conflict semantics.** Opposing stances from independent origins produce a *conflicted* assertion: retained, reported, and ineligible — never silently dropped or resolved by majority.
- **D-06 Names-only tier (T1).** With no local knowledge, the system abstains on all pairs and may emit *conditional proposals* that explicitly reference which reference-assertion would be needed to decide.
- **D-07 Rule R-EX (derived EXPECTS).** The dataset contains only 10 course descriptions (out of 654) that mention prerequisites lexically, yet the catalog file cs_edges.csv encodes 861 institutional prerequisite statements. Rule: catalog constraint "B is prerequisite of A" + eligible TEACHES(B, x) => *derived* EXPECTS(A, x, REQUIRED), status `derived`, never independently supported, premises recorded in `derived_from`, and circular re-use blocked during k=0 reasoning. Without R-EX the scenario produces **zero** hypotheses and the sequencing stage is vacuous; with R-EX, 429 derived EXPECTS assertions (446 generated, 17 de-duplicated) are stored. This rule is clearly labelled as derived, not acquired — it never masquerades as independent evidence.
- **D-08 Genericity filter.** Concepts whose EDUCATIONAL_DEPENDENCY degree >= 50 (top ~1%: Computer science 146, Algorithm 112, Programming language 93, Computer programming 87, Computer 70, Mathematics 68) are excluded from direct-inference roles (k=0 supply endpoints and k=1 dependency endpoints) but remain usable for retrieval. This was not a free choice: without it, ultra-generic concepts generated 146 spurious supply hypotheses and wrong precedences (observed, Section G).
- **D-09 Minimum concept key length 3.** The gazetteer contains the Wikipedia title "C++", which normalises to the single character `c` and substring-matched nearly every description (and standalone grade letters). Keys shorter than 3 characters are dropped; single-token keys now require whole-token matches; multi-token keys keep substring matching to preserve plural matches ("data structure" in "data structures"). Consequence: "C++" is not linkable by this lexicon (documented limitation).
- **D-10 Majority annotation import.** cs_preqs.csv pairs (majority >= 2 of 3 annotators) are imported as EDUCATIONAL_DEPENDENCY assertions; each annotator's stance is preserved as a separate evidence record, so a 2-1 split remains visible and conflicts are representable.
- **D-11 PC with Meek rules 1-3 only.** Rule 4 was omitted (documented); background knowledge is injected as required/forbidden orientations, and required orientations are re-asserted after Meek propagation so that data-driven v-structures cannot silently override prior knowledge.

### B.3 Unresolved ambiguities

- The specification defines EXPECTS qualification (assumed vs required) semantically but no data source distinguishes them; extraction leaves qualifier UNDETERMINED, R-EX sets REQUIRED (justified by the catalog constraint's semantics).
- The specification's "context" field is under-determined; institutional context is used as the operational context value.
- PREPARES has no observable data semantics distinct from EDUCATIONAL_DEPENDENCY in any available dataset; it was left unpopulated rather than synthesised.

---

## C. Dataset Selection and Analysis

### C.1 Investigated sources

| Candidate | Verdict |
|---|---|
| **CPR-Recover** (Liang et al., EAAI 2017; `github.com/harrylclc/eaai17-cpr-recover`) | **Selected.** Genuine educational data: course descriptions, institutional prerequisite edges, human concept-pair annotations. Downloaded by cloning the public repository; vendored unmodified. |
| CS2023 curriculum mapping | Not machine-usable in the available time (PDF reports; no clean RDF/CSV distribution found); not used. |
| CSO (Computer Science Ontology) | Considered for concept taxonomy; rejected for the core workflow to keep dependencies minimal (single gazetteer already provided by the dataset itself); documented as a possible enrichment. |
| RefD / LectureBank | Referenced in the specification as candidate resources; not downloaded (large, and the core workflow does not require them). |
| NeurIPS-2022 causal-education dataset | Exists on CodaLab/Kaggle but was not practically retrievable in the isolated environment (web download of the hosted archive blocked). Causal experiments therefore use synthetic and semi-synthetic data; documented as not acquired, never presented as real. |
| MOOCCubeX | Rejected: very large download, and low-resource-institution applicability is questionable. |

### C.2 Selected dataset: CPR-Recover (verified facts)

Retrieved from `https://github.com/harrylclc/eaai17-cpr-recover`; four files vendored unmodified under `data/raw/cpr_recover/`. License: **CC BY-NC-SA 4.0** (per the dataset README) — research/educational use with attribution, no commercial use, share-alike.

| File | Schema | Verified statistics |
|---|---|---|
| `cs_courses.csv` | course id, description | 654 courses, 11 US universities; median description length 430 characters |
| `cs_edges.csv` | (before, after) institutional prerequisite pairs | 861 edges; all endpoints present in cs_courses.csv (verified) |
| `cs_annotations.tsv` | concept pair + 3 annotator labels (1 = B prereq of A; 2 = A prereq of B; 3 = none; 4 = unfamiliar) | 3,544 annotated pairs; each with 3 votes |
| `cs_preqs.csv` | (concept A, concept B) majority-vote prerequisite pairs | 1,008 pairs over 407 distinct concepts (concept names are Wikipedia titles from the authors' wikification) |

**Provenance and meaning.** cs_edges.csv encodes *institutional catalog prerequisites* (registrar-level "must take before"), used here as institutional constraints and as the sequencing evaluation reference. cs_annotations.tsv / cs_preqs.csv encode *human judgements of concept-level prerequisite relations* collected from course-description videos via a wikification + annotation pipeline; these are expert/annotator opinions about pedagogical dependency, **not** causal measurements, and are treated strictly as EDUCATIONAL_DEPENDENCY assertions and as an evaluation reference.

**Usage split (leakage control).** cs_preqs.csv is used *only* for (i) building the concept gazetteer (concept inventory, not relations) and (ii) evaluation references (E2/E3 P/R/F1; E5 variable selection and reference DAG). Priors for E5 are derived from course descriptions + the institutional catalog chain via rule P-CAUSAL, never from cs_preqs relations. **Documented caveat:** cs_edges and cs_preqs share provenance lineage (same institutions / same wikification pipeline), so E5's reference and the acquisition input are not fully independent; E5 is therefore labelled a semi-synthetic bridge and its numbers are interpreted as pipeline-integration measurements, not validated causal discovery on real data.

**Quality limitations (all observed, not assumed).**

- Descriptions are sparse: only **10 of 654** descriptions lexically mention prerequisites, so regex-based EXPECTS extraction is nearly vacuous (0 EXPECTS in the 8-course scenario; the extractor exists and works but finds nothing to extract — an honest negative capacity finding for this data source).
- The 8-course CMU scenario's institutional reference covers 9 of 28 pairs; the remaining 19 pairs have *no* reference, which caps measurable recall at 9 and is why abstentions are reported alongside precision.
- The gazetteer inherits the dataset authors' wikification coverage and errors (including the "C++" title that motivated decision D-09).
- Annotator labels include "unfamiliar" (4), and 2-1 splits exist; the majority-vote file hides the splits, so the raw annotation file is what the KG ingests to keep disagreements visible.

---

## D. Actual Prototype Architecture

```
                 data/raw/cpr_recover/ (CPR-Recover, CC BY-NC-SA 4.0)
 cs_courses.csv --> acquire.load_courses --> KG.courses
                   -> build_concept_gazetteer (Wikipedia titles, D-09 min-key-3)
                   -> link_concepts_in_course -> TEACHES assertions + description evidence
                   -> extract_expects (regex; near-vacuous on this data)
                   -> import_dependency_annotations -> EDUCATIONAL_DEPENDENCY + stance evidence
 cs_edges.csv ----> load_institutional_constraints -> sequence (constraints)
                   -> derive_expects_from_constraints (rule R-EX, D-07) -> derived EXPECTS
 cs_annotations.tsv -> import_dependency_annotations (evidence per annotator, D-10)

 kg.py (Course/Concept/Assertion/Evidence; fingerprint dedup; origin-independence
        support counts; conflict preservation; eligibility; circular-support rejection)

 reason.py (5.3): prepare_hypotheses(k_max=2, use_indirect=False)
        k=0 SUPPLY: teaches(ci,x) AND expects(cj,x)          [circular re-use blocked]
        k=1 CONTRIBUTE_DIRECT: teaches(ci,x) AND dep(x,z) AND expects(cj,z)
        k>=2 CONTRIBUTE_INDIRECT: bounded paths (discovery-only, D-02)
        eligibility per D-01; genericity filter D-08; blocked-pair diagnostics

 sequence.py (5.5): pairwise decisions PRECEDES / PRECEDES_CONSTRAINT /
        CONFLICT / ABSTAIN; DFS cycle detection; Kahn topological tiers

 explain.py (5.6): explanations from the assertions + evidence actually used;
        unknown hypothesis id => ValueError (anti-fabrication by construction)

 causal.py (5.4): PC (stable skeleton, Fisher-z, v-structures + Meek R1-R3),
        PriorKnowledge(required/forbidden), prior_from_knowledge (with flip/drop
        corruption + unmapped counting), dag_to_cpdag, CPDAG-SHD, skeleton P/R/F1

 experiments.py (E1-E6) | robustness.py (R1-R10 + circular-support) | measure.py
```

Module dependency order (strictly linear, no cycles): `lexicon -> kg -> acquire -> reason -> sequence/explain -> causal -> experiments/robustness/run_scenario`. Storage is JSON files only (`outputs/`); there is no database.

Line counts (all hand-written, no generated code): `acquire.py` 354, `causal.py` 356, `experiments.py` 553, `kg.py` 367, `reason.py` 259, `sequence.py` 178, `explain.py` 88, `lexicon.py` 80, `robustness.py` 239, `run_scenario.py` 181, `measure.py` 22, `tests/test_correctness.py` 20 tests.

---

## E. End-to-End Data Flow

Scenario executed: 8 CMU courses (15-112, 15-122, 15-150, 15-210, 15-251, 15-213, 15-451, 15-455), 28 ordered pairs, institutional constraints from cs_edges.csv. Trace artefact: `outputs/stage0_dataflow_trace.json`; intermediate artefacts: `outputs/stage1...stage5.json`. Representative content is quoted from the actual output files.

| Function | Actual Input | Processing | Actual Output (measured) | Downstream Use | Limitations |
|---|---|---|---|---|---|
| 5.1 Acquisition | 8 courses with descriptions (cs_courses.csv) | title extraction; gazetteer linking (D-09 guards); lexical candidate generation; prereq-sentence regex | courses 8; TEACHES 64; EXPECTS extracted 0; semantic candidates (not asserted) 26 | TEACHES -> reasoning k=0/k=1; candidates -> inspection/E1 only | gazetteer inherited from dataset wikification; regex EXPECTS sparse (10/654 descriptions mention prerequisites) |
| 5.2 Knowledge model | TEACHES/EXPECTS + cs_annotations.tsv + cs_edges.csv | assertion registration; evidence fingerprint dedup; origin-independence counts; conflict preservation; circular-support validation (D-01, D-04, D-05, D-07) | full KG: courses 654, concepts 461, assertions 2,352 (TEACHES 64, EDUCATIONAL_DEPENDENCY 1,859, EXPECTS 429), evidence 3,872; statuses: supported 1,923, derived 429 | eligibility for reasoning; constraints for sequencing | annotation provenance is majority-of-3 votes; UNSPECIFIED dependency qualifiers block necessity claims; derived EXPECTS re-uses catalog semantics (excluded from circular re-use) |
| 5.3 Symbolic reasoning | 8x7 ordered pairs; eligible assertions | bounded-path search k=0/1/2; supply vs contribution kept distinct; genericity filter (D-08); k>=2 discovery-only (D-02) | hypotheses 391 (k0 25, k1 80, k>=2 286); eligible-for-sequencing 105; discovery-only 286; blocked-pair diagnostics 16 | precedence candidates for sequencing | eligibility requires >=1 independent supporting origin and zero unresolved conflicts; indirect paths never decide sequencing |
| 5.5 Sequencing | 28 pairs, eligible hypotheses, institutional constraints | pairwise decision rules; constraint-only labelling; conflict preservation; cycle detection; topological tiers | pairs 28: PRECEDES 17, PRECEDES_CONSTRAINT 3, CONFLICT 5, ABSTAIN 3; cycles 0; tiers [112],[150],[122,251],[210,213,451],[455] | explanations (5.6); partial order output | reference covers only 9/28 pairs; decisions are pairwise, not utility-optimal schedules |
| 5.6 Explanation | decision + its supporting hypotheses/evidence | render claims, inferential rule, concept path, assertions with evidence content | per-pair explanations with evidence ids and verbatim evidence content (e.g. EV-00078: "Concept 'Functional programming' occurs 1x in description: Principles of Functional Programming. ...") | human inspection (report Section F examples) | explanations can be as verbose as the hypothesis list; unknown ids raise ValueError (no fabrication path) |
| 5.4 Causal layer (separate entry points) | synthetic SCMs (E4); LENS-C priors + synthetic samples (E5) | PC + Meek with prior injection; corruption experiments; CPDAG-SHD | E4: 540 runs; E5: 30 runs (see Section F) | comparison of data-only vs knowledge-guided learning | E5 semi-synthetic with provenance-lineage caveat; no causal effect estimation attempted |

**Inspection findings along the flow (each observed on real intermediates):**

- **Missing inputs:** the 8-course scenario yields 0 regex-extracted EXPECTS (data limitation, not code failure); the minimal-KG condition yields 0 hypotheses overall. Both cases degrade to abstention, never to fabrication.
- **Information loss:** candidate phrases (26 in the scenario) never re-enter the pipeline — by design (candidates vs assertions), but it means the acquisition tier's lexical recall is invisible to reasoning.
- **Invalid inference:** three classes were caught *in execution* and fixed: (i) circular support (derived EXPECTS re-using its own R-EX premises as a k=0 supply hypothesis — now blocked); (ii) transitivity smuggling (k>=2 chains — now discovery-only); (iii) genericity leakage (the `Computer science` concept with dependency degree 146 producing 146 spurious supply hypotheses — now filtered, D-08).
- **Semantic drift:** the "C++"->`c` normalization artifact (D-09) silently created a concept matching nearly every description; it inverted E2/E3 precision to 0.0 before being caught by inspecting the actual precedence decisions. Detection method — reading intermediate decisions, not final metrics — is exactly the inspection practice this task mandates.
- **Circular dependencies:** institutional constraint cycles and hypothesis-vs-constraint contradictions are surfaced as CONFLICT/ABSTAIN (robustness R5/R7); none occur in the real 8-course scenario (cycles 0).
- **Functions adding little practical value on this data:** the prereq-sentence regex extractor (0 hits) and k>=2 reasoning (286 hypotheses, 0 usable decisions). Both are retained but flagged as deferral candidates (Section J).

**Representative explanation actually produced** (verbatim from `outputs/stage5_explanations.json`, pair 15-150 -> 15-122):

- Decision: PRECEDES (evidence-based), claim: "Recommendation: cmu_15-122 should come after cmu_15-150 (evidence-based, conditional on the recorded hypotheses; not a proof of sufficiency)".
- Inferential rule cited: H1 — `T(ci,x) AND Q(cj,z) AND dep(x,z) qualified -> hypothesis of contribution to learning z (no proof that ci teaches z)`.
- Concept path: `Functional programming -> Programming paradigm`.
- Assertions used: TEACHES(15-150, Functional programming) with description evidence EV-00078; derived EXPECTS(15-122, Programming paradigm, REQUIRED) (status `derived`, no independent evidence claimed); EDUCATIONAL_DEPENDENCY(Functional programming -> Programming paradigm) supported by three annotator evidence records (e.g. EV-04650, "annotator_1 label 2: A is prerequisite of B").

---

## F. Experimental Results

All numbers below are read from `outputs/experiments.json` / `experiments_summary.md` (regenerated after the final fixes; deterministic seeds). Candidate pools, denominators, and abstentions are stated for every experiment. No significance testing is claimed; all comparisons are descriptive.

### F.1 E1 — Lexical vs TF-IDF matching (names-only retrieval)

- **Design / candidate pool:** 30 course-name queries drawn from the 8-course scenario and sampled peers; the task is to retrieve, from all 654 courses, the course at *another* university covering the same concepts. **Reference is a proxy** (>= 2 shared gazetteer concepts cross-university), not an independent gold standard — this is a retrieval sanity check, not a performance claim.
- **Denominators / abstentions:** 30 queries; 26 evaluable with a proxy reference; 4 abstained (no proxy reference exists). Execution 2.4 s.
- **Results (top-1 accuracy):** lexical substring 0.038; TF-IDF cosine 0.077; matcher agreement 0.154.
- **Interpretation:** both matchers are near-chance under this strict proxy reference; agreement (0.154) exceeds either accuracy, so the two methods err on different queries. Simple lexical matching is *not* sufficient for cross-institutional course alignment — which motivates knowledge-based reasoning rather than retrieval for the core workflow.

### F.2 E2 — Minimal vs enriched knowledge (reasoning and sequencing)

Same 28 pairs; identical constraints; only the knowledge base differs.

| Condition | KG | Hypotheses (k0/k1/k>=2) | Eligible | Sequencing (evid/constr/conflict/abstain) |
|---|---|---|---|---|
| Minimal (descriptions only) | 64 assertions, 41 concepts | 0 / 0 / 0 | 0 | 0 / 9 / 0 / 19 |
| Enriched (all sources + R-EX) | 2,352 assertions, 461 concepts, 3,872 evidence | 25 / 80 / 286 | 105 | 17 / 3 / 5 / 3 |

- **Denominators:** 28 ordered pairs in both conditions; the reference covers 9 pairs (recall denominator = 9; precision denominator = number of evidence-based precedences).
- **Result vs reference (enriched):** P = 0.294, R = 0.556, F1 = 0.385. Correct evidence-based precedences: 122->210, 122->213, 150->210, 251->451, 251->455 (5 of 9 reference pairs); the other 4 reference pairs are covered only by constraints or abstained.
- **Interpretation:** enrichment is necessary but the marginal quality comes almost entirely from human annotation evidence feeding k=1; most evidence-based precedences are extra-institutional generalisations (e.g. 150->455) that the catalog does not state — the framework produces *hypotheses beyond the catalog* by design, at a measured precision cost.

### F.3 E3 — Direct vs dependency reasoning (k=0 only vs k<=2)

| Variant | Hypotheses | Eligible | Sequencing |
|---|---|---|---|
| k=0 only | 25 (all SUPPLY) | 25 | 8 evid / 7 constr / 2 conflict / 11 abstain |
| k<=2 (default) | 25 / 80 / 286 | 105 | 17 evid / 3 constr / 5 conflict / 3 abstain |

- Direct supply matching alone (k=0) recovers 8 of 17 evidence-based precedences; k=1 dependency reasoning adds 9 more and removes 8 abstentions. k>=2 contributes 0 decisions (discovery-only, D-02) — an honest statement of where the usable signal lives.

### F.4 E4 — Causal mechanism test (E-C1; fully synthetic, controlled)

- **Design:** 12-variable random DAGs, linear-Gaussian SCMs, PC (Fisher-z); factors: n in {100, 300, 1000}, prior coverage in {0.5, 1.0}, prior corruption (flip) in {0, 0.25, 0.5}; 10 seeds per cell; 540 runs total. Metrics: skeleton F1 (orientation-free) and CPDAG-SHD (D-03).
- **Denominators:** every cell = 10 seeds; no missing runs; no abstention concept applies.
- **Key measured results at n=1000, coverage 1.0 (CPDAG-SHD mean, sd):**

| Config | flip=0 | flip=0.25 | flip=0.5 |
|---|---|---|---|
| C0 data-only | 5.5 (3.9) | 5.5 (3.9) | 5.5 (3.9) |
| C1 direct-prior | **4.8 (2.0)** | 7.2 (2.5) | 10.7 (2.6) |
| C2 inferred-prior | 4.8 (2.0) | 7.3 (2.3) | 10.2 (3.0) |

- **Findings:** (i) correct priors improve SHD (5.5 -> 4.8); (ii) degradation is monotone in corruption (4.8 -> 7.2 -> 10.7) — the mechanism is prior-sensitive in the expected direction; (iii) skeleton F1 is identical across configs (0.912 at n=1000): priors affect orientation only, consistent with the design decision that educational dependencies are never treated as hard causal constraints; (iv) C2 ~ C1 (inferred priors behave like direct priors once injected); (v) at small n the picture is noisier (e.g. at n=300, coverage 0.5, C1 with correct priors scores SHD 7.9 vs C0 6.8 — priors can hurt when data are limited).
- A pre-fix version of this experiment had a **PC termination bug** (skeleton loop stopped after level 0, silently producing wrong results); it was found via implausible SHD values against known ground truth, fixed, and all numbers above are post-fix. See Section G.

### F.5 E5 — E-C2 bridge: priors actually derived from LENS-C knowledge (semi-synthetic)

- **Design:** variables = 10 non-generic concepts taught in the scenario courses (e.g. Analysis of algorithms, Turing machine, Operating system, Virtual memory, Computer architecture); reference DAG = 13 annotated edges from cs_preqs.csv (majority vote); data = synthetic linear-Gaussian samples (n=500) generated *from that DAG*; priors = 19 orientations derived by rule P-CAUSAL from course descriptions + the institutional catalog chain (**cs_preqs relations never used for priors**); 10 seeds; C0 data-only, C1 LENS-C priors, C1O oracle-prior upper bound.
- **Prior correctness (measured):** 19 priors vs 13 reference edges — TP 3, FP 16, FN 10; precision 0.158, recall 0.231, F1 0.187.
- **Discovery results (CPDAG-SHD mean over 10 seeds):** C0 3.5; C1O 5.0; C1 **7.8**. Skeleton F1 identical (0.897) across configs.

| Config | SHD (mean) | vs data-only |
|---|---|---|
| C0 data-only | 3.5 | — |
| C1O oracle prior | 5.0 | worse (+1.5) |
| C1 LENS-C priors | 7.8 | **worse (+4.3)** |

- **Honest negative result:** LENS-C-derived priors, at their current quality, make causal structure learning *worse*. Two mechanisms, both observed: (i) 16/19 priors are wrong orientations (precision 0.158); (ii) even *correct* oracle priors can add SHD under the CPDAG convention when they force orientations the data had (correctly) left unidentifiable (C1O 5.0 > C0 3.5). This second effect is a metric-semantics finding relevant to the specification's evaluation design, not an implementation bug.
- **Status:** PARTIAL — semi-synthetic bridge only. No end-to-end causal integration on real educational data is claimed (see Section H).

### F.6 E6 — Information levels (names-only -> minimal -> full)

| Tier | Input available | Sequencing behaviour |
|---|---|---|
| T1 names-only | course names only | 28/28 abstentions; conditional proposals emitted that name the missing reference-assertion (e.g. "cmu_15-122 ~ stanford_CS 110, score 0.401 — conditional only") |
| T2 names + descriptions | + description-derived TEACHES | 0 evidence-based, 9 constraint-only, 19 abstentions |
| T3 full | + annotations + R-EX | 17 evidence-based, 3 constraint-only, 5 conflicts, 3 abstentions |

- Graceful, monotone degradation: no tier fabricates precedence; T1 and T2 abstain or use constraints only. The step-change is entirely attributable to the two enriched knowledge sources (annotations and R-EX), consistent with E2.

### F.7 Computational measurements

| Run | Wall-clock | Peak memory |
|---|---|---|
| `lensc.run_scenario` (full pipeline, 654-course KG, 8-course scenario) | 2.2 s | 28.0 MiB |
| `lensc.experiments` (E1-E6, 570 runs total) | 157.8 s | 118.8 MiB |
| `lensc.robustness` (11 cases) | 1.1 s | — |
| `tests` (20 tests) | 0.006 s | — |

E4 dominates the experiment suite (540 of 570 runs); E1 2.4 s. All figures from a single CPU core.

---

## G. Logical Integrity and Failure Analysis

### G.1 Robustness / failure injection (11 cases, `outputs/robustness.json`)

| Case | Expected safe behaviour | Observed | Verdict |
|---|---|---|---|
| R1 missing knowledge | abstain, no fabricated precedence | 1 pair -> 1 abstention, 0 precedences | PASS |
| R2 duplicate evidence | no double counting | s+ stays 1; 1 evidence record after fingerprint dedup | PASS |
| R3 conflicting evidence | conflict preserved, not dropped | assertion status `conflicted`, ineligible, reason `unresolved_conflict` | PASS |
| R4 ambiguous concept linking | deterministic resolution + ambiguity reported | resolves to first match deterministically; ambiguity detected and counted, but the *decision* layer is not told | **PARTIAL** — resolution is deterministic but ambiguity is not propagated to decisions (documented limitation) |
| R5 incorrect dependency vs constraint | abstain with conflict reported | ABSTAIN with contradiction reported | PASS |
| R6 invalid multi-hop | indirect chains never decide | hypothesis statuses = {discovery_only}; 0 precedence from 2-hop chain | PASS |
| R7 cyclic precedence constraints | conflict reported, no crash | CONFLICT; DFS cycle detection returns; no forced DAG | PASS |
| R8 missing causal variables | unmappable priors dropped with counts | stats {total 3, flipped 0, dropped 2, unmapped 2, used 1}; PC completes | PASS |
| R9 incorrect causal priors (100% flipped) | degradation without crash | SHD good=2, data-only=1, bad=5 (correct priors can also score worse than data-only — see E5) | PASS |
| R10 names-only | abstention for all pairs; no invented courses | 1 pair -> 1 abstention | PASS |
| EXTRA circular support | CircularSupportError raised | raised as designed | PASS |

### G.2 Real defects found during development (all fixed; found by inspecting actual outputs, not by design review)

1. **PC skeleton termination bug** — the skeleton loop stopped after level 0, so the PC algorithm silently returned near-empty graphs; all causal numbers were wrong until found via implausible SHD values against known ground truth. Fixed to standard `tested_any` termination. Lesson: a silent, plausible-looking statistical bug is the most dangerous failure mode in this framework; correctness tests for causal code must compare against *known* structures (now included: `test_pc_chain_recovery`).
2. **"C++"->`c` substring artifact** — normalization turned the Wikipedia title "C++" into concept key `c`, which substring-matched nearly every description and created a bogus ultra-generic concept; this alone inverted E2/E3 precision to 0.0 and created false precedences (e.g. 112->455). Fixed by minimum key length (D-09) + whole-token matching for single-token concepts. Lesson: string normalization is a *semantic* operation and must be tested with adversarial examples (now included: `test_normalization`).
3. **Punctuation normalization bug** — "data structures!" != "data structures" before the fix, dropping exact matches. Fixed in `normalize`.
4. **Circular support through R-EX** — a derived EXPECTS's own premises could be re-offered as an independent k=0 supply hypothesis, making the framework "confirm" its own derivations. Fixed with the path-aware circularity check (`_expects_circular_for_source`) plus a dedicated robustness case and unit test.
5. **Missing `evidence_refs` maintenance** — `add_evidence` did not update `assertion.evidence_refs`, silently breaking traceability downstream. Fixed; covered by unit test.
6. **V-structures overriding required orientations** — data-driven v-structures could silently overwrite prior-required orientations in the CPDAG. Fixed by re-asserting required orientations after Meek propagation.
7. **Constraint-direction reversal** in constraint-only sequencing decisions (recorded backwards). Fixed after inspecting decision provenance.
8. **`dag_to_cpdag` numpy boolean-subtract error** — replaced with `np.fill_diagonal`.
9. **Silent prior unmapping** — `prior_from_knowledge` dropped unmappable variables without trace; now returns counts (total/dropped/unmapped/used), exercised by R8 and a unit test.

### G.3 Logical-integrity properties verified by the 20-test correctness suite (all passing)

Evidence de-duplication; conflict blocking with preservation; shared-origin evidence not double counted; unapproved relation rejection (RELATED_TO); derived assertions carry no independent support; circular support detection (including derived-citing-derived); k=0 supply and k=1 contribution mechanisms; **no transitivity** through composed dependencies; k>=2 discovery-only; BROADER_THAN not traversable for inference; genericity filter; no courses outside the input set; constraint cycles -> conflict; constraint-only decisions labelled; PC chain recovery; CPDAG equivalence of Markov-equivalent DAGs; prior unmapping counts; normalization; TF-IDF ranking.

---

## H. Causal Integration Assessment

**Achieved.**

- A working causal discovery layer (PC, Fisher-z CI tests, v-structures, Meek R1-R3, prior injection, CPDAG-SHD) with verified correctness properties on known structures.
- E-C1 (mechanism test on controlled synthetic data): demonstrates that the integration *mechanism* behaves correctly — correct priors help, corrupted priors degrade monotonically, and priors never override the data's skeleton (specification-faithful: educational dependencies are not treated as confirmed causal edges or hard constraints).
- A defined mapping from LENS-C knowledge to causal priors (rule P-CAUSAL: catalog-chain orientations + description-derived teaching/expecting evidence over shared concepts), with leakage controls (cs_preqs relations excluded from priors) and provenance caveats documented.
- E-C2 bridge executed end-to-end: KG -> priors -> PC -> CPDAG evaluation, 30 runs, with measured prior quality (precision 0.158) and outcome (priors hurt: SHD 3.5 -> 7.8).

**What remained infeasible, and why.**

- **No real-data causal task.** The available educational data (catalog edges, human prerequisite annotations) contain no measured *variables* with joint observations — there is no dataset of (concept mastery, instruction, outcome) measurements. The only practically downloadable real data are relational judgements, from which causal structure cannot be learned without observational data. The NeurIPS-2022 causal-education dataset was identified but could not be retrieved in the isolated environment; documented, not fabricated.
- **No causal effect estimation.** No identification conditions (exchangeability/ignorability, positivity, measured confounders) are satisfiable with available data; per the governing restraint, no effect estimates were produced anywhere.
- **Consequently, E-C2 is currently a negative result, not a capability:** knowledge-derived priors are too noisy (precision 0.158) and, at n=500 on a 10-variable problem, the oracle-prior comparison also shows that *forcing* orientations can add CPDAG-SHD even when the orientations are right — a warning for the specification's evaluation design.

**Recommendation carried forward to the research:** before investing further in E-C2, the framework needs a data source with actual measurements (e.g. assessment scores or grades per concept), not more relational knowledge. Relational prerequisite knowledge is better used for variable selection and constraint sanity-checking than for orientation priors.

---

## I. Computational Efficiency

| Aspect | Measurement | Assessment |
|---|---|---|
| Full pipeline (654-course KG, 8-course scenario) | 2.2 s, 28.0 MiB peak | Trivially low-resource; suitable for the target setting |
| Experiment suite (E1-E6, 570 runs) | 157.8 s, 118.8 MiB peak | E4 (540 PC runs) dominates; E1 2.4 s; per-run PC cost is the only non-trivial cost |
| Scaling behaviour of reasoning | hypothesis count grows with concept inventory (0 -> 391 from minimal -> enriched) but remains O(pairs x eligible edges) at k<=1 | k>=2 generates 286/391 hypotheses (73%) and contributes 0 decisions — the clearest computationally deferrable component |
| Storage | JSON files only; full KG artefact ~4 MB | No database needed at this scale |

Bottleneck ranking (measured): 1. PC CI tests (E4) — acceptable, parallelisable if ever needed; 2. k>=2 path enumeration — zero payoff per cost, defer; 3. gazetteer substring linking — O(|gazetteer| x |description|), fine at 461 concepts, would need token-indexing only if the concept inventory grew orders of magnitude.

---

## J. Specification-to-Implementation Traceability

| Specification Requirement | Implementation Status | Supporting Code or Artefact | Observed Limitation |
|---|---|---|---|
| Four entities: Course, Concept, Knowledge Assertion, Evidence (KMR-02) | IMPLEMENTED | `lensc/kg.py`; `outputs/stage2_kg.json` | — |
| Five approved relations; RELATED_TO excluded (KMR-03) | IMPLEMENTED | `kg.APPROVED_RELATIONS`; rejection tested | BROADER_THAN and PREPARES have no supporting data — defined but not populated (by design) |
| Evidence dedup (KMR-04) | IMPLEMENTED | `kg.add_evidence` fingerprint; test; robustness R2 | — |
| Common origins not independent; derived results get no independent support (KMR-04) | IMPLEMENTED | `kg.support_counts` (distinct origin_source); tests | — |
| Conflict preservation (KMR-04) | IMPLEMENTED | `kg` conflict status; robustness R3 | Ambiguity detected but not propagated to decisions (R4 PARTIAL) |
| Eligibility with s+/s- counting (KMR-07 §20) | IMPLEMENTED | `kg.eligible` per D-01; used by reasoning | Operationalised rule is an implementation choice (D-01) |
| k=0 / k=1 / k>=2 bounded inference; supply vs contribution (KMR-05) | IMPLEMENTED | `lensc/reason.py`; `outputs/stage3_hypotheses.json`; tests | k>=2 contributes 0 decisions on this data (discovery-only, D-02) |
| No unsupported transitivity (KMR-05) | IMPLEMENTED | reason.py (indirect chains discovery-only); robustness R6; test | — |
| Circular-support prevention (KMR-04) | IMPLEMENTED | `kg.validate_no_circular_support`; reason.py circularity check; robustness EXTRA; tests | — |
| Knowledge acquisition with traceability, candidates vs assertions (§5.1) | IMPLEMENTED | `lensc/acquire.py`; `outputs/stage1_acquisition.json` | Regex EXPECTS extraction finds 0 on this dataset (10/654 descriptions mention prerequisites) |
| Lightweight neural methods in acquisition (§5.1) | PARTIALLY IMPLEMENTED | TF-IDF cosine (`lensc/lexicon.py`, E1) | TF-IDF only; no neural embedding — deliberate, per simplicity constraint |
| Causal task definition + data-only vs knowledge-guided comparison (§5.4) | IMPLEMENTED (synthetic/semi-synthetic only) | `lensc/causal.py`; E4 (540 runs); E5 (30 runs); `outputs/experiments.json` | No real observational educational data available; E5 semi-synthetic with provenance caveat |
| Sensitivity to incorrect priors (§5.4) | IMPLEMENTED | E4 corruption sweep; robustness R9 | — |
| No causal effect estimation without identification (§5.4) | IMPLEMENTED (as restraint) | no effect estimation code exists anywhere in the package | E-C2 currently a negative result (priors hurt) |
| E-C1 / E-C2 separation (KMR-06) | IMPLEMENTED | E4 vs E5 as separate experiments with separate provenance | — |
| CPDAG-respecting evaluation metrics (KMR-06) | IMPLEMENTED | `causal.dag_to_cpdag`, `shd_cpdag`; CPDAG-equivalence test | Meek R4 omitted (documented); oracle priors can add CPDAG-SHD (metric-semantics finding) |
| Curriculum sequencing with constraints/conflicts/abstention (§5.5) | IMPLEMENTED | `lensc/sequence.py`; `outputs/stage4_sequencing.json` | Pairwise decisions only; no utility-based schedule optimisation |
| Preparation != precedence (§5.5) | IMPLEMENTED | hypothesis -> decision separation; claims text states conditionality | — |
| No courses outside input set (§5.5) | IMPLEMENTED | sequencing restricted to C_u; test | — |
| Names-only input tier (§4, §5.5) | IMPLEMENTED | E6 T1; robustness R10 | T1 behaviour depends on proxy retrieval for conditional proposals |
| Explanation from actually-used evidence (§5.6) | IMPLEMENTED | `lensc/explain.py`; `outputs/stage5_explanations.json`; ValueError on unknown ids | Verbosity grows with hypothesis count |
| Names-only / cross-institutional matching (§4) | PARTIALLY IMPLEMENTED | E1 with proxy reference | Near-chance accuracy (0.038/0.077); proxy reference is not an independent gold standard |
| End-to-end causal integration on real educational data (§5.4) | BLOCKED | E5 is the semi-synthetic substitute | No downloadable real observational educational data in the isolated environment; documented, not fabricated |
| Simplicity: no DB / no LLM / simple Python (KMR-08 §21) | IMPLEMENTED | stdlib + numpy + scipy only; JSON storage | — |

---

## K. Lessons and Recommendations

### K.1 Simplicity and bottleneck assessment

| Finding | Observed Evidence | Root Cause | Scientific or Operational Impact | Simplest Recommended Correction |
|---|---|---|---|---|
| "C++" became concept `c`, matching nearly every description | E2/E3 precision collapsed to 0.0; bogus precedences (112->455); k0 count inflated 32->74 | Punctuation-stripping normalization + substring matching on a 1-char key | Invalid knowledge at scale; silent metric corruption | Minimum concept key length 3 + whole-token match for single-token keys (implemented, D-09) |
| Ultra-generic concepts dominate inference | Concept "Computer science" had dependency degree 146; generated 146 spurious supply hypotheses and wrong precedences | No genericity notion in the specification's eligibility rule | Precision loss; unexplainable recommendations | Degree-threshold filter (D-08, threshold 50); consider specification amendment |
| k>=2 reasoning adds cost, zero decisions | 286/391 hypotheses (73%) discovery-only; 0 used | Specification treats k>=2 as discovery aids; no consumer in this pipeline | Computational waste in current form | Defer k>=2 until a discovery use-case consumes it; keep k<=1 as the decision path |
| Regex EXPECTS extraction finds nothing on the chosen data | 10/654 descriptions mention prerequisites; 0 EXPECTS extracted | Data sparsity (descriptions are title + topic list, not prose) | One acquisition channel is dead weight on this dataset | Keep the extractor for prose-rich sources; rely on R-EX (constraint-derived EXPECTS) for catalog-style data |
| Knowledge-derived causal priors hurt discovery | E5: prior precision 0.158; SHD 3.5 (data-only) -> 7.8 (with priors); oracle priors also worse (5.0) | Catalog-chain + lexical priors are too noisy; CPDAG semantics penalise forcing unidentifiable orientations | E-C2 negative result; risk of over-claiming in the research narrative | Do not use relational prerequisite knowledge as orientation priors without measured data; re-scope E-C2 to datasets with observed variables |
| Derived EXPECTS can self-confirm | R-EX premises re-usable as k=0 supply evidence (caught during development) | Derivation rule creates its own support loop | Circular validation; false independence | Path-aware circularity check (implemented); keep derived assertions permanently support-less |
| Silent statistical bugs in causal code | PC termination bug produced plausible-looking but wrong SHD values | Skeleton loop termination condition | All causal conclusions invalid until caught | Structure-recovery tests against known graphs (implemented); always inspect intermediate graphs, not only metrics |
| Proxy evaluation references are weak | E1 reference = >=2 shared gazetteer concepts; E5 reference shares provenance lineage with inputs | No independent gold standard available offline | All accuracy numbers are upper- or lower-bound indicators, not validated performance | Treat these as exploratory indicators; obtain an independent evaluation set before any confirmatory claim |

### K.2 Classification of complexity

- **Essential:** evidence/provenance model; eligibility; bounded inference; conflict handling; CPDAG-aware evaluation.
- **Avoidable implementation complexity (removed):** none remaining; nine defects fixed, no abstraction layers added.
- **Deferrable (no demonstrated need yet):** k>=2 reasoning; regex EXPECTS on non-prose data; TF-IDF tier beyond E1.
- **Data availability limitations:** no prose descriptions; no observational measurements; no independent gold standard.
- **Specification ambiguities:** EXPECTS qualifier semantics; context semantics; PREPARES distinct semantics; eligibility blocking rule (all resolved by documented decisions D-01/D-05/D-07 or left unpopulated).
- **Scientific limitations:** prerequisite relations != causality; human agreement != causal direction; unidentifiable orientations must not be forced.

### K.3 Minimum necessary corrections to the research plan

1. Add a *genericity* criterion to the specification's eligibility rules (concepts with extreme dependency degree must not act as inference pivots).
2. State explicitly that derived assertions (rule-generated, e.g. R-EX) can never be premises of their own derivation and carry zero independent support.
3. Re-scope the causal integration (E-C2) to require observed measurement variables; relational knowledge alone should be limited to variable selection and sanity constraints, pending data with measurements.
4. Mandate structure-recovery tests for any causal component (the PC termination bug shows metric-only evaluation is insufficient).
5. Make CPDAG semantics in evaluation normative (naive DAG-SHD over-punishes unidentifiable orientations and, per E5's oracle result, can mis-rank methods).

---

## L. Final Assessment

**Demonstrated capabilities (executed code, measured outputs).**

- A complete, running, dependency-light prototype of the LENS-C pipeline over genuine educational data, with every intermediate artefact inspectable and reproducible in under three minutes.
- The core scientific mechanism of the specification — evidence-gated eligibility, bounded inference with supply/contribution distinction, conflict preservation, and abstention — behaves safely under all 11 injected failure modes (10 PASS, 1 PARTIAL) and 20 correctness tests.
- Measured evidence that knowledge enrichment is what makes sequencing possible (0 -> 17 evidence-based decisions), that k<=1 carries the usable signal, and that the framework generalises beyond the institutional catalog (F1 0.385, recall 0.556, on the reference subset).
- A working causal mechanism layer whose prior sensitivity is characterised (monotone degradation under corruption), and an executed, honestly-negative E-C2 bridge that quantifies *why* the current knowledge-to-prior mapping fails (precision 0.158).

**Unverified capabilities and assumptions.**

- No validated performance level exists: every evaluation reference available was a proxy or shared-lineage reference (E1, E5), or an institutional catalog that the system partially generalises beyond (E2/E3).
- No causal discovery or inference on real educational observations; no causal effect estimation anywhere.
- T1 conditional proposals depend on the weak retrieval tier (top-1 accuracy <= 0.077); their usefulness to a human decision-maker is untested.
- Scalability beyond 654 courses / 461 concepts is untested.

**Future research questions raised by this implementation.**

1. What measured variables (assessment outcomes, engagement traces) can low-resource institutions realistically provide, and would they suffice for the E-C2 mapping that failed here?
2. Should EXPECTS extraction move from lexical patterns to constraint-style derivation (R-EX) as the default for catalog-driven institutions?
3. Is there a principled genericity threshold, or should genericity be estimated from the dependency graph itself?
4. Does the CPDAG-forcing penalty observed with oracle priors (E5) generalise — i.e., should the specification's evaluation always report CPDAG-SHD alongside skeleton metrics?

**Final judgement.** LENS-C's symbolic core is feasible with simple technology and fails safely; its causal ambitions are currently ahead of the available data. The most defensible near-term path is: strengthen the evidence model on prose-rich data, keep sequencing evidence-gated and abstention-heavy, and defer causal orientation priors until measured educational variables exist.

---

*All numbers in this report are traceable to files in `outputs/` (generated by the commands in `README.md`). No results, datasets, logs, or metrics were fabricated. The specification file was not modified.*
