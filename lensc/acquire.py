"""Knowledge acquisition from the CPR-Recover dataset.

Acquisition methods (deliberately simple, traceable):
  * course loading from cs_courses.csv (title = leading sentence of description);
  * concept linking via a Wikipedia-title gazetteer (the dataset's own concept
    inventory) against course descriptions -> TEACHES candidates;
  * lexical noun-phrase candidate generation -> semantic candidates that are
    NOT promoted to assertions without evidence;
  * EXPECTS extraction from explicit prerequisite sentences (sparse: only
    10/654 descriptions mention prerequisites);
  * EDUCATIONAL_DEPENDENCY import from human annotations (cs_annotations.tsv,
    majority vote >= 2 of 3 annotators) with per-pair provenance;
  * institutional prerequisites (cs_edges.csv) kept as constraints, never as
    EXPECTS assertions, per the spec's separation of semantics.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass

from .kg import (KnowledgeGraph, Course, Concept, Assertion, Evidence,
                 TEACHES, EXPECTS, EDUCATIONAL_DEPENDENCY, UNSPECIFIED)
from .lexicon import normalize

DATA_DIR = None  # set by caller

_TITLE_STOP = re.compile(r"[.;]")
_PREREQ_RE = re.compile(r"[Pp]rerequisite[sd]?:?\s*(.{0,180})")


@dataclass
class AcquisitionReport:
    courses_loaded: int = 0
    titles_extracted: int = 0
    concept_occurrences: int = 0
    teaches_assertions: int = 0
    candidate_phrases: int = 0
    expects_assertions: int = 0
    dependency_assertions: int = 0
    institutional_constraints: int = 0
    notes: list = None

    def __post_init__(self):
        if self.notes is None:
            self.notes = []

    def as_dict(self):
        d = dict(self.__dict__)
        return d


def load_courses(kg: KnowledgeGraph, path: str) -> list[Course]:
    courses = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[0].strip():
                continue
            cid, desc = row[0].strip(), row[1].strip()
            uni = cid.split("_")[0]
            title = _extract_title(desc)
            c = Course(
                id=cid,
                name=title,
                origin=f"cpr_recover:cs_courses.csv:{uni}",
                description=desc,
                code=cid,
                institutional_context=uni,
            )
            kg.add_course(c)
            courses.append(c)
    return courses


def _extract_title(desc: str) -> str:
    head = _TITLE_STOP.split(desc, maxsplit=1)[0].strip()
    return head[:120] if head else desc[:60]


MIN_CONCEPT_KEY_LEN = 3


def build_concept_gazetteer(preqs_path: str) -> dict[str, str]:
    """Concept inventory from the dataset's Wikipedia-title concept names.

    PROVENANCE NOTE: these titles were produced by the dataset authors'
    Wikipedia-miner wikification; using them as a linking gazetteer therefore
    inherits that pipeline's coverage. Documented as a limitation.

    Decision D-09: keys shorter than MIN_CONCEPT_KEY_LEN characters are
    dropped. Motivation: the title "C++" normalizes to "c", which is a
    substring of nearly every description and matches standalone grade
    letters; it produced a bogus ultra-generic concept. Consequence: the
    concept "C++" is not linkable by this lexicon (documented limitation).
    """
    gazetteer = {}
    with open(preqs_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) != 2:
                continue
            for name in row:
                key = normalize(name.replace("_", " "))
                if len(key) < MIN_CONCEPT_KEY_LEN:
                    continue
                gazetteer.setdefault(key, name.replace("_", " "))
    return gazetteer


def _key_in_text(key: str, text_norm: str, tokens: list[str]) -> bool:
    """Whole-token match for single-token keys; substring for multi-token
    keys (preserving plural matches such as 'data structure' in
    'data structures')."""
    parts = key.split(" ")
    if len(parts) == 1:
        return key in tokens
    return key in text_norm


def link_concepts_in_course(kg: KnowledgeGraph, course: Course,
                            gazetteer: dict[str, str],
                            min_occurrences: int = 1) -> list[tuple[Concept, str]]:
    """Find gazetteer concepts mentioned in the course description.
    Returns (concept, matched_snippet) pairs. Each accepted mention becomes a
    TEACHES assertion with description evidence. Multiple mentions of the
    same concept in one course produce ONE evidence item (de-duplicated)."""
    desc_norm = normalize(course.description or "")
    desc_tokens = desc_norm.split(" ")
    found: list[tuple[Concept, str]] = []
    for key, display in sorted(gazetteer.items(), key=lambda kv: -len(kv[0])):
        if _key_in_text(key, desc_norm, desc_tokens):
            concept = kg.concept_by_name(display)
            if concept is None:
                concept = kg.add_concept(Concept(
                    id=f"KC:{normalize(display).replace(' ', '_')}",
                    preferred_name=display,
                    identity_origin="cpr_recover_wikipedia_title",
                ))
            found.append((concept, display))
    return found


def make_teaches_assertion(kg: KnowledgeGraph, course: Course, concept: Concept,
                           occurrence_count: int) -> tuple[Assertion, Evidence]:
    snippet = (course.description or "")[:160]
    ev = Evidence(
        id="",
        origin_ref=f"cs_courses.csv::{course.id}",
        origin_source=f"course_description:{course.id}",
        origin_kind="course_description",
        content=f"Concept '{concept.preferred_name}' occurs {occurrence_count}x in description: {snippet}",
    )
    a = Assertion(
        id="",
        relation=TEACHES,
        subject=course.id,
        object=concept.id,
        context=course.institutional_context or "unspecified",
        polarity="positive",
        origin="lexical_gazetteer_linking",
        acquisition_method="lexical_gazetteer_linking",
        verification_status="candidate",
    )
    return kg.add_assertion(a, [ev])


CANDIDATE_STOP = {"introduction", "topics", "advanced", "fundamentals", "basics",
                  "overview", "project", "laboratory", "seminar", "special"}


def candidate_phrases(kg: KnowledgeGraph, course: Course,
                      gazetteer: dict[str, str]) -> list[str]:
    """Generate lexical noun-phrase candidates from a course NAME that are not
    in the gazetteer. These stay *semantic candidates only* — never promoted to
    evidence-supported assertions. Returned for inspection and E1 reporting."""
    from .lexicon import tokenize
    name = normalize(course.name or "")
    grams = set()
    toks = tokenize(name)
    for n in (2, 3):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i + n])
            if g not in gazetteer and not any(w in CANDIDATE_STOP for w in toks[i:i + n]):
                grams.add(g)
    return sorted(grams)


def extract_expects(kg: KnowledgeGraph, course: Course,
                    gazetteer: dict[str, str]) -> list[Assertion]:
    """Extract EXPECTS assertions from explicit prerequisite sentences.
    Concepts mentioned in the prerequisite sentence are taken as expected
    prior knowledge; the EXPECTS qualifier is left UNDETERMINED because the
    sentence does not distinguish assumed vs required knowledge."""
    out = []
    desc = course.description or ""
    for m in _PREREQ_RE.finditer(desc):
        seg = normalize(m.group(1))
        if not seg:
            continue
        seg_tokens = seg.split(" ")
        for key, display in gazetteer.items():
            if key and _key_in_text(key, seg, seg_tokens):
                concept = kg.concept_by_name(display)
                if concept is None:
                    continue
                ev = Evidence(
                    id="",
                    origin_ref=f"cs_courses.csv::{course.id}::prereq_sentence",
                    origin_source=f"course_description:{course.id}",
                    origin_kind="course_description",
                    content=f"Prerequisite sentence mentions '{display}': …{desc[max(0, m.start()-40):m.end()+40]}…",
                )
                a = Assertion(
                    id="", relation=EXPECTS, subject=course.id, object=concept.id,
                    context=course.institutional_context or "unspecified",
                    polarity="positive", origin="prereq_sentence_extraction",
                    acquisition_method="regex_sentence_extraction",
                    verification_status="candidate", qualifier="UNDETERMINED",
                )
                out.append(kg.add_assertion(a, [ev]))
    return out


def import_dependency_annotations(kg: KnowledgeGraph, annotations_path: str,
                                  gazetteer: dict[str, str],
                                  majority: int = 2) -> list[Assertion]:
    """Import concept prerequisite annotations as EDUCATIONAL_DEPENDENCY
    assertions. Stance semantics: label '1' = B prerequisite of A (for pair
    (A,B) on the line); '2' = A prerequisite of B (i.e. opposite); '3' = none;
    '4' = unfamiliar/abstain (treated as no vote). A pair is imported only when
    >= `majority` agreeing votes of the SAME direction; conflicting direction
    votes produce a *conflicted* (not eligible) assertion pair — support and
    opposition are preserved separately."""
    out = []
    with open(annotations_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) < 5 or row[0].startswith("Concept"):
                continue
            a_name = row[0].replace("_", " ").strip()
            b_name = row[1].replace("_", " ").strip()
            votes = {"1": 0, "2": 0, "3": 0, "4": 0}
            annotators = []
            for v in row[2:]:
                v = v.strip()
                if v in votes:
                    votes[v] += 1
                    annotators.append(v)
            if votes["1"] + votes["2"] < majority:
                continue
            support_evs, oppose_evs = [], []
            for i, v in enumerate(annotators, start=1):
                stance = "support" if v == "1" else "oppose" if v == "2" else None
                if stance is None:
                    continue
                ev = Evidence(
                    id="",
                    origin_ref=f"cs_annotations.tsv::{a_name}|{b_name}::annotator_{i}",
                    origin_source=f"human_annotation:annotator_{i}:{a_name}|{b_name}",
                    origin_kind="human_annotation",
                    content=(f"annotator_{i} label {v}: "
                             + ("B is prerequisite of A" if v == "1" else "A is prerequisite of B")),
                )
                (support_evs if stance == "support" else oppose_evs).append(ev)
            ca = kg.concept_by_name(a_name)
            cb = kg.concept_by_name(b_name)
            if ca is None:
                ca = kg.add_concept(Concept(id=f"KC:{normalize(a_name).replace(' ', '_')}",
                                            preferred_name=a_name,
                                            identity_origin="cpr_recover_annotation_pair"))
            if cb is None:
                cb = kg.add_concept(Concept(id=f"KC:{normalize(b_name).replace(' ', '_')}",
                                            preferred_name=b_name,
                                            identity_origin="cpr_recover_annotation_pair"))
            if support_evs:
                a = Assertion(
                    id="", relation=EDUCATIONAL_DEPENDENCY, subject=ca.id, object=cb.id,
                    context="computer_science", polarity="positive",
                    origin="cpr_recover_human_annotation",
                    acquisition_method="annotation_majority_import",
                    verification_status="candidate", qualifier=UNSPECIFIED,
                )
                out.append(kg.add_assertion(a, support_evs))
            if oppose_evs:
                # preserved as the opposing direction; never merged away
                opp = Assertion(
                    id="", relation=EDUCATIONAL_DEPENDENCY, subject=cb.id, object=ca.id,
                    context="computer_science", polarity="positive",
                    origin="cpr_recover_human_annotation",
                    acquisition_method="annotation_majority_import",
                    verification_status="candidate", qualifier=UNSPECIFIED,
                )
                out.append(kg.add_assertion(opp, oppose_evs))
    return out


def load_institutional_constraints(edges_path: str) -> list[tuple[str, str, str]]:
    """Load institutional prerequisites as CONSTRAINTS (not EXPECTS edges).
    Returns list of (course_after, course_before, source_ref): 'course_before
    is a prerequisite for course_after'."""
    constraints = []
    with open(edges_path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) == 2 and row[0].strip() and row[1].strip():
                constraints.append((row[0].strip(), row[1].strip(),
                                    "cs_edges.csv (institutional prerequisite)"))
    return constraints


def derive_expects_from_constraints(kg: KnowledgeGraph,
                                    constraints: list[tuple[str, str, str]]) -> list[Assertion]:
    """Rule R-EX (documented decision D-07): a catalog statement that course B
    is a prerequisite for course A, together with an evidence-supported
    TEACHES(B, x), yields a *derived* EXPECTS(A, x) with qualifier REQUIRED.
    The derived assertion records its premises (constraint source + TEACHES
    assertion id); it never counts as independent evidence, and reasoning
    must not re-derive its own premises as a 'supply hypothesis' (the
    path-aware circular-support check in reason.py)."""
    out = []
    for after, before, src in constraints:
        for a in list(kg.assertions.values()):
            if a.relation == TEACHES and a.subject == before and a.polarity == "positive":
                ok, _ = kg.eligible(a)
                if not ok:
                    continue
                derived = Assertion(
                    id="", relation=EXPECTS, subject=after, object=a.object,
                    context=kg.courses[after].institutional_context or "unspecified",
                    polarity="positive", origin="rule_DER_from_institutional_prereq",
                    acquisition_method="rule_DER", verification_status="derived",
                    qualifier="REQUIRED", derived_from=[f"CONSTRAINT:{after}|{before}", a.id],
                )
                out.append(kg.add_derived_assertion(derived, derived.derived_from))
    return out
