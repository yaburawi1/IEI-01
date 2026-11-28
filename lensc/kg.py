"""LENS-C knowledge model: Course, Concept, Knowledge Assertion, Evidence.

Implements the minimum viable representation of KMR-02 with the five
approved relations of KMR-03, plus evidence de-duplication, origin-based
independence counting, conflict preservation, derived-assertion tracking
(no circular support) and task-level eligibility (KMR-04).
"""
from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass, field, asdict

TEACHES = "TEACHES"
EXPECTS = "EXPECTS"
BROADER_THAN = "BROADER_THAN"
EDUCATIONAL_DEPENDENCY = "EDUCATIONAL_DEPENDENCY"
PREPARES = "PREPARES"

APPROVED_RELATIONS = {TEACHES, EXPECTS, BROADER_THAN, EDUCATIONAL_DEPENDENCY, PREPARES}
# Relations whose semantics are permitted in supply/contribution inference.
DEPENDENCY_RELATIONS = {EDUCATIONAL_DEPENDENCY}

FACILITATIVE = "FACILITATIVE"
REQUIRED = "REQUIRED"
UNSPECIFIED = "UNSPECIFIED"
DEPENDENCY_QUALIFIERS = {FACILITATIVE, REQUIRED, UNSPECIFIED}


@dataclass
class Course:
    id: str
    name: str
    origin: str
    description: str | None = None
    code: str | None = None
    institutional_context: str | None = None


@dataclass
class Concept:
    id: str
    preferred_name: str
    identity_origin: str
    alternates: list[str] = field(default_factory=list)
    definition: str | None = None
    concept_type: str | None = None


@dataclass
class Evidence:
    id: str
    origin_ref: str          # pointer to the source (file, row id, quote anchor)
    origin_source: str       # the *source identity* used for independence counting
    origin_kind: str         # e.g. course_description | human_annotation | institutional_catalog
    content: str
    links: list[dict] = field(default_factory=list)  # [{"assertion_id", "stance": support|oppose|evaluate}]
    fingerprint: str = ""

    def __post_init__(self):
        if not self.fingerprint:
            raw = self.origin_source + "|" + " ".join(self.content.lower().split())
            self.fingerprint = hashlib.sha1(raw.encode()).hexdigest()


@dataclass
class Assertion:
    id: str
    relation: str
    subject: str             # course or concept id
    object: str              # course or concept id
    context: str             # context tag; "unspecified" is universally compatible
    polarity: str            # positive | negative
    origin: str              # acquisition origin label
    acquisition_method: str  # lexical_gazetteer | tfidf_match | annotation_import | rule_derivation | ...
    verification_status: str  # candidate | supported | conflicted | derived
    evidence_refs: list[str] = field(default_factory=list)
    qualifier: str | None = None      # EXPECTS: ASSUMED/REQUIRED/UNDETERMINED; EDU_DEP: FACILITATIVE/REQUIRED/UNSPECIFIED
    derived_from: list[str] = field(default_factory=list)  # assertion/evidence ids this was derived from

    def __post_init__(self):
        if self.relation not in APPROVED_RELATIONS:
            raise ValueError(f"relation not approved by KMR-03: {self.relation}")


class KnowledgeGraph:
    def __init__(self):
        self.courses: dict[str, Course] = {}
        self.concepts: dict[str, Concept] = {}
        self.assertions: dict[str, Assertion] = {}
        self.evidence: dict[str, Evidence] = {}
        self._evidence_by_fp: dict[str, str] = {}
        self._counters = itertools.count(1)

    def _next_id(self, prefix: str) -> str:
        return f"{prefix}-{next(self._counters):05d}"

    # ---------------- entity registration ----------------
    def add_course(self, course: Course) -> Course:
        if course.id in self.courses:
            return self.courses[course.id]
        self.courses[course.id] = course
        return course

    def add_concept(self, concept: Concept) -> Concept:
        if concept.id in self.concepts:
            return self.concepts[concept.id]
        self.concepts[concept.id] = concept
        return concept

    def concept_by_name(self, name: str) -> Concept | None:
        from .lexicon import normalize
        target = normalize(name)
        for c in self.concepts.values():
            if normalize(c.preferred_name) == target:
                return c
            if any(normalize(a) == target for a in c.alternates):
                return c
        return None

    # ---------------- evidence (with de-duplication) ----------------
    def add_evidence(self, ev: Evidence, assertion_id: str | None = None,
                     stance: str = "support") -> Evidence:
        """Register evidence and optionally link it to an assertion.
        An identical (origin_source, content) evidence item is merged into the
        existing record, so duplicates are never double-counted; the existing
        record's id is returned for referencing."""
        existing_id = self._evidence_by_fp.get(ev.fingerprint)
        if existing_id is not None:
            merged = self.evidence[existing_id]
            if assertion_id is not None:
                self._add_link(merged, assertion_id, stance)
                assertion = self.assertions.get(assertion_id)
                if assertion is not None and merged.id not in assertion.evidence_refs:
                    assertion.evidence_refs.append(merged.id)
                    self._refresh_status(assertion)
            return merged
        ev.id = ev.id or self._next_id("EV")
        if assertion_id is not None:
            ev.links.append({"assertion_id": assertion_id, "stance": stance})
        self.evidence[ev.id] = ev
        self._evidence_by_fp[ev.fingerprint] = ev.id
        if assertion_id is not None:
            assertion = self.assertions.get(assertion_id)
            if assertion is not None and ev.id not in assertion.evidence_refs:
                assertion.evidence_refs.append(ev.id)
                self._refresh_status(assertion)
        return ev

    @staticmethod
    def _add_link(ev: Evidence, assertion_id: str, stance: str):
        for l in ev.links:
            if l["assertion_id"] == assertion_id and l.get("stance") == stance:
                return
        ev.links.append({"assertion_id": assertion_id, "stance": stance})

    # ---------------- assertions with evidence ----------------
    def add_assertion(self, a: Assertion, evidence_items: list[Evidence] | None = None,
                      stances: list[str] | None = None) -> Assertion:
        key = self._assertion_key(a)
        existing = self._find_by_key(key)
        if existing is not None:
            return existing
        a.id = a.id or self._next_id("AS")
        self.assertions[a.id] = a
        for i, ev in enumerate(evidence_items or []):
            stance = stances[i] if stances and i < len(stances) else "support"
            registered = self.add_evidence(ev, assertion_id=a.id, stance=stance)
            if registered.id not in a.evidence_refs:
                a.evidence_refs.append(registered.id)
        self._refresh_status(a)
        return a

    def _assertion_key(self, a: Assertion):
        return (a.relation, a.subject, a.object, a.context, a.polarity, a.qualifier)

    def _find_by_key(self, key) -> Assertion | None:
        for a in self.assertions.values():
            if self._assertion_key(a) == key:
                return a
        return None

    def _refresh_status(self, a: Assertion):
        s_plus, s_minus = self.support_counts(a)
        if s_plus and s_minus:
            a.verification_status = "conflicted"
        elif s_plus:
            a.verification_status = "supported"
        elif a.verification_status not in ("derived",):
            a.verification_status = "candidate"

    # ---------------- evidence counting (KMR-04 / KMR-07) ----------------
    def compatible_evidence(self, a: Assertion) -> list[Evidence]:
        out = []
        for eid in a.evidence_refs:
            ev = self.evidence.get(eid)
            if ev is None:
                continue
            out.append(ev)
        return out

    def support_counts(self, a: Assertion) -> tuple[int, int]:
        """s+ and s- counted as distinct, non-duplicate origin_source values.
        Duplicate evidence has already been merged; shared origins therefore
        count once. Derived assertions return (0, 0) — a derived result has no
        independent evidence of its own."""
        if a.derived_from:
            return 0, 0
        plus: set[str] = set()
        minus: set[str] = set()
        for ev in self.compatible_evidence(a):
            stance = next((l["stance"] for l in ev.links if l["assertion_id"] == a.id), "support")
            (plus if stance == "support" else minus if stance == "oppose" else set()).add(ev.origin_source)
        return len(plus), len(minus)

    # ---------------- derivation (no circular support) ----------------
    def add_derived_assertion(self, a: Assertion, derived_from: list[str]) -> Assertion:
        key = self._assertion_key(a)
        existing = self._find_by_key(key)
        if existing is not None:
            return existing
        a.derived_from = list(derived_from)
        a.verification_status = "derived"
        a.id = a.id or self._next_id("AS")
        self.assertions[a.id] = a
        self.validate_no_circular_support()
        return a

    def validate_no_circular_support(self):
        """A derived assertion may not be an ancestor of its own bases."""
        derived_ids = {a.id for a in self.assertions.values() if a.derived_from}
        graph = {}
        for a in self.assertions.values():
            graph[a.id] = [d for d in a.derived_from if d in self.assertions]
        state: dict[str, int] = {}

        def visit(node: str) -> bool:
            if state.get(node) == 1:
                return True
            if state.get(node) == 2:
                return False
            state[node] = 1
            for nxt in graph.get(node, []):
                if visit(nxt):
                    return True
            state[node] = 2
            return False

        for aid in graph:
            if visit(aid):
                raise CircularSupportError(f"circular support involving {aid}")
        # evidence of a derived assertion must not include derived assertions' outputs
        for a in self.assertions.values():
            if a.derived_from:
                for eid in a.evidence_refs:
                    ev = self.evidence.get(eid)
                    if ev is None:
                        continue
                    for link in ev.links:
                        if link["assertion_id"] in derived_ids and link["stance"] == "support":
                            raise CircularSupportError(
                                f"derived assertion {a.id} cites evidence {ev.id} "
                                f"supporting another derived assertion")

    # ---------------- eligibility (KMR-04 / KMR-07) ----------------
    def eligible(self, a: Assertion, min_support: int = 1,
                 allow_derived: bool = False) -> tuple[bool, str]:
        """Operational eligibility: resolvable endpoints, adequate independent
        support, and no blocking conflict. Derived assertions are ineligible by
        default; a caller may allow them only when the path-aware circularity
        check (reason.py) rules out reuse of the derivation premises as
        independent support. Returns (eligible, reason)."""
        if a.relation not in APPROVED_RELATIONS:
            return False, "unapproved_relation"
        if a.relation not in (EDUCATIONAL_DEPENDENCY, BROADER_THAN):
            ok_s = a.subject in self.courses
            ok_o = a.object in self.courses or a.object in self.concepts
            if not (ok_s and ok_o):
                return False, "unresolved_endpoints"
        else:
            if a.subject not in self.concepts or a.object not in self.concepts:
                return False, "unresolved_endpoints"
        if a.polarity != "positive":
            return False, "negative_polarity_assertion_used_only_as_conflict"
        if a.derived_from and not allow_derived:
            return False, "derived_assertion_not_independently_supported"
        s_plus, s_minus = self.support_counts(a)
        if s_minus > 0:
            return False, "unresolved_conflict"
        if not a.derived_from and s_plus < min_support:
            return False, f"insufficient_support_{s_plus}_lt_{min_support}"
        return True, "ok"

    def conflicting_pairs(self) -> list[Assertion]:
        return [a for a in self.assertions.values() if a.verification_status == "conflicted"]

    def ambiguous_names(self) -> dict[str, list[str]]:
        """Normalized names mapping to more than one concept id (R4)."""
        from .lexicon import normalize
        seen: dict[str, set] = {}
        for c in self.concepts.values():
            for name in [c.preferred_name] + list(c.alternates):
                seen.setdefault(normalize(name), set()).add(c.id)
        return {k: sorted(v) for k, v in seen.items() if len(v) > 1}

    # ---------------- S / D / M sets (KMR-07 §20.4) ----------------
    def teaches_set(self, course_id: str) -> set[str]:
        return {a.object for a in self.assertions.values()
                if a.relation == TEACHES and a.subject == course_id and a.polarity == "positive"}

    def expects_set(self, course_id: str) -> set[str]:
        return {a.object for a in self.assertions.values()
                if a.relation == EXPECTS and a.subject == course_id and a.polarity == "positive"}

    # ---------------- serialization ----------------
    def to_json(self) -> dict:
        return {
            "courses": {k: asdict(v) for k, v in self.courses.items()},
            "concepts": {k: asdict(v) for k, v in self.concepts.items()},
            "assertions": {k: asdict(v) for k, v in self.assertions.items()},
            "evidence": {k: asdict(v) for k, v in self.evidence.items()},
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "KnowledgeGraph":
        kg = cls()
        data = json.load(open(path, encoding="utf-8"))
        for k, v in data["courses"].items():
            kg.courses[k] = Course(**v)
        for k, v in data["concepts"].items():
            kg.concepts[k] = Concept(**v)
        for k, v in data["assertions"].items():
            kg.assertions[k] = Assertion(**v)
        for k, v in data["evidence"].items():
            kg.evidence[k] = Evidence(**v)
        kg._evidence_by_fp = {ev.fingerprint: eid for eid, ev in kg.evidence.items()}
        return kg

    # ---------------- summary ----------------
    def summary(self) -> dict:
        rel = {}
        for a in self.assertions.values():
            rel[a.relation] = rel.get(a.relation, 0) + 1
        return {
            "courses": len(self.courses),
            "concepts": len(self.concepts),
            "assertions": len(self.assertions),
            "evidence": len(self.evidence),
            "assertions_by_relation": rel,
            "assertions_by_status": dict(_count(a.verification_status for a in self.assertions.values())),
        }


class CircularSupportError(Exception):
    pass


def _count(it):
    out = {}
    for x in it:
        out[x] = out.get(x, 0) + 1
    return out
