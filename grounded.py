#!/usr/bin/env python3
"""grounded.py - check which parts of an AI answer a reference document supports.

Usage:
    python grounded.py                      # run the bundled example cases
    python grounded.py -r policy.txt -a answer.txt [-q "question"] [--json]

How it works (all deterministic, stdlib only):
  1. Split the answer into atomic-ish claims (sentences, then clauses).
  2. Split the reference into clauses the same way.
  3. For each claim find the best-matching reference clause by weighted
     content-word overlap (light stemming, small synonym map, stopwords removed).
  4. Then apply the checks that overlap alone gets wrong:
       - numbers: a claim saying "60 days" against a doc saying "30 days" is a
         CONTRADICTION, not "mostly matching".
       - negation: "can be refunded" vs "non-refundable" is a CONTRADICTION.
       - numbers the doc never mentions make a claim only PARTIAL/UNSUPPORTED.
  5. Optionally (needs a question) flag requirement-like reference clauses
     (numbers, conditions, exceptions) the answer left out.

Verdicts: SUPPORTED, PARTIAL, UNSUPPORTED, CONTRADICTED, OFF_TOPIC, NON_CLAIM.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED = "SUPPORTED"
PARTIAL = "PARTIAL"
UNSUPPORTED = "UNSUPPORTED"
CONTRADICTED = "CONTRADICTED"
OFF_TOPIC = "OFF_TOPIC"
NON_CLAIM = "NON_CLAIM"

# Thresholds on weighted coverage of the claim by its best reference clause.
SUPPORT_AT = 0.9
PARTIAL_AT = 0.5
TOPIC_AT = 0.3      # below this we don't trust the "best" clause enough to call a contradiction
NEG_CONTRA_AT = 0.6
OFF_TOPIC_BELOW = 0.2
OMISSION_COVERED_AT = 0.5

STOP = set("""
a an the and or but if then so of to in on at by for with from as is are was were be been being
it its this that these those you your we our they their i me my us can could may might will would
should shall do does did have has had there here also just very any all some such than into about
over per too every within yes yeah ok okay
hi hello hey thanks thank please sorry happy help helps glad hope reach assist let know question
questions further anything else welcome sure great
""".split())
NEG = {"not", "no", "never", "cannot", "without", "nor"}
REQUIREMENT_WORDS = {"must", "only", "unless", "except", "required", "require", "eligible"}
NUMWORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "twelve": 12, "fourteen": 14, "twenty": 20, "thirty": 30, "sixty": 60, "ninety": 90,
}
# Applied after stemming. Deliberately tiny; every entry is a place the checker can be fooled.
SYN = {"deliveri": "deliver", "cancellation": "cancel", "purchas": "buy", "bought": "buy"}


def stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and re.search(r"(ss|x|ch|sh)es$", w):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 6 and w.endswith("able"):
        w = w[:-4]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "ls":  # shipp -> ship
        w = w[:-1]
    if w.endswith("y") and len(w) > 4:
        w = w[:-1] + "i"
    return SYN.get(w, w)


Fact = tuple  # (value: float, units: frozenset[str])


@dataclass
class Info:
    text: str
    words: set = field(default_factory=set)
    nums: set = field(default_factory=set)
    facts: list = field(default_factory=list)
    ranges: list = field(default_factory=list)
    negated: bool = False
    negated_words: set = field(default_factory=set)
    broad_customer_scope: bool = False
    us_scope: bool = False
    temporal: set = field(default_factory=set)
    roles: set = field(default_factory=set)
    raw: set = field(default_factory=set)


def analyze(text: str) -> Info:
    t = text.lower()
    t = t.replace("can't", "cannot").replace("won't", "will not")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"\bnon-", " not ", t)
    toks = re.findall(
        r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?(?:\s*[-–]\s*|\s+to\s+)\$?\d+(?:,\d{3})*(?:\.\d+)?%?|"
        r"\$?\d+(?:,\d{3})*(?:\.\d+)?%?|[a-z]+",
        t,
    )

    info = Info(text=text.strip(), raw=set(toks))
    info.broad_customer_scope = bool(re.search(r"\b(all|every|each)\s+customers?\b", t))
    info.us_scope = bool(re.search(r"\bUS\b", text) or re.search(r"\bUnited States\b", text, re.I))
    info.temporal = set(re.findall(r"\b(within|before|after)\b", t))
    info.roles = {
        (stem(subject), stem(action), stem(obj))
        for subject, action, obj in re.findall(
            r"\b([a-z]+)\s+(?:(?:can|may|will)\s+)?(contacts?|contacted|contacting)\s+([a-z]+)\b",
            t,
        )
    }
    seq = []  # ("num", value, units) | ("word", stem)
    pending_negation = False
    for w in toks:
        range_match = re.fullmatch(
            r"\$?(\d+(?:,\d{3})*(?:\.\d+)?)%?(?:\s*[-–]\s*|\s+to\s+)\$?(\d+(?:,\d{3})*(?:\.\d+)?)%?",
            w,
        )
        if range_match:
            seq.append(("range", (float(range_match[1].replace(",", "")),
                                   float(range_match[2].replace(",", ""))), set()))
            continue
        if w[0].isdigit() or w[0] == "$":
            units = set()
            if w.startswith("$"):
                units.add("$")
            if w.endswith("%"):
                units.add("%")
            seq.append(("num", float(w.strip("$%").replace(",", "")), units))
        elif w in NUMWORDS:
            seq.append(("num", float(NUMWORDS[w]), set()))
        elif w in NEG:
            info.negated = True
            pending_negation = True
        elif w in STOP or stem(w) in STOP:  # "reaching" -> "reach" is filler too
            continue
        else:
            word = stem(w)
            seq.append(("word", word))
            if pending_negation:
                info.negated_words.add(word)
                pending_negation = False

    for i, item in enumerate(seq):
        if item[0] == "word":
            info.words.add(item[1])
            continue
        if item[0] == "range":
            low, high = item[1]
            units = set()
            for nxt in seq[i + 1:]:
                if nxt[0] == "word":
                    units.add(nxt[1])
                    if len(units - {"$", "%"}) >= 2:
                        break
            info.nums.update((f"{low:g}", f"{high:g}"))
            info.ranges.append((low, high, frozenset(units)))
            continue
        val, units = item[1], set(item[2])
        info.nums.add(f"{val:g}")
        for nxt in seq[i + 1:]:  # the next two words say what is being counted
            if nxt[0] == "word":
                units.add(nxt[1])
                if len(units - {"$", "%"}) >= 2:
                    break
        info.facts.append((val, frozenset(units)))
    return info


def split_clauses(text: str, drop_headings: bool = False) -> list[str]:
    """Lines -> sentences -> clauses (on ';', ', and', ', but', ' but ')."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        if drop_headings and not re.search(r"[.!?:]$", line) and len(line.split()) <= 8 \
                and not re.search(r"\d", line):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", line):
            parts = re.split(
                r"(;|,\s+(?:and|but(?!\s+not\b|\s+never\b|\s+cannot\b)|while|however)\s+|"
                r"\s+but\s+(?!not\b|never\b|cannot\b))",
                sent,
            )
            previous_subject = None
            for i in range(0, len(parts), 2):
                clause = parts[i].strip()
                delimiter = parts[i - 1] if i else ""
                if previous_subject and re.search(r"\bbut\b", delimiter) \
                        and re.match(r"^(?:can|cannot|may|might|must|will|would|should)\b", clause, re.I):
                    clause = f"{previous_subject} {clause}"
                clause = clause.strip()
                if clause:
                    out.append(clause)
                    subject = re.match(
                        r"^(.+?)\s+(?:can|cannot|may|might|must|will|would|should)\b",
                        clause,
                        re.I,
                    )
                    if subject:
                        previous_subject = subject.group(1).strip()
    return out


def coverage(claim: Info, ref: Info) -> float:
    claim_words = claim.words
    if "before" in claim.temporal and "within" in ref.temporal:
        claim_words = claim_words - {stem("before")}
    total = 2.0 * len(claim.nums) + len(claim_words)
    if not total:
        return 0.0
    matched_nums = sum(
        1 for number in claim.nums
        if (
            any(f"{value:g}" == number and _fact_ok((value, units), ref.facts, ref.ranges)
                for value, units in claim.facts)
            or any(
                f"{value:g}" == number and _fact_ok((value, units), ref.facts, ref.ranges)
                for low, high, units in claim.ranges
                for value in (low, high)
            )
        )
    )
    return (2.0 * matched_nums + len(claim_words & ref.words)) / total


def _fact_ok(fact: Fact, facts: list, ranges: list | None = None) -> bool:
    val, units = fact
    if any(v == val and (not units or not u or units & u) for v, u in facts):
        return True
    return any(
        low <= val <= high and (not units or not range_units or units & range_units)
        for low, high, range_units in (ranges or [])
    )


def _number_conflict(claim: Info, ref: Info):
    for fact in claim.facts:
        val, units = fact
        if _fact_ok(fact, ref.facts, ref.ranges):
            continue
        for rv, ru in ref.facts:
            if rv != val and units & ru:
                return f"claim says {val:g} ({', '.join(sorted(units))}) but the reference says {rv:g}"
        for low, high, range_units in ref.ranges:
            if not low <= val <= high and units & range_units:
                return (f"claim says {val:g} ({', '.join(sorted(units))}) but the reference says "
                        f"{low:g}-{high:g}")
    return None


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    score: float
    evidence: str | None
    reason: str


@dataclass
class Report:
    claims: list
    omissions: list
    overall: str

    def to_dict(self) -> dict:
        return {"overall": self.overall, "claims": [asdict(c) for c in self.claims],
                "omissions": self.omissions}


def check(reference: str, answer: str, question: str | None = None) -> Report:
    ref = [analyze(c) for c in split_clauses(reference, drop_headings=True)]
    ref = [r for r in ref if r.words or r.nums]
    vocab = set().union(*(r.words for r in ref)) if ref else set()
    all_facts = [f for r in ref for f in r.facts]

    verdicts, infos = [], []
    for text in split_clauses(answer):
        c = analyze(text)
        infos.append(c)
        verdicts.append(_judge(text, c, ref, vocab, all_facts))

    return Report(verdicts, _omissions(ref, infos, question), _overall(verdicts))


def _judge(text, c, ref, vocab, all_facts) -> ClaimVerdict:
    if text.rstrip().endswith("?") or len(c.words) + len(c.nums) < 2:
        return ClaimVerdict(text, NON_CLAIM, 0.0, None, "no checkable factual content")
    if not ref:
        return ClaimVerdict(text, UNSUPPORTED, 0.0, None, "reference is empty")

    best = max(ref, key=lambda r: (coverage(c, r), -len(r.words)))
    score = round(coverage(c, best), 2)

    reversed_roles = any(
        (obj, action, subject) in best.roles
        for subject, action, obj in c.roles
    )
    if reversed_roles and score >= TOPIC_AT:
        return ClaimVerdict(text, UNSUPPORTED, score, best.text,
                            "the reference assigns this action to the opposite subject")

    temporal_reversal = (
        ("within" in c.temporal and "after" not in c.temporal
         and "after" in best.temporal and "within" not in best.temporal)
        or ("after" in c.temporal and "within" not in c.temporal
            and "within" in best.temporal and "after" not in best.temporal)
    )
    if temporal_reversal and len(c.words & best.words) >= 2:
        return ClaimVerdict(text, CONTRADICTED, score, best.text,
                            "the time relation conflicts with the reference")

    if score >= TOPIC_AT:
        conflict = _number_conflict(c, best)
        if conflict:
            return ClaimVerdict(text, CONTRADICTED, score, best.text, conflict)
        claim_negates_ref = bool(c.words & best.negated_words)
        ref_negates_claim = bool(c.negated_words & best.words)
        if claim_negates_ref != ref_negates_claim and score >= NEG_CONTRA_AT:
            reason = ("the claim asserts what the reference explicitly denies"
                      if claim_negates_ref else "the claim denies what the reference states")
            return ClaimVerdict(text, CONTRADICTED, score, best.text,
                                reason)

    # One shared word is not "partial support" (e.g. "we ship to Mars" vs a shipping policy).
    matched = len(c.words & best.words) + len(c.nums & best.nums)
    can_be_partial = score >= PARTIAL_AT and matched >= 2

    if c.broad_customer_scope and not c.us_scope and best.us_scope and matched >= 2:
        return ClaimVerdict(text, PARTIAL, score, best.text,
                            "the reference supports this only for US customers, not the broader scope")

    unverified = [f for f in c.facts if not _fact_ok(f, best.facts, best.ranges)
                  and not _fact_ok(f, all_facts)]
    if unverified:
        nums = ", ".join(f"{v:g}" for v, _ in unverified)
        verdict = PARTIAL if can_be_partial else UNSUPPORTED
        return ClaimVerdict(text, verdict, score, best.text, f"number(s) not in the reference: {nums}")

    if score >= SUPPORT_AT and matched >= 2:
        return ClaimVerdict(text, SUPPORTED, score, best.text, "all key terms found in one reference clause")
    if can_be_partial:
        return ClaimVerdict(text, PARTIAL, score, best.text, "only part of the claim is in the reference")
    doc_cov = len(c.words & vocab) / len(c.words) if c.words else 1.0
    if score < OFF_TOPIC_BELOW and doc_cov < OFF_TOPIC_BELOW:
        return ClaimVerdict(text, OFF_TOPIC, score, None, "shares almost no vocabulary with the reference")
    return ClaimVerdict(text, UNSUPPORTED, score, best.text if score else None,
                        "not stated in the reference")


def _is_requirement(r: Info) -> bool:
    return bool(r.facts or r.ranges or r.negated or r.raw & REQUIREMENT_WORDS)


def _omissions(ref, claim_infos, question) -> list:
    """Requirement-like reference clauses relevant to the question that the answer never covers.
    Needs a question: without one, "relevant" is a guess and the output is mostly noise."""
    if not question:
        return []
    q = analyze(question)
    ans = Info(text="", words=set().union(*(c.words for c in claim_infos)) if claim_infos else set(),
               nums=set().union(*(c.nums for c in claim_infos)) if claim_infos else set())
    out = []
    for r in ref:
        if _is_requirement(r) and q.words & r.words and coverage(r, ans) < OMISSION_COVERED_AT:
            out.append({"fact": r.text, "why": "relevant to the question but not covered by the answer"})
    return out


def _overall(vs) -> str:
    real = [v for v in vs if v.verdict != NON_CLAIM]
    if not real:
        return "NO_CLAIMS"
    kinds = {v.verdict for v in real}
    if CONTRADICTED in kinds:
        return "CONTRADICTS_REFERENCE"
    if kinds == {SUPPORTED}:
        return "GROUNDED"
    if not kinds & {SUPPORTED, PARTIAL}:
        return "UNGROUNDED"
    return "MIXED"


def render(report: Report) -> str:
    lines = [f"overall: {report.overall}"]
    for c in report.claims:
        lines.append(f"  [{c.verdict}] {c.claim}")
        if c.verdict != NON_CLAIM:
            lines.append(f"      why: {c.reason} (score {c.score})")
            if c.evidence:
                lines.append(f"      reference: {c.evidence}")
    for o in report.omissions:
        lines.append(f"  [MISSING] {o['fact']}")
    return "\n".join(lines)


def run_cases(path: Path, verbose: bool = True) -> int:
    """Run the bundled examples; return the number of mismatches against expectations."""
    spec = json.loads(path.read_text())
    reference = (path.parent / spec["reference_file"]).read_text()
    bad = 0
    for case in spec["cases"]:
        rep = check(case.get("reference", reference), case["answer"], case.get("question"))
        got = [c.verdict for c in rep.claims if c.verdict != NON_CLAIM]
        problems = []
        if got != case["expected"]:
            problems.append(f"verdicts {got} != expected {case['expected']}")
        if rep.overall != case["expected_overall"]:
            problems.append(f"overall {rep.overall} != expected {case['expected_overall']}")
        for frag in case.get("expected_missing_contains", []):
            if not any(frag in o["fact"] for o in rep.omissions):
                problems.append(f"expected a missing-fact flag containing {frag!r}")
        bad += bool(problems)
        if verbose:
            print(f"\n== {case['name']}: {'OK' if not problems else 'MISMATCH'}")
            print(render(rep))
            for p in problems:
                print("  !!", p)
    if verbose:
        print(f"\n{len(spec['cases']) - bad}/{len(spec['cases'])} cases match expectations")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check which parts of an answer a reference document supports.")
    ap.add_argument("-r", "--reference", help="path to the reference document")
    ap.add_argument("-a", "--answer", help="path to the AI answer ('-' for stdin)")
    ap.add_argument("-q", "--question", help="customer question; enables missing-fact detection")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args(argv)

    if not args.reference and not args.answer:
        return 1 if run_cases(Path(__file__).with_name("cases.json")) else 0
    if not (args.reference and args.answer):
        ap.error("give both --reference and --answer (or neither to run the examples)")
    reference = Path(args.reference).read_text()
    answer = sys.stdin.read() if args.answer == "-" else Path(args.answer).read_text()
    report = check(reference, answer, args.question)
    print(json.dumps(report.to_dict(), indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
