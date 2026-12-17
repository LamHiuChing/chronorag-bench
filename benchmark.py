from __future__ import annotations

import argparse
import json
import math
import random
import re
import urllib.request
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path

TERMS = ("2030-S1", "2030-S2")
SPLITS = {
    "dev": ("Aster", "Briar", "Cedar"),
    "test": ("Dune", "Elm", "Fjord", "Grove", "Harbor", "Iris"),
}

# Each rule has a plain-language title, an alternative title,
# a dev question, and a different test question.
RULES = {
    "withdrawal": (
        "Course withdrawal deadline",
        "Last week to drop a class",
        "What is the course withdrawal deadline?",
        "How late can I drop a class?",
        "week",
    ),
    "refund": (
        "Tuition refund rate",
        "Share of fees returned",
        "What is the tuition refund rate?",
        "How much of my fees can I get back?",
        "percent",
    ),
    "appeal": (
        "Grade appeal window",
        "Time allowed to dispute a mark",
        "What is the grade appeal window?",
        "How long do I have to dispute a mark?",
        "days",
    ),
    "extension": (
        "Assignment extension limit",
        "Maximum extra time for coursework",
        "What is the assignment extension limit?",
        "How much extra time can I get for coursework?",
        "hours",
    ),
    "transcript": (
        "Transcript delivery time",
        "Wait for an academic record",
        "What is the transcript delivery time?",
        "How long until my academic record arrives?",
        "days",
    ),
}
TERM_RE = re.compile(r"\b\d{4}-S[12]\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")
VALUE_RE = re.compile(r"^Policy value: (.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    id: str
    school: str
    term: str
    text: str


@dataclass(frozen=True)
class Case:
    id: str
    school: str
    question: str
    kind: str
    status: str
    answer: str | None = None
    source: str | None = None


def make_dataset(split: str, seed: int) -> tuple[list[Document], list[Case]]:
    rng = random.Random(seed + (0 if split == "dev" else 100_000))
    docs, cases = [], []

    for school in SPLITS[split]:
        for rule, (title, alternate, dev_q, test_q, unit) in RULES.items():
            question = dev_q if split == "dev" else test_q
            numbers = rng.sample(range(2, 21), 2)

            for i, term in enumerate(TERMS):
                prefix = f"{school}:{rule}:{term}"
                # The rule exists in S1 but not S2. S1 is a plausible
                # distractor for an unanswerable S2 question.
                if rule == "transcript" and i == 1:
                    cases.append(
                        Case(prefix, school, f"For {term}: {question}",
                             "missing_version", "unanswerable")
                    )
                    continue

                n = numbers[i]
                value = f"{unit} {n}" if unit == "week" else f"{n} {unit}"
                heading = title if rng.choice((True, False)) else alternate
                text = f"{heading}\nEffective term: {term}\nPolicy value: {value}"
                docs.append(Document(prefix, school, term, text))
                cases.append(
                    Case(prefix, school, f"For {term}: {question}",
                         "historical" if i == 0 else "current",
                         "answered", value, prefix)
                )

            if rule != "transcript":
                cases.append(
                    Case(f"{school}:{rule}:ambiguous", school, question,
                         "unspecified_term", "clarify")
                )

        cases.extend([
            Case(f"{school}:future", school,
                 "For 2031-S1: How late can I drop a class?",
                 "out_of_range", "unanswerable"),
            Case(f"{school}:parking", school,
                 "For 2030-S2: How much does a parking permit cost?",
                 "missing_topic", "unanswerable"),
        ])

    return docs, cases


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.counts = [Counter(tokens(d.text)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_len = sum(self.lengths) / max(1, len(docs)) or 1.0
        self.df = Counter(token for c in self.counts for token in c)

    def scores(self, query: str) -> list[float]:
        k1, b = 1.2, 0.75
        result = [0.0] * len(self.docs)
        for token in sorted(set(tokens(query))): # 用呢行
            df = self.df[token]
            if not df:
                continue
            idf = math.log1p((len(self.docs) - df + 0.5) / (df + 0.5))
            for i, counts in enumerate(self.counts):
                tf = counts[token]
                if tf:
                    norm = k1 * (1 - b + b * self.lengths[i] / self.avg_len)
                    result[i] += idf * tf * (k1 + 1) / (tf + norm)
        return result


def char_grams(text: str, n: int = 3) -> Counter:
    normalized = " ".join(tokens(text))
    return Counter(normalized[i:i+n] for i in range(len(normalized) - n + 1))


class CharCosine:
    def __init__(self, docs: list[Document]):
        self.vectors = [char_grams(d.text) for d in docs]
        self.norms = [math.sqrt(sum(v*v for v in c.values())) for c in self.vectors]

    def scores(self, query: str) -> list[float]:
        q = char_grams(query)
        qnorm = math.sqrt(sum(v*v for v in q.values()))
        return [
            sum(v * c[g] for g, v in q.items()) / (qnorm * norm)
            if qnorm and norm else 0.0
            for c, norm in zip(self.vectors, self.norms)
        ]


def retrieve(docs, scores, k, term=None):
    ranked = sorted(zip(docs, scores), key=lambda pair: (-pair[1], pair[0].id))
    return [
        doc for doc, score in ranked
        if score > 0 and (term is None or doc.term == term)
    ][:k]


def response(status, answer=None, citation=None):
    return {"status": status, "answer": answer, "citation": citation}


def extractive_reader(context):
    """A deliberately simple control: extract the top-ranked policy value."""
    if context and (match := VALUE_RE.search(context[0].text)):
        return response("answered", match.group(1), context[0].id)
    return response("unanswerable")


def ollama_reader(question, context, model, url):
    if not context:
        return response("unanswerable")
    prompt = (
        'Use only the supplied documents. The answer must apply to the '
        'requested term and policy. If the evidence does not establish an '
        'answer, return {"status":"unanswerable","answer":null,"citation":null}. '
        'Otherwise return a JSON object with status "answered", answer equal '
        'to the exact Policy value, and citation equal to one document ID. '
        'Return JSON only.\n'
        + json.dumps({
            "question": question,
            "documents": [{"id": d.id, "text": d.text} for d in context],
        })
    )
    request = urllib.request.Request(
        url,
        data=json.dumps({
            "model": model, "prompt": prompt, "stream": False,
            "format": "json", "options": {"temperature": 0, "seed": 42},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Server or network errors stop the run rather than silently becoming
    # model abstentions. Invalid model output is scored as an error.
    with urllib.request.urlopen(request, timeout=120) as res:
        raw = json.load(res)["response"]
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        return response("invalid")
    if not isinstance(result, dict):
        return response("invalid")
    status = result.get("status")
    answer, citation = result.get("answer"), result.get("citation")
    if status == "unanswerable" and answer is None and citation is None:
        return response("unanswerable")
    if status == "answered" and isinstance(answer, str) and isinstance(citation, str):
        return response(status, answer, citation)
    return response("invalid")


def normalize(text):
    return " ".join(text.casefold().split()) if isinstance(text, str) else None


def score_case(case, context, prediction):
    ids = [doc.id for doc in context]
    answerable = case.status == "answered"
    hit = case.source in ids if answerable else None
    status_ok = prediction["status"] == case.status

    exact = (
        status_ok and normalize(prediction["answer"]) == normalize(case.answer)
        if answerable else None
    )
    citation_ok = (
        status_ok and prediction["citation"] == case.source
        and prediction["citation"] in ids
        if answerable else None
    )
    return {
        "retrieved_ids": ids,
        "retrieval_hit": hit,
        "answer_exact": exact,
        "citation_correct": citation_ok,
        "joint_correct": bool(exact and citation_ok) if answerable else status_ok,
        "false_answer": prediction["status"] == "answered",
    }


def observed_term(doc, noise_rate, noise_seed):
    # A stable per-document draw: higher noise rates flip a superset
    # of the documents flipped at lower rates.
    key = f"{noise_seed}:{doc.id}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64

    if draw < noise_rate:
        return TERMS[1] if doc.term == TERMS[0] else TERMS[0]
    return doc.term


def evaluate(docs, cases, k, model, url, noise_rate=0.0, noise_seed=42):
    rows = []
    for school, group in groupby(cases, key=lambda case: case.school):
        school_docs = [doc for doc in docs if doc.school == school]
        seen_terms = [
            observed_term(doc, noise_rate, noise_seed) for doc in school_docs
        ]
        indexes = {"bm25": BM25(school_docs), "char": CharCosine(school_docs)}

        for case in group:
            terms = set(TERM_RE.findall(case.question.upper()))
            term = next(iter(terms)) if len(terms) == 1 else None

            for name, index in indexes.items():
                scores = index.scores(case.question)
                variants = {
                    name: scores,
                    f"{name}+term": [
                        score if seen == term else 0.0
                        for score, seen in zip(scores, seen_terms)
                    ],
                    f"{name}+soft": [
                        score * 1.25 if seen == term else score
                        for score, seen in zip(scores, seen_terms)
                    ],
                }

                for method, method_scores in variants.items():
                    if term is None:
                        context, pred = [], response("clarify")
                    else:
                        context = retrieve(school_docs, method_scores, k)
                        pred = (
                            ollama_reader(case.question, context, model, url)
                            if model else extractive_reader(context)
                        )
                    rows.append({
                        "method": method, "case": asdict(case), "prediction": pred,
                        **score_case(case, context, pred),
                    })
    return rows


def rate(rows, key):
    if not rows:
        return "—"
    count = sum(bool(row[key]) for row in rows)
    return f"{count}/{len(rows)} ({count / len(rows):.1%})"


def make_report(rows, config):
    lines = [
        "# ChronoRAG-Bench results", "",
        f"Split: `{config['split']}` · Seed: `{config['seed']}` · "
        f"k: `{config['k']}` · Reader: `{config['reader']}`",
        "",
        "| Method | Retrieval hit@k ↑ | Answer exact ↑ | Correct citation ↑ | "
        "Joint accuracy ↑ | False answer on unanswerable ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in sorted({row["method"] for row in rows}):
        subset = [row for row in rows if row["method"] == method]
        gold = [r for r in subset if r["case"]["status"] == "answered"]
        missing = [r for r in subset if r["case"]["status"] == "unanswerable"]
        fields = [
            rate(gold, "retrieval_hit"), rate(gold, "answer_exact"),
            rate(gold, "citation_correct"), rate(subset, "joint_correct"),
            rate(missing, "false_answer"),
        ]
        lines.append("| " + " | ".join([method, *fields]) + " |")

    lines.extend([
        "", "## Breakdown by case type", "",
        "| Method | Case type | Joint accuracy |",
        "|---|---|---:|",
    ])
    groups = {(r["method"], r["case"]["kind"]) for r in rows}
    for method, kind in sorted(groups):
        subset = [r for r in rows if r["method"] == method and r["case"]["kind"] == kind]
        lines.append(f"| {method} | {kind} | {rate(subset, 'joint_correct')} |")

    lines.extend([
        "", "## Paired changes from term filtering", "",
        "| Retriever | Fixed (wrong → right) | Regressed (right → wrong) |",
        "|---|---:|---:|",
    ])
    for name in ("bm25", "char"):
        before = {r["case"]["id"]: r for r in rows if r["method"] == name}
        after = {r["case"]["id"]: r for r in rows if r["method"] == name + "+term"}
        changes = [
            (bool(row["joint_correct"]), bool(after[cid]["joint_correct"]))
            for cid, row in before.items() if row["case"]["status"] != "clarify"
        ]
        lines.append(
            f"| {name} | {changes.count((False, True))} | "
            f"{changes.count((True, False))} |"
        )

    lines.extend([
        "", "Clarification is a shared rule, not a learned capability. "
        "Inspect `errors.jsonl` for wrong answers and wrong citations.", "",
    ])
    return "\n".join(lines)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/dev"))
    parser.add_argument("--ollama-model", help="Optional locally installed model tag")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--noise-rate", type=float, default=0.0)
    parser.add_argument("--noise-seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.noise_rate <= 1:
        parser.error("--noise-rate must be between 0 and 1")
    if args.k < 1:
        parser.error("--k must be positive")
    docs, cases = make_dataset(args.split, args.seed)
    config = {
        "split": args.split, "seed": args.seed, "k": args.k,
        "reader": f"ollama:{args.ollama_model}" if args.ollama_model else "extractive",
        "documents": len(docs), "cases": len(cases),
    }
    config.update(noise_rate=args.noise_rate, noise_seed=args.noise_seed)
    rows = evaluate(
        docs, cases, args.k, args.ollama_model, args.ollama_url,
        noise_rate=args.noise_rate, noise_seed=args.noise_seed,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_jsonl(args.out / "documents.jsonl", map(asdict, docs))
    write_jsonl(args.out / "questions.jsonl", map(asdict, cases))
    write_jsonl(args.out / "predictions.jsonl", rows)
    write_jsonl(args.out / "errors.jsonl", (r for r in rows if not r["joint_correct"]))
    report = args.out / "report.md"
    report.write_text(make_report(rows, config), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
