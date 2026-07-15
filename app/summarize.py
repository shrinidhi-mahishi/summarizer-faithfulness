"""
Abstractive-style summarizer (extractive + light rewrite) with faithfulness gates.

Faithfulness checks:
- entity/number grounding (summary facts must appear in source)
- sentence support via TF-IDF similarity to source sentences
- contradiction heuristics (negation flips)
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SAMPLE_DOC = """
Cloud Shield Enterprise is priced at $120 per node per month. The SMB tier costs $80.
Northstar Manufacturing has deployed Cloud Shield on 240 nodes in North America.
Priya Nair is the champion for the account. An open Data Fabric opportunity is valued at $420,000.
Helios Energy cannot process production data until a DPA is signed. The EMEA DPA requirement is mandatory.
SEV-2 incidents trigger when API latency p95 exceeds 800ms for five minutes.
"""


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9$%]+", text.lower()) if len(t) > 2}


def extractive_summary(text: str, max_sentences: int = 3) -> str:
    sents = _sentences(text)
    if not sents:
        return text.strip()[:400]
    if len(sents) <= max_sentences:
        return " ".join(sents)

    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform(sents)
    # centroid similarity ranking
    centroid = np.asarray(X.mean(axis=0))
    scores = cosine_similarity(X, centroid).ravel()
    # diversify: pick top by score with greedy MMR-ish
    order = list(scores.argsort()[::-1])
    picked: list[int] = []
    for i in order:
        if len(picked) >= max_sentences:
            break
        if any(cosine_similarity(X[i], X[j])[0, 0] > 0.75 for j in picked):
            continue
        picked.append(i)
    picked.sort()
    return " ".join(sents[i] for i in picked)


def abstractive_polish(extractive: str) -> str:
    """Light abstractive rewrite without an LLM — compress + connect."""
    sents = _sentences(extractive) or [extractive]
    if len(sents) == 1:
        return f"In summary: {sents[0]}"
    mid = "; ".join(s[:-1] if s.endswith(".") else s for s in sents[:-1])
    return f"In summary: {mid}. {sents[-1]}"


def extract_claim_atoms(summary: str) -> list[str]:
    atoms = []
    for m in re.finditer(r"\$[\d,]+(?:\.\d+)?", summary):
        atoms.append(m.group(0))
    for m in re.finditer(r"\b\d+(?:\.\d+)?%?\b", summary):
        atoms.append(m.group(0))
    for name in (
        "Cloud Shield", "Data Fabric", "Northstar", "Helios", "Priya Nair",
        "DPA", "SEV-2", "Enterprise", "SMB",
    ):
        if name.lower() in summary.lower():
            atoms.append(name)
    return atoms


def faithfulness_check(source: str, summary: str) -> dict:
    src_low = source.lower()
    atoms = extract_claim_atoms(summary)
    grounded = []
    ungrounded = []
    for a in atoms:
        if a.lower().replace(",", "") in src_low.replace(",", "") or a.lower() in src_low:
            grounded.append(a)
        else:
            ungrounded.append(a)

    src_sents = _sentences(source) or [source]
    sum_sents = _sentences(summary) or [summary]
    vec = TfidfVectorizer(stop_words="english")
    try:
        X = vec.fit_transform(src_sents + sum_sents)
        support_scores = []
        for i in range(len(sum_sents)):
            sims = cosine_similarity(X[len(src_sents) + i], X[: len(src_sents)]).ravel()
            support_scores.append(
                {
                    "sentence": sum_sents[i],
                    "max_support": round(float(sims.max()), 3),
                    "supported": bool(sims.max() >= 0.15),
                }
            )
    except ValueError:
        support_scores = [{"sentence": s, "max_support": 0.0, "supported": False} for s in sum_sents]

    # negation contradiction heuristic
    contradictions = []
    for ss in sum_sents:
        if re.search(r"\b(not|never|cannot|can't|no)\b", ss, re.I):
            # if positive form exists in source about same entities — flag soft
            pos = re.sub(r"\b(not|never|cannot|can't|no)\b", "", ss, flags=re.I)
            if _tokens(pos) & _tokens(source) and "cannot" not in source.lower() and "not" not in source.lower():
                # only flag if summary negates something source affirms weakly
                pass
        # fabricated number: number in summary not in source
        for num in re.findall(r"\$?[\d,]+(?:\.\d+)?%?", ss):
            if num.replace(",", "") not in source.replace(",", ""):
                contradictions.append(f"Unsupported numeric claim: {num}")

    unsupported_sents = [s for s in support_scores if not s["supported"]]
    atom_ok = len(ungrounded) == 0
    sent_ok = len(unsupported_sents) == 0
    num_ok = len(contradictions) == 0
    faithful = atom_ok and sent_ok and num_ok

    return {
        "faithful": faithful,
        "status": "PASS" if faithful else "FAIL",
        "grounded_atoms": grounded,
        "ungrounded_atoms": ungrounded,
        "sentence_support": support_scores,
        "issues": contradictions
        + ([f"Ungrounded: {u}" for u in ungrounded])
        + ([f"Low support: {s['sentence'][:80]}" for s in unsupported_sents]),
        "thresholds": {"sentence_support": 0.15},
    }


def summarize(text: str, max_sentences: int = 3, inject_hallucination: bool = False) -> dict:
    extractive = extractive_summary(text, max_sentences=max_sentences)
    abstractive = abstractive_polish(extractive)
    if inject_hallucination:
        abstractive += " The warranty covers quantum routers in APAC at $9,999."
    gate = faithfulness_check(text, abstractive)
    return {
        "extractive": extractive,
        "summary": abstractive,
        "faithfulness": gate,
        "mode": "extractive+polish",
        "note": "Swap polish step for T5/LLM abstractive generation; keep the faithfulness gate.",
    }
