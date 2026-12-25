"""Retrieve passages and answer with inline [n] citations."""
import json
import logging
import re

from langchain_openai import ChatOpenAI

from .companies import COMPANIES
from .config import CHAT_MODEL, RERANK
from .store import search

SYSTEM = (
    "You answer questions about public companies using ONLY the numbered passages "
    "provided. Cite every factual claim with its passage number like [1] or [2][3]. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I can't find that in the provided filings.\" Never use outside knowledge."
)


# Common alternate names, matched case-insensitively as whole words.
ALIASES = {
    "GOOGL": ["google"], "META": ["meta", "facebook"], "AMZN": ["amazon.com", "aws"],
    "JPM": ["jpmorgan", "jp morgan", "chase"], "BAC": ["bofa", "bank of america corp"],
    "GS": ["goldman"], "JNJ": ["j&j", "johnson and johnson"], "UNH": ["unitedhealth group"],
    "XOM": ["exxon", "exxonmobil"], "KO": ["coke"], "PG": ["p&g", "procter and gamble"],
    "HD": ["the home depot"], "NFLX": ["netflix inc"], "V": ["visa inc"],
    "TSLA": ["tesla motors"], "DIS": ["walt disney"], "WMT": ["wal-mart"],
}


def _contains(text: str, phrase: str, flags: int = re.IGNORECASE) -> bool:
    return re.search(rf"(?<![\w&]){re.escape(phrase)}(?![\w&])", text, flags) is not None


def detect_tickers(question: str) -> list[str]:
    """Tickers of companies mentioned by name, alias, or (uppercase) symbol.

    Symbols are matched case-sensitively and single-letter symbols are skipped so
    ordinary words ("v", "ba") don't trigger a company filter.
    """
    found = []
    for t, name in COMPANIES.items():
        names = [name, *ALIASES.get(t, [])]
        if any(_contains(question, n) for n in names) or (
                len(t) > 1 and _contains(question, t, 0)):
            found.append(t)
    return found


_QUARTER = re.compile(r"\bQ([1-4])\s*(?:FY\s*)?'?(20\d{2})\b|\b(20\d{2})\s*Q([1-4])\b", re.I)
_FY = re.compile(r"\bFY\s*'?(20\d{2})\b|\bfiscal\s+(?:year\s+)?(20\d{2})\b", re.I)
_TRANSCRIPT = re.compile(r"earnings call|transcript|prepared remarks|conference call|\bQ&A session\b", re.I)
_TENK = re.compile(r"\b10-?K\b|annual report|risk factors|\bitem\s+\d+[AB]?\b", re.I)


def detect_periods(question: str) -> list[str]:
    """Explicit period labels in the question, in index format ("2025Q2", "FY2025")."""
    found = []
    for m in _QUARTER.finditer(question):
        q, y = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
        found.append(f"{y}Q{q}")
    for m in _FY.finditer(question):
        found.append(f"FY{m.group(1) or m.group(2)}")
    return list(dict.fromkeys(found))


def detect_doc_type(question: str) -> str | None:
    """"transcript" or "10-K" when the question clearly names one source type."""
    t, k = bool(_TRANSCRIPT.search(question)), bool(_TENK.search(question))
    if t == k:
        return None
    return "transcript" if t else "10-K"


_SECTION_CUES = [
    ("Item 1A", re.compile(r"risk factors?|\brisks?\b|\bexposed to\b", re.I)),
    ("Item 3", re.compile(r"legal proceedings?|litigation|lawsuits?", re.I)),
    ("Item 7", re.compile(r"\bMD&A\b|management'?s discussion|results of operations|"
                          r"liquidity|what drove|drove changes", re.I)),
    ("Item 1", re.compile(r"\bbusiness (?:overview|model)\b|main products|"
                          r"\bsegments?\b|what does \w+ (?:do|sell)", re.I)),
]


def detect_sections(question: str) -> list[str]:
    """10-K items the question is clearly about ("Item 1A" for risk questions, ...)."""
    if detect_doc_type(question) == "transcript":
        return []
    return [item for item, rx in _SECTION_CUES if rx.search(question)]


def rerank_by_section(hits: list[dict], sections: list[str], k: int) -> list[dict]:
    """Stable-promote hits from the wanted 10-K items, then truncate to k.

    Soft preference only: other hits still fill remaining slots, so a wrong guess
    never empties the context.
    """
    if not sections:
        return hits[:k]
    want = set(sections)
    return sorted(hits, key=lambda h: h.get("section") not in want)[:k]


log = logging.getLogger(__name__)

RERANK_PROMPT = (
    "Rate how useful each passage is for answering the question, 0 (irrelevant) to 10 "
    "(directly answers). Reply with ONLY a JSON array of {n} integers, one per passage, in order."
)


def parse_scores(raw: str, n: int) -> list[float] | None:
    """Parse a JSON array of n numbers from an LLM reply; None if malformed."""
    m = re.search(r"\[[^\[\]]*\]", raw or "")
    if not m:
        return None
    try:
        vals = json.loads(m.group(0))
        if len(vals) == n and all(isinstance(v, (int, float)) for v in vals):
            return [float(v) for v in vals]
    except (ValueError, TypeError):
        pass
    return None


def llm_scores(question: str, hits: list[dict]) -> list[float] | None:
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, max_retries=5)
    passages = "\n\n".join(f"[{i}] {h['text'][:1200]}" for i, h in enumerate(hits, 1))
    msg = llm.invoke([("system", RERANK_PROMPT.format(n=len(hits))),
                      ("human", f"Question: {question}\n\nPassages:\n{passages}")])
    return parse_scores(msg.content, len(hits))


def rerank(question: str, hits: list[dict], k: int, score_fn=llm_scores) -> list[dict]:
    """Reorder candidates by LLM relevance score (stable on ties), then keep k.

    Any scorer failure or malformed reply falls back to the retrieval order.
    """
    if len(hits) <= 1:
        return hits[:k]
    try:
        scores = score_fn(question, hits)
    except Exception:  # network/API errors must never break answering
        log.warning("rerank failed; keeping retrieval order", exc_info=True)
        scores = None
    if not scores or len(scores) != len(hits):
        return hits[:k]
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [hits[i] for i in order[:k]]


def format_passages(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({h['ticker']} {h['doc_type']} {h['period']} {h['section']})\n{h['text']}"
        for i, h in enumerate(hits, 1)
    )


def parse_citations(answer: str, n_passages: int) -> list[int]:
    nums = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
    return sorted(n for n in nums if 1 <= n <= n_passages)


def retrieve(question: str, k: int = 8, search_fn=search) -> list[dict]:
    """Filtered hybrid retrieval; comparison questions get a balanced per-company quota.

    With several companies named, one plain top-k can be dominated by a single
    company, so each gets ceil(k / n) slots and the results are interleaved.
    """
    tickers = detect_tickers(question) or None
    doc_type, periods = detect_doc_type(question), detect_periods(question) or None

    sections = detect_sections(question)
    fetch = k * 2 if sections else k  # over-fetch so promotion has candidates

    def run(**kw) -> list[dict]:
        hits = []
        if doc_type or periods:
            hits = search_fn(question, doc_type=doc_type, periods=periods, **kw)
        return hits or search_fn(question, **kw)  # fall back to the plain query

    if not tickers or len(tickers) == 1:
        return rerank_by_section(run(k=fetch, tickers=tickers), sections, k)
    per = -(-k // len(tickers))
    groups = [rerank_by_section(run(k=per * 2 if sections else per, tickers=[t]), sections, per)
              for t in tickers]
    merged, seen = [], set()
    for i in range(per):
        for g in groups:
            if i < len(g) and (key := g[i].get("text")) not in seen:
                seen.add(key)
                merged.append(g[i])
    return merged[:k]


def answer_question(question: str, k: int = 8, rerank_fn=None) -> dict:
    if rerank_fn is None and RERANK:
        rerank_fn = rerank
    hits = retrieve(question, k * 2 if rerank_fn else k)
    if rerank_fn:
        hits = rerank_fn(question, hits, k)
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, max_retries=5)
    msg = llm.invoke([
        ("system", SYSTEM),
        ("human", f"Passages:\n{format_passages(hits)}\n\nQuestion: {question}"),
    ])
    answer = msg.content
    cited = parse_citations(answer, len(hits))
    return {
        "question": question,
        "answer": answer,
        "citations": [{"n": n, **{k_: hits[n - 1][k_] for k_ in
                       ("ticker", "doc_type", "period", "section", "source", "text")}}
                      for n in cited],
        "retrieved": hits,
    }
