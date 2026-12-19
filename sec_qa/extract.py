"""LLM extraction of revenue, guidance, and risk factors into validated JSON."""
import logging
import re

from pydantic import BaseModel, Field, ValidationError
from langchain_openai import ChatOpenAI

from .config import CHAT_MODEL
from .store import search


class RevenueFigure(BaseModel):
    period: str = Field(description="Fiscal period, e.g. 'FY2025' or 'Q2 2025'")
    amount_usd_millions: float
    evidence: str = Field(description="Short verbatim quote supporting the figure")


class Guidance(BaseModel):
    metric: str
    statement: str
    evidence: str


class RiskFactor(BaseModel):
    title: str
    summary: str = Field(max_length=400)


class FilingExtraction(BaseModel):
    ticker: str
    revenue: list[RevenueFigure] = []
    guidance: list[Guidance] = []
    risk_factors: list[RiskFactor] = Field(default=[], max_length=10)


log = logging.getLogger(__name__)

_NUM = re.compile(r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|thousand|bn|b|m|k)?\b",
                 re.IGNORECASE)
_SCALE = {"trillion": 1e6, "billion": 1e3, "bn": 1e3, "b": 1e3, "million": 1.0, "m": 1.0,
          "thousand": 1e-3, "k": 1e-3}


def _norm(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def evidence_is_verbatim(evidence: str, passages: str) -> bool:
    """True if the (whitespace/case-normalized) evidence quote appears in the passages."""
    ev = _norm(evidence)
    return bool(ev) and ev in _norm(passages)


def amounts_in_evidence(evidence: str, default_scale: float | None = None) -> list[float]:
    """Numbers in an evidence quote, converted to USD millions.

    Numbers with a scale word ("$391.0 billion") are converted; bare numbers use
    ``default_scale`` and are skipped when it is None.
    """
    out = []
    for m in _NUM.finditer(evidence):
        value = float(m.group(1).replace(",", ""))
        scale = _SCALE.get((m.group(2) or "").lower(), default_scale)
        if scale is not None:
            out.append(value * scale)
    return out


def amount_supported(amount: float, evidence: str, rel_tol: float = 0.01) -> bool:
    """True if ``amount`` (USD millions) matches a figure in ``evidence``.

    Bare numbers are tried as millions and as thousands (statements are usually
    reported "in millions" or "in thousands").
    """
    candidates = []
    for scale in (1.0, 1e-3):
        candidates += amounts_in_evidence(evidence, default_scale=scale)
    return any(abs(c - amount) <= rel_tol * max(abs(amount), 1e-9) for c in candidates)


def validate_grounding(result: "FilingExtraction", passages: str) -> "FilingExtraction":
    """Drop items whose evidence is not verbatim in the passages, or whose revenue
    amount is not backed by a number in its evidence."""
    revenue = []
    for r in result.revenue:
        if not evidence_is_verbatim(r.evidence, passages):
            log.warning("dropping revenue %s: evidence not found in passages", r.period)
        elif not amount_supported(r.amount_usd_millions, r.evidence):
            log.warning("dropping revenue %s: amount not supported by evidence", r.period)
        else:
            revenue.append(r)
    guidance = []
    for g in result.guidance:
        if evidence_is_verbatim(g.evidence, passages):
            guidance.append(g)
        else:
            log.warning("dropping guidance %r: evidence not found in passages", g.metric)
    return result.model_copy(update={"revenue": revenue, "guidance": guidance})


PROMPT = (
    "Extract structured data for {ticker} strictly from the passages below. "
    "Only include revenue figures, forward guidance, and risk factors that are explicitly "
    "stated; leave lists empty rather than guessing. Convert revenue to USD millions. "
    "Evidence must be a verbatim quote.\n\n{passages}"
)


def extract_company(ticker: str, retries: int = 2) -> FilingExtraction:
    queries = ["total revenue net sales fiscal year", "guidance outlook expect next quarter",
               "principal risk factors"]
    seen, hits = set(), []
    for q in queries:
        for h in search(f"{ticker} {q}", k=6, tickers=[ticker]):
            if h["chunk_id"] not in seen:
                seen.add(h["chunk_id"])
                hits.append(h)
    passages = "\n\n".join(f"({h['doc_type']} {h['period']} {h['section']})\n{h['text']}"
                           for h in hits)
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0, max_retries=5).with_structured_output(FilingExtraction)
    last: Exception | None = None
    for _ in range(retries + 1):
        try:
            result = llm.invoke(PROMPT.format(ticker=ticker, passages=passages))
            parsed = FilingExtraction.model_validate(result)  # schema-validated
            return validate_grounding(parsed, passages)  # evidence-grounded
        except ValidationError as e:
            last = e
    raise RuntimeError(f"extraction for {ticker} failed validation") from last
