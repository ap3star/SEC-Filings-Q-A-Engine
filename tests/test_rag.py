from sec_qa.rag import detect_tickers, format_passages, parse_citations
from sec_qa.store import build_query


def test_detect_tickers_by_name_and_symbol():
    assert detect_tickers("What did Apple say about NVDA supply?") == ["AAPL", "NVDA"]
    assert detect_tickers("What is inflation?") == []


def test_parse_citations_ignores_out_of_range():
    assert parse_citations("Revenue grew [1][3] and [9].", 3) == [1, 3]


def test_build_query_applies_filters_to_both_legs():
    q = build_query("risk", [0.1], 5, tickers=["AAPL"], doc_type="10-K")
    assert q["knn"]["filter"] == q["query"]["bool"]["filter"]
    assert len(q["knn"]["filter"]) == 2


def test_format_passages_numbers_from_one():
    hit = dict(ticker="A", doc_type="10-K", period="FY1", section="Item 1", text="x")
    assert format_passages([hit]).startswith("[1] (A 10-K FY1 Item 1)")


def test_detect_tickers_aliases_and_case():
    assert detect_tickers("How does Google compare with Facebook?") == ["GOOGL", "META"]
    assert detect_tickers("What are J&J's litigation risks?") == ["JNJ"]
    assert detect_tickers("Exxon vs Chevron capex") == ["XOM", "CVX"]


def test_detect_tickers_ignores_lowercase_symbols_and_substrings():
    assert detect_tickers("what is v and why ba or ko") == []
    assert detect_tickers("Tell me about metaphors and visas") == []
    assert detect_tickers("BA deliveries and the KO dividend") == ["KO", "BA"]


def test_detect_periods_formats():
    from sec_qa.rag import detect_periods
    assert detect_periods("Apple Q2 2025 guidance") == ["2025Q2"]
    assert detect_periods("revenue in FY2024 vs 2025Q1") == ["2025Q1", "FY2024"]
    assert detect_periods("fiscal year 2023 risks") == ["FY2023"]
    assert detect_periods("What are the risks?") == []


def test_detect_doc_type():
    from sec_qa.rag import detect_doc_type
    assert detect_doc_type("What did management say on the earnings call?") == "transcript"
    assert detect_doc_type("Summarize risk factors in the 10-K") == "10-K"
    assert detect_doc_type("10-K vs earnings call tone") is None
    assert detect_doc_type("What is revenue?") is None


def test_build_query_period_filter():
    q = build_query("x", [0.1], 5, periods=["FY2024"])
    assert {"terms": {"period": ["FY2024"]}} in q["query"]["bool"]["filter"]


def _fake_search(calls):
    def fn(question, k=8, tickers=None, doc_type=None, periods=None):
        calls.append((k, tickers, doc_type, periods))
        t = (tickers or ["ALL"])[0]
        return [{"ticker": t, "text": f"{t}-{i}"} for i in range(k)]
    return fn


def test_retrieve_balances_multi_company_questions():
    from sec_qa.rag import retrieve
    calls = []
    hits = retrieve("Compare Apple and Microsoft risks", k=6, search_fn=_fake_search(calls))
    assert [c[1] for c in calls] == [["AAPL"], ["MSFT"]]
    assert [h["ticker"] for h in hits] == ["AAPL", "MSFT"] * 3


def test_retrieve_single_company_and_filter_fallback():
    from sec_qa.rag import retrieve
    calls = []
    inner = _fake_search(calls)

    def fn(question, **kw):
        return [] if kw.get("doc_type") else inner(question, **kw)

    hits = retrieve("Apple earnings call outlook", k=4, search_fn=fn)
    assert len(hits) == 4 and calls[-1][1] == ["AAPL"] and calls[-1][2] is None


def test_detect_sections():
    from sec_qa.rag import detect_sections
    assert detect_sections("What risk factors does Apple disclose?") == ["Item 1A"]
    assert detect_sections("Legal proceedings for Pfizer?") == ["Item 3"]
    assert detect_sections("What does MD&A say drove changes in revenue?") == ["Item 7"]
    assert detect_sections("Apple risks on the earnings call") == []
    assert detect_sections("What is the dividend?") == []


def test_rerank_by_section_is_soft_and_stable():
    from sec_qa.rag import rerank_by_section
    hits = [{"section": s, "n": i} for i, s in enumerate(["Item 7", "Item 1A", "Item 8", "Item 1A"])]
    out = rerank_by_section(hits, ["Item 1A"], 3)
    assert [h["n"] for h in out] == [1, 3, 0]
    assert rerank_by_section(hits, [], 2) == hits[:2]


def test_retrieve_promotes_wanted_section():
    from sec_qa.rag import retrieve
    calls = []

    def fake(q, k=8, **kw):
        calls.append(k)
        return [{"section": "Item 7", "text": "a"}, {"section": "Item 1A", "text": "b"}][:k]

    out = retrieve("What risk factors does Apple disclose?", k=1, search_fn=fake)
    assert calls == [2] and out[0]["section"] == "Item 1A"


def test_parse_scores():
    from sec_qa.rag import parse_scores
    assert parse_scores("Scores: [3, 9, 1.5]", 3) == [3.0, 9.0, 1.5]
    assert parse_scores("[1, 2]", 3) is None
    assert parse_scores("no json", 2) is None
    assert parse_scores('["a", "b"]', 2) is None


def test_rerank_orders_by_score_stably_and_truncates():
    from sec_qa.rag import rerank
    hits = [{"text": t} for t in "abcd"]
    out = rerank("q", hits, 3, score_fn=lambda q, h: [1, 9, 9, 5])
    assert [h["text"] for h in out] == ["b", "c", "d"]


def test_rerank_falls_back_on_error_or_bad_scores():
    from sec_qa.rag import rerank
    hits = [{"text": t} for t in "abc"]

    def boom(q, h):
        raise RuntimeError("api down")
    assert [h["text"] for h in rerank("q", hits, 2, score_fn=boom)] == ["a", "b"]
    assert [h["text"] for h in rerank("q", hits, 2, score_fn=lambda q, h: [1])] == ["a", "b"]
    assert [h["text"] for h in rerank("q", hits, 2, score_fn=lambda q, h: None)] == ["a", "b"]
