import pytest
from pydantic import ValidationError

from sec_qa.extract import FilingExtraction


def test_valid_extraction_roundtrips_to_json():
    e = FilingExtraction.model_validate({
        "ticker": "AAPL",
        "revenue": [{"period": "FY2025", "amount_usd_millions": 391035.0, "evidence": "x"}],
    })
    assert FilingExtraction.model_validate_json(e.model_dump_json()) == e


def test_invalid_amount_rejected():
    with pytest.raises(ValidationError):
        FilingExtraction.model_validate(
            {"ticker": "A", "revenue": [{"period": "FY1", "amount_usd_millions": "lots",
                                         "evidence": "x"}]})


def test_too_many_risks_rejected():
    risks = [{"title": str(i), "summary": "s"} for i in range(11)]
    with pytest.raises(ValidationError):
        FilingExtraction.model_validate({"ticker": "A", "risk_factors": risks})


from sec_qa.extract import (amount_supported, amounts_in_evidence, evidence_is_verbatim,
                            validate_grounding)

PASSAGES = "Total net sales were $391.0 billion\nfor fiscal 2024.  Services grew."


def test_evidence_verbatim_ignores_whitespace_and_case():
    assert evidence_is_verbatim("total net sales were $391.0 billion for fiscal 2024", PASSAGES)
    assert not evidence_is_verbatim("net sales were $500 billion", PASSAGES)
    assert not evidence_is_verbatim("", PASSAGES)


def test_amounts_scale_words_and_bare_numbers():
    assert amounts_in_evidence("$391.0 billion") == [391000.0]
    assert amounts_in_evidence("revenue of 1,234 million") == [1234.0]
    assert amounts_in_evidence("Net sales 391,035") == []
    assert amounts_in_evidence("Net sales 391,035", default_scale=1.0) == [391035.0]


def test_amount_supported_tolerance_and_units():
    assert amount_supported(391000.0, "$391.0 billion")
    assert amount_supported(391035.0, "Net sales 391,035")
    assert amount_supported(391.035, "Net sales 391,035")  # reported in thousands
    assert not amount_supported(500000.0, "$391.0 billion")


def test_validate_grounding_drops_unsupported_items():
    e = FilingExtraction.model_validate({
        "ticker": "AAPL",
        "revenue": [
            {"period": "FY2024", "amount_usd_millions": 391000,
             "evidence": "Total net sales were $391.0 billion"},
            {"period": "FY2023", "amount_usd_millions": 383000,
             "evidence": "net sales were $383 billion"},
            {"period": "FY2022", "amount_usd_millions": 999,
             "evidence": "Total net sales were $391.0 billion"},
        ],
        "guidance": [{"metric": "m", "statement": "s", "evidence": "invented quote"}],
    })
    out = validate_grounding(e, PASSAGES)
    assert [r.period for r in out.revenue] == ["FY2024"]
    assert out.guidance == []
