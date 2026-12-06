"""
The financial agent's three tools, with no Claude involved.

Search tests use a temp index of small synthetic reports. Fixed vectors stand
in for the embedding model and reranking is off, so nothing downloads.
Calculation and comparison tests hand the tools passages directly, as if
search had just returned them.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag import agent_tools, document_registry, retriever, settings, vector_store
from rag.agent_tools import TOOL_DEFINITIONS, TOOLS, ToolContext, new_context, run_tool

NW_FY = "Northwind Robotics Annual Report - Fiscal Year 2024. The fiscal year ended June 30, 2024."
NW_IS = ("Income Statement Summary (USD millions)\nTotal revenue: FY2024 412.6 | FY2023 368.1\n"
         "Net income: FY2024 44.3 | FY2023 33.0")
CB_FY = "Cobalt Harbor Logistics Annual Report - Fiscal Year 2024. The fiscal year ended December 31, 2024."
CB_IS = "Income Statement Summary (USD millions)\nTotal revenue: FY2024 856.3 | FY2023 790.4"

DOCS = {
    "northwind_robotics_2024.pdf": ("public", [NW_FY, NW_IS]),
    "cobalt_harbor_2024.pdf": ("public", [CB_FY, CB_IS]),
    "household_budget.pdf": ("personal", ["Household budget. Savings: FY2024 12.0 | FY2023 10.0"]),
    "board_forecast.pdf": ("restricted", ["Board forecast. Total revenue: FY2025 999.9"]),
}


def doc_id(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


ALL_IDS = {doc_id(name) for name in DOCS}


@pytest.fixture
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_store, "STORE_DIR", tmp_path)
    monkeypatch.setattr(vector_store, "EMBEDDINGS_FILE", tmp_path / "embeddings.npy")
    monkeypatch.setattr(vector_store, "METADATA_FILE", tmp_path / "metadata.json")
    monkeypatch.setattr(document_registry, "STORE_DIR", tmp_path)
    monkeypatch.setattr(document_registry, "REGISTRY_FILE", tmp_path / "documents.json")
    monkeypatch.setattr(retriever, "embed_query", lambda q: np.ones(384).tolist())
    monkeypatch.setattr(settings, "RERANK_ENABLED", False)
    for name, (privacy, pages) in DOCS.items():
        chunks = [{"doc_name": name, "page": i + 1, "text": t, "doc_id": doc_id(name)} for i, t in enumerate(pages)]
        vector_store.add_chunks(chunks, [np.ones(384, dtype=np.float32).tolist()] * len(chunks))
        document_registry.add(doc_id(name), name, privacy, name)
    return tmp_path


def label_of(ctx: ToolContext, name: str) -> str:
    return next(d for d, i in ctx.documents.items() if i == doc_id(name))


def search(ctx: ToolContext, query: str, **kwargs) -> dict:
    out = run_tool("search_documents", {"query": query, **kwargs}, ctx)
    assert out["ok"], out
    return out["result"]


def context(*sources: tuple[str, str]) -> tuple[ToolContext, list[str]]:
    """A context holding these (filename, text) passages as if search had returned them, and their labels."""
    ctx = ToolContext({})
    labels = [ctx.label({"chunk_id": f"chunk{i}", "doc_id": f"doc{i}", "doc_name": name, "page": i + 1, "text": text})
              for i, (name, text) in enumerate(sources)]
    return ctx, labels


def fig(value, period: str, passage: str, unit: str = "millions", currency: str | None = "USD") -> dict:
    return {"value": value, "unit": unit, "currency": currency, "period": period, "passage": passage}


def growth(ctx: ToolContext, current: dict, previous: dict, metric: str = "Total revenue", **kwargs) -> dict:
    return run_tool("calculate_growth", {"metric": metric, "current": current, "previous": previous, **kwargs}, ctx)


# ── 1-2. Search: one document, several documents ────────────────────────────

def test_search_one_document(index):
    ctx = new_context(ALL_IDS)
    nw = label_of(ctx, "northwind_robotics_2024.pdf")
    results = search(ctx, "total revenue", document_ids=[nw])["results"]
    assert results and {r["filename"] for r in results} == {"northwind_robotics_2024.pdf"}
    assert {r["document_id"] for r in results} == {nw}
    assert any("412.6" in r["text"] for r in results)
    assert all(set(r) == {"passage", "document_id", "filename", "pages", "text"} for r in results)


def test_search_several_documents(index):
    ctx = new_context(ALL_IDS)
    results = search(ctx, "Total revenue FY2024", max_results=8)["results"]
    assert {r["filename"] for r in results} >= {"northwind_robotics_2024.pdf", "cobalt_harbor_2024.pdf"}


def test_search_keeps_full_source_metadata(index):
    ctx = new_context(ALL_IDS)
    first = search(ctx, "total revenue")["results"][0]
    chunk = ctx.passages[first["passage"]]
    assert chunk["doc_id"] == ctx.documents[first["document_id"]]
    assert len(chunk["chunk_id"]) == 64 and chunk["page"] == first["pages"][0] and chunk["privacy"] == "public"


def test_passage_keeps_its_label_when_found_again(index):
    ctx = new_context(ALL_IDS)
    a = {r["text"]: r["passage"] for r in search(ctx, "total revenue")["results"]}
    b = {r["text"]: r["passage"] for r in search(ctx, "income statement summary")["results"]}
    assert all(a[text] == label for text, label in b.items() if text in a)


def test_unknown_document_id_is_refused(index):
    out = run_tool("search_documents", {"query": "total revenue", "document_ids": ["D9"]}, new_context(ALL_IDS))
    assert not out["ok"] and "unknown document ID D9" in out["error"]


def test_identical_search_runs_once(index, monkeypatch):
    calls = []
    real = agent_tools.retrieve_with_info
    monkeypatch.setattr(agent_tools, "retrieve_with_info", lambda *a, **k: calls.append(1) or real(*a, **k))
    ctx = new_context(ALL_IDS)
    first = search(ctx, "Total revenue")
    again = search(ctx, "  total   REVENUE ")
    assert len(calls) == 1 and again["repeated_search"] and again["results"] == first["results"]


def test_search_that_finds_nothing_says_so(index, monkeypatch):
    monkeypatch.setattr(agent_tools, "retrieve_with_info", lambda *a, **k: ([], {}))
    result = search(new_context(ALL_IDS), "dividend per share")
    assert result["results"] == [] and "No matching passages" in result["note"]


# ── 17-18. Privacy: Restricted never, Personal only with approval ───────────

def test_restricted_document_is_never_in_scope(index):
    ctx = new_context(ALL_IDS, personal_approved=True)
    assert doc_id("board_forecast.pdf") not in ctx.documents.values()
    texts = [r["text"] for r in search(ctx, "Total revenue FY2025 forecast", max_results=8)["results"]]
    assert texts and not any("999.9" in t for t in texts)


def test_personal_document_needs_approval(index):
    assert doc_id("household_budget.pdf") not in new_context(ALL_IDS).documents.values()
    ctx = new_context(ALL_IDS, personal_approved=True)
    hb = label_of(ctx, "household_budget.pdf")
    assert "Savings" in search(ctx, "savings", document_ids=[hb])["results"][0]["text"]


def test_document_made_restricted_during_a_request_is_not_searched(index):
    ctx = new_context(ALL_IDS)
    nw = label_of(ctx, "northwind_robotics_2024.pdf")
    document_registry.add(doc_id("northwind_robotics_2024.pdf"), "northwind_robotics_2024.pdf", "restricted", "x")
    out = run_tool("search_documents", {"query": "total revenue", "document_ids": [nw]}, ctx)
    assert not out["ok"] and "can be searched now" in out["error"]
    rest = search(ctx, "total revenue revised")
    assert {r["filename"] for r in rest["results"]} == {"cobalt_harbor_2024.pdf"}
    assert nw in rest["note"]


def test_unreadable_registry_fails_closed(index):
    ctx = new_context(ALL_IDS)
    document_registry.REGISTRY_FILE.write_text("{not json", encoding="utf-8")
    with pytest.raises(vector_store.IndexDamagedError):
        new_context(ALL_IDS)
    out = run_tool("search_documents", {"query": "total revenue"}, ctx)
    assert not out["ok"] and out["error"] == "the document index can't be used right now"


def test_tools_never_change_stored_files(index):
    before = {p.name: p.read_bytes() for p in index.iterdir()}
    ctx = new_context(ALL_IDS)
    labels = {r["text"]: r["passage"] for r in search(ctx, "total revenue", max_results=8)["results"]}
    nw = labels[NW_IS]
    assert growth(ctx, fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw))["ok"]
    assert {p.name: p.read_bytes() for p in index.iterdir()} == before


# ── 3-5. Growth: correct, declines, zero previous value ─────────────────────

def test_growth_matches_the_brd_example():
    ctx, (c,) = context(("example.pdf", "2023 Revenue: $100 million\n2024 Revenue: $120 million"))
    out = growth(ctx, fig(120, "2024", c), fig(100, "2023", c), metric="Revenue")
    assert out["ok"], out
    assert out["result"]["calculated"] == {"change": "20", "change_unit": "millions",
                                           "growth_percent": "20.00", "direction": "growth"}


def test_growth_uses_exact_decimals():
    ctx, (c, d) = context(("nw.pdf", NW_IS), ("tiny.pdf", "Fees: FY2024 0.3 | FY2023 0.1"))
    assert growth(ctx, fig(412.6, "FY2024", c), fig(368.1, "FY2023", c))["result"]["calculated"]["growth_percent"] == "12.09"
    exact = growth(ctx, fig(0.3, "FY2024", d), fig(0.1, "FY2023", d), metric="Fees")["result"]["calculated"]
    assert exact["change"] == "0.2" and exact["growth_percent"] == "200.00"  # floats give 0.19999999999999998


def test_decline_is_labelled():
    ctx, (c,) = context(("lumen.pdf", "Total revenue: FY2024 1,284.0 | FY2023 1,302.5"))
    calc = growth(ctx, fig(1284.0, "FY2024", c), fig(1302.5, "FY2023", c))["result"]["calculated"]
    assert calc == {"change": "-18.5", "change_unit": "millions", "growth_percent": "-1.42", "direction": "decline"}


def test_zero_previous_value_is_undefined():
    ctx, (c,) = context(("new.pdf", "Subscription revenue: FY2024 5.0 | FY2023 0"))
    calc = growth(ctx, fig(5.0, "FY2024", c), fig(0, "FY2023", c), metric="Subscription revenue")["result"]["calculated"]
    assert calc["growth_percent"] is None and calc["direction"] == "undefined" and "zero" in calc["note"]


def test_negative_previous_value_is_undefined():
    ctx, (c,) = context(("turnaround.pdf", "Net income (loss): FY2024 5.0 | FY2023 (12.4)"))
    calc = growth(ctx, fig(5.0, "FY2024", c), fig(-12.4, "FY2023", c), metric="Net income")["result"]["calculated"]
    assert calc["growth_percent"] is None and calc["direction"] == "undefined" and "negative" in calc["note"]


def test_unchanged_value():
    ctx, (c,) = context(("flat.pdf", "Total revenue: FY2024 100.0 | FY2023 100.0"))
    calc = growth(ctx, fig(100.0, "FY2024", c), fig(100.0, "FY2023", c))["result"]["calculated"]
    assert calc["growth_percent"] == "0.00" and calc["direction"] == "no change"


# ── 6. Missing and invalid figures ──────────────────────────────────────────

def test_missing_figure_is_refused():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = run_tool("calculate_growth", {"metric": "Total revenue", "current": fig(412.6, "FY2024", c)}, ctx)
    assert not out["ok"] and "previous: Field required" in out["error"]


@pytest.mark.parametrize("value", ["1,284.0", "NaN", "Infinity", True, "twelve", None, 10**16, 0.1234567])
def test_invalid_number_is_refused(value):
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(value, "FY2024", c), fig(368.1, "FY2023", c))
    assert not out["ok"] and out["error"].startswith("invalid arguments")


def test_unknown_unit_is_refused():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(412.6, "FY2024", c, unit="lakhs"), fig(368.1, "FY2023", c))
    assert not out["ok"] and "current.unit" in out["error"]


@pytest.mark.parametrize("periods", [("FY2024", "FY2024"), ("fiscal 2024", "FY2024")])
def test_same_period_is_refused(periods):
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(412.6, periods[0], c), fig(368.1, periods[1], c))
    assert not out["ok"] and "same period" in out["error"]


# ── 20. Evidence: every figure must come from a retrieved passage ───────────

def test_figure_from_a_passage_not_retrieved_is_refused():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(412.6, "FY2024", "C7"), fig(368.1, "FY2023", c))
    assert not out["ok"] and "C7 is not a passage returned by search_documents" in out["error"]


def test_invented_figure_is_refused():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(500, "FY2024", c), fig(368.1, "FY2023", c))
    assert not out["ok"] and "500 does not appear in passage C1" in out["error"]


def test_figure_rescaled_by_the_model_is_refused():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig(412600000, "FY2024", c, unit="ones"), fig(368.1, "FY2023", c))
    assert not out["ok"] and "exactly as printed" in out["error"]


def test_evidence_is_kept_through_the_calculation():
    ctx, (c,) = context(("northwind_robotics_2024.pdf", NW_IS))
    result = growth(ctx, fig(412.6, "FY2024", c), fig(368.1, "FY2023", c))["result"]
    assert result["evidence"][0] == {"figure": "current", "passage": c, "filename": "northwind_robotics_2024.pdf",
                                     "pages": [1], "quote": "Total revenue: FY2024 412.6 | FY2023 368.1"}
    assert result["reported"]["current"] == {"value": "412.6", "unit": "millions", "currency": "USD",
                                             "period": "FY2024", "passage": c}


# ── 7. Wrong company, wrong reporting year ──────────────────────────────────

def test_wrong_year_is_flagged():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    result = growth(ctx, fig(412.6, "FY2022", c), fig(368.1, "FY2023", c))["result"]
    assert any("FY2022 isn't mentioned" in w for w in result["warnings"])


def test_wrong_company_is_flagged():
    ctx, (c,) = context(("northwind_robotics_2024.pdf", NW_IS))
    wrong = growth(ctx, fig(412.6, "FY2024", c), fig(368.1, "FY2023", c), company="Cobalt Harbor Logistics")
    right = growth(ctx, fig(412.6, "FY2024", c), fig(368.1, "FY2023", c), company="Northwind Robotics")
    assert any("Cobalt Harbor Logistics isn't named" in w for w in wrong["result"]["warnings"])
    assert right["result"]["warnings"] == []


def test_wrong_metric_is_flagged():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    result = growth(ctx, fig(412.6, "FY2024", c), fig(368.1, "FY2023", c), metric="Operating cash flow")["result"]
    assert any("'Operating cash flow' isn't mentioned" in w for w in result["warnings"])


# ── 9-10. Units and currencies ──────────────────────────────────────────────

def test_mixed_units_are_converted():
    ctx, (c,) = context(("nw.pdf", "Total revenue was $1.2 billion in FY2024 and $950 million in FY2023."))
    result = growth(ctx, fig(1.2, "FY2024", c, unit="billions"), fig(950, "FY2023", c))["result"]
    assert result["calculated"]["growth_percent"] == "26.32"
    assert result["calculated"]["change"] == "0.25" and result["calculated"]["change_unit"] == "billions"
    assert result["reported"]["previous"]["value"] == "950" and result["reported"]["previous"]["unit"] == "millions"
    assert any("units differ" in w for w in result["warnings"])


def test_currency_mismatch_is_refused():
    ctx, (c,) = context(("eu.pdf", "Total revenue: FY2024 412.6 | FY2023 368.1"))
    out = growth(ctx, fig(412.6, "FY2024", c, currency="EUR"), fig(368.1, "FY2023", c, currency="USD"))
    assert not out["ok"] and "never converted" in out["error"]


# ── Comparison ──────────────────────────────────────────────────────────────

def two_companies():
    return context(("northwind_robotics_2024.pdf", NW_IS), ("northwind_robotics_2024.pdf", NW_FY),
                   ("cobalt_harbor_2024.pdf", CB_IS), ("cobalt_harbor_2024.pdf", CB_FY))


def company(name, current, previous, fy_end=None):
    row = {"company": name, "current": current, "previous": previous}
    if fy_end:
        row["fiscal_year_end"] = {"month": fy_end[0], "passage": fy_end[1]}
    return row


def compare(ctx, *companies, metric="Total revenue"):
    return run_tool("prepare_comparison", {"metric": metric, "companies": list(companies)}, ctx)


def test_comparison_names_higher_growth_but_not_better_overall():
    ctx, (nw, _, cb, _) = two_companies()
    out = compare(ctx,
                  company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                  company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), fig(790.4, "FY2023", cb)))
    result = out["result"]
    assert [r["calculated"]["growth_percent"] for r in result["rows"]] == ["12.09", "8.34"]
    assert result["higher_growth"] == "Northwind Robotics" and result["comparable"]
    assert result["scope_note"] == agent_tools.SCOPE_NOTE and "does not show" in result["scope_note"]
    assert all(r["evidence"] for r in result["rows"])


def test_different_fiscal_year_ends_are_flagged():
    # BRD test 8.
    ctx, (nw, nw_fy, cb, cb_fy) = two_companies()
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw), (6, nw_fy)),
                     company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), fig(790.4, "FY2023", cb), (12, cb_fy)))["result"]
    assert any("different months" in w and "June" in w and "December" in w for w in result["warnings"])


def test_fiscal_year_end_must_be_stated_in_its_passage():
    ctx, (nw, nw_fy, cb, cb_fy) = two_companies()
    out = compare(ctx,
                  company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw), (6, nw_fy)),
                  company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), fig(790.4, "FY2023", cb), (6, cb_fy)))
    assert not out["ok"] and "June isn't mentioned in C4" in out["error"]  # Cobalt's passage says December


def test_unconfirmed_fiscal_year_end_is_flagged():
    ctx, (nw, _, cb, _) = two_companies()
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                     company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), fig(790.4, "FY2023", cb)))["result"]
    assert any("not confirmed for Northwind Robotics, Cobalt Harbor Logistics" in w for w in result["warnings"])


def test_missing_figure_is_reported_not_guessed():
    # BRD test 6, in a comparison.
    ctx, (nw, _, cb, _) = two_companies()
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                     company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), None))["result"]
    cobalt = result["rows"][1]
    assert cobalt["calculated"] is None and cobalt["missing"] == ["previous"]
    assert cobalt["evidence"][0]["figure"] == "current"
    assert result["higher_growth"] is None and not result["comparable"]
    assert any("no previous figure was found" in w for w in result["warnings"])


def test_currencies_differ_across_companies():
    ctx, (nw, eu) = context(("northwind_robotics_2024.pdf", NW_IS),
                            ("lumen_eu.pdf", "Total revenue (EUR millions): FY2024 856.3 | FY2023 790.4"))
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                     company("Lumen EU", fig(856.3, "FY2024", eu, currency="EUR"),
                             fig(790.4, "FY2023", eu, currency="EUR")))["result"]
    assert any("different currencies (EUR, USD)" in w for w in result["warnings"])
    assert result["higher_growth"] is None


def test_units_differ_across_companies():
    ctx, (nw, big) = context(("northwind_robotics_2024.pdf", NW_IS),
                             ("giant_corp.pdf", "Total revenue (USD billions): FY2024 2.4 | FY2023 2.0"))
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                     company("Giant Corp", fig(2.4, "FY2024", big, unit="billions"),
                             fig(2.0, "FY2023", big, unit="billions")))["result"]
    assert any("different units (billions, millions)" in w for w in result["warnings"])
    assert result["higher_growth"] == "Giant Corp"  # 20.00% vs 12.09%


def test_different_periods_are_not_ranked():
    ctx, (nw, _, cb, _) = two_companies()
    result = compare(ctx,
                     company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                     company("Cobalt Harbor Logistics", fig(856.3, "FY2023", cb), fig(790.4, "FY2022", cb)))["result"]
    assert result["higher_growth"] is None
    assert any("differently labelled periods" in w for w in result["warnings"])


def test_tie_names_nobody():
    ctx, (c,) = context(("twins.pdf", "Alpha Co total revenue: FY2024 120 | FY2023 100. "
                                      "Beta Co total revenue: FY2024 240 | FY2023 200."))
    result = compare(ctx,
                     company("Alpha Co", fig(120, "FY2024", c), fig(100, "FY2023", c)),
                     company("Beta Co", fig(240, "FY2024", c), fig(200, "FY2023", c)))["result"]
    assert result["higher_growth"] is None and any("same growth rate" in w for w in result["warnings"])


def test_same_company_twice_is_refused():
    ctx, (nw, _, _, _) = two_companies()
    row = company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw))
    out = compare(ctx, row, {**row, "company": " northwind  robotics "})
    assert not out["ok"] and "only once" in out["error"]


def test_invented_figure_in_a_comparison_is_refused():
    ctx, (nw, _, cb, _) = two_companies()
    out = compare(ctx,
                  company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)),
                  company("Cobalt Harbor Logistics", fig(900, "FY2024", cb), fig(790.4, "FY2023", cb)))
    assert not out["ok"] and out["error"].startswith("Cobalt Harbor Logistics: the current value 900 does not appear")


def test_comparison_needs_at_least_two_companies():
    ctx, (nw, _, _, _) = two_companies()
    out = compare(ctx, company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw)))
    assert not out["ok"] and "companies" in out["error"]


def test_search_then_compare(index):
    # The tools chained the way the agent will use them: search, then compare with the labels search gave.
    ctx = new_context(ALL_IDS)
    labels = {r["text"]: r["passage"] for r in search(ctx, "Total revenue fiscal year ended", max_results=8)["results"]}
    nw, nw_fy, cb, cb_fy = labels[NW_IS], labels[NW_FY], labels[CB_IS], labels[CB_FY]
    out = compare(ctx,
                  company("Northwind Robotics", fig(412.6, "FY2024", nw), fig(368.1, "FY2023", nw), (6, nw_fy)),
                  company("Cobalt Harbor Logistics", fig(856.3, "FY2024", cb), fig(790.4, "FY2023", cb), (12, cb_fy)))
    assert out["ok"], out
    assert out["result"]["higher_growth"] == "Northwind Robotics"
    assert out["result"]["rows"][0]["evidence"][0]["filename"] == "northwind_robotics_2024.pdf"


# ── 12-13. Only the allowlisted tools, only with valid arguments ────────────

def test_only_the_three_tools_exist():
    assert set(TOOLS) == {"search_documents", "calculate_growth", "prepare_comparison"}
    assert [d["name"] for d in TOOL_DEFINITIONS] == list(TOOLS)


def test_tool_schemas_are_plain_and_closed():
    for definition in TOOL_DEFINITIONS:
        schema = definition["input_schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert "$ref" not in str(schema) and "$defs" not in schema


@pytest.mark.parametrize("name", ["run_shell", "eval", "exec", "__import__", "", "SEARCH_DOCUMENTS",
                                  "search_documents ", None, 42, ["search_documents"]])
def test_unknown_tool_is_refused(name):
    ctx = ToolContext({})
    out = run_tool(name, {"query": "total revenue"}, ctx)
    assert not out["ok"] and out["error"].startswith("unknown tool")
    assert ctx.passages == {}


def test_extra_argument_is_refused():
    out = run_tool("search_documents", {"query": "total revenue", "command": "del *"}, ToolContext({}))
    assert not out["ok"] and "command: Extra inputs are not permitted" in out["error"]


@pytest.mark.parametrize("arguments", ["total revenue", None, [], 5, {"query": ""}, {"query": "x" * 301},
                                       {"query": "revenue", "max_results": 50},
                                       {"query": "revenue", "max_results": True},
                                       {"query": "revenue", "document_ids": []}])
def test_malformed_arguments_are_refused(arguments):
    out = run_tool("search_documents", arguments, ToolContext({}))
    assert not out["ok"] and out["error"].startswith("invalid arguments")


def test_error_messages_do_not_echo_the_input():
    ctx, (c,) = context(("nw.pdf", NW_IS))
    out = growth(ctx, fig("SECRET-123", "FY2024", c), fig(368.1, "FY2023", c))
    assert not out["ok"] and "SECRET-123" not in out["error"]
