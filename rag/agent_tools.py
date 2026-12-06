"""
agent_tools.py — the only three things the financial agent can do.

Claude never runs code. It asks for a tool by name with JSON arguments, and
run_tool() checks the name against this allowlist and every argument against
a strict schema. Only then does Python do the work:

  search_documents    the app's own search (hybrid + reranking), limited to
                      the documents this request may use
  calculate_growth    growth between two periods, in exact decimal arithmetic
  prepare_comparison  one metric for 2-4 companies side by side, with warnings
                      about whatever doesn't line up

All three only read. None of them writes, deletes or sends anything.

SHORT LABELS: within one request, documents are D1, D2... and passages C1,
C2... Claude copies a two-character label reliably; a 64-character hash, less
so. The real IDs, pages and privacy levels stay here, in ToolContext.

EVIDENCE: every figure must name the passage it was read from, one that
search_documents returned in this request, and the number must appear in that
passage. A misread or invented figure is rejected before any arithmetic.

HONEST LIMITS: matching a number to a passage is pattern matching. In a table
row holding both years ("FY2024 412.6 | FY2023 368.1") it can't tell which
number belongs to which year, and a figure's sign isn't checked. Period,
metric and company names are checked against the passage as warnings, not
proof.
"""

import re
import time
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from rag import document_registry, vector_store
from rag.citation_check import numbers
from rag.retriever import normalize_fiscal_years, retrieve_with_info

SCALES = {"ones": Decimal(1), "thousands": Decimal(10) ** 3,
          "millions": Decimal(10) ** 6, "billions": Decimal(10) ** 9}
MONTHS = ("January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December")
SCOPE_NOTE = ("Growth compares one metric over one period. It does not show which "
              "company performed better overall.")
# Words too generic to identify a company in a passage.
_GENERIC = {"company", "corporation", "group", "holdings", "limited", "incorporated", "the"}
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_PASSAGE = r"^C\d{1,4}$"


class ToolError(Exception):
    """A refusal whose message is safe to send back to Claude."""


# ── Arguments ───────────────────────────────────────────────────────────────

class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchArgs(_Args):
    query: str = Field(min_length=3, max_length=300,
                       description="What to find, e.g. 'Northwind Robotics total revenue FY2024'.")
    document_ids: list[Annotated[str, Field(pattern=r"^D\d{1,3}$")]] | None = Field(
        None, min_length=1, max_length=20,
        description="Only search these documents (D1, D2...). Omit to search every document available to this request.")
    max_results: StrictInt = Field(5, ge=1, le=8)


class Figure(_Args):
    value: Decimal = Field(allow_inf_nan=False, ge=-10**15, le=10**15, decimal_places=6,
                           description="The number as printed in the passage, without commas or symbols: 1284.0 for '1,284.0'.")
    unit: Literal["ones", "thousands", "millions", "billions"] = Field(
        description="The scale the passage states, e.g. 'millions' under a 'USD millions' heading.")
    currency: str | None = Field(None, pattern=r"^[A-Z]{3}$",
                                 description="ISO code the passage states, e.g. USD. Omit for counts such as employees.")
    period: str = Field(min_length=2, max_length=40, description="The period as labelled, e.g. FY2024.")
    passage: str = Field(pattern=_PASSAGE, description="The search result this figure was read from, e.g. C3.")


class GrowthArgs(_Args):
    metric: str = Field(min_length=2, max_length=80,
                        description="The metric as worded in the passage, e.g. 'Total revenue'.")
    company: str | None = Field(None, min_length=1, max_length=80)
    current: Figure
    previous: Figure


class FiscalYearEnd(_Args):
    month: StrictInt = Field(ge=1, le=12)
    passage: str = Field(pattern=_PASSAGE, description="The search result that states when the fiscal year ends.")


class CompanyFigures(_Args):
    company: str = Field(min_length=1, max_length=80)
    current: Figure | None = Field(None, description="Omit if the documents don't contain it. Never estimate.")
    previous: Figure | None = Field(None, description="Omit if the documents don't contain it. Never estimate.")
    fiscal_year_end: FiscalYearEnd | None = Field(
        None, description=("Fill this in whenever a search result states the month the fiscal year ends; the "
                           "tool needs it to warn when companies' years cover different months. Omit it only "
                           "if no search result states it."))


class ComparisonArgs(_Args):
    metric: str = Field(min_length=2, max_length=80,
                        description="One metric for every company, e.g. 'Total revenue'.")
    companies: list[CompanyFigures] = Field(min_length=2, max_length=4)


# ── Per-request state ───────────────────────────────────────────────────────

@dataclass
class ToolContext:
    """What the tools may use while answering one question. Never saved."""
    documents: dict[str, str]          # "D1" -> doc_id, authorized when the request started
    personal_approved: bool = False
    names: dict[str, str] = field(default_factory=dict)      # "D1" -> file name shown to Claude
    passages: dict[str, dict] = field(default_factory=dict)  # "C1" -> chunk, as search returned it
    _labels: dict[str, str] = field(default_factory=dict)    # chunk_id -> "C1"
    _searches: dict[tuple, dict] = field(default_factory=dict)

    def label(self, chunk: dict) -> str:
        """The passage's label, the same one each time it is found again."""
        cid = chunk["chunk_id"]
        if cid not in self._labels:
            self._labels[cid] = f"C{len(self._labels) + 1}"
            self.passages[self._labels[cid]] = chunk
        return self._labels[cid]

    def passage(self, label: str) -> dict:
        if label not in self.passages:
            raise ToolError(f"{label} is not a passage returned by search_documents in this request")
        return self.passages[label]


def authorized(doc_ids, personal_approved: bool, registry: dict | None = None) -> set[str]:
    """
    The documents among doc_ids whose text may be sent to Claude now:
    registered, not Restricted, and Personal only with approval. Reads the
    registry fresh, so a document deleted or made Restricted meanwhile drops
    out. If the registry can't be read, IndexDamagedError propagates: fail closed.
    """
    registry = document_registry.list_all() if registry is None else registry
    levels = ("public", "personal") if personal_approved else ("public",)
    return {d for d in doc_ids if d in registry and registry[d].get("privacy") in levels}


def new_context(doc_ids, personal_approved: bool = False) -> ToolContext:
    """A context for one request: the usable documents among doc_ids, labelled D1, D2... by name."""
    registry = document_registry.list_all()
    allowed = authorized(doc_ids, personal_approved, registry)
    ordered = sorted(allowed, key=lambda d: (registry[d]["display_name"].lower(), d))
    labels = {f"D{i}": d for i, d in enumerate(ordered, start=1)}
    return ToolContext(labels, personal_approved, {label: registry[d]["display_name"] for label, d in labels.items()})


# ── Tools ───────────────────────────────────────────────────────────────────

def search_documents(args: SearchArgs, ctx: ToolContext) -> dict:
    """The most relevant passages among the documents this request may use, with their sources."""
    unknown = [d for d in args.document_ids or [] if d not in ctx.documents]
    if unknown:
        raise ToolError(f"unknown document ID {', '.join(unknown)}; use the IDs listed for this request")
    labels = args.document_ids or list(ctx.documents)
    # Checked again now: a document may have been deleted or made Restricted since the request started.
    allowed = authorized({ctx.documents[d] for d in labels}, ctx.personal_approved)
    if not allowed:
        raise ToolError("none of these documents can be searched now")

    key = (" ".join(args.query.lower().split()), frozenset(allowed), args.max_results)
    if key in ctx._searches:
        return {**ctx._searches[key], "repeated_search": True}

    chunks, _ = retrieve_with_info(args.query, top_k=args.max_results, doc_ids=allowed)
    doc_label = {doc_id: d for d, doc_id in ctx.documents.items()}
    result = {"results": [{
        "passage": ctx.label(c),
        "document_id": doc_label[c["doc_id"]],
        "filename": c["doc_name"],
        "pages": c.get("pages", [c["page"]]),
        "text": c["text"],
    } for c in chunks if c["doc_id"] in allowed]}
    dropped = [d for d in labels if ctx.documents[d] not in allowed]
    notes = [f"{', '.join(dropped)} can no longer be used and was not searched."] if dropped else []
    if not result["results"]:
        notes.append("No matching passages were found.")
    if notes:
        result["note"] = " ".join(notes)
    ctx._searches[key] = result
    return result


def calculate_growth(args: GrowthArgs, ctx: ToolContext) -> dict:
    """Growth from previous to current, in Decimal. Each figure must come from a passage retrieved in this request."""
    return _growth(args.metric, args.company, args.current, args.previous, ctx)


def prepare_comparison(args: ComparisonArgs, ctx: ToolContext) -> dict:
    """One metric for 2-4 companies side by side. Growth is calculated here, never taken from Claude."""
    names = [_norm(c.company) for c in args.companies]
    if len(set(names)) < len(names):
        raise ToolError("each company may appear only once")

    rows, warnings = [], []
    for c in args.companies:
        try:
            if c.current and c.previous:
                g = _growth(args.metric, c.company, c.current, c.previous, ctx)
                rows.append({"company": c.company, **{k: g[k] for k in ("reported", "calculated", "evidence")}})
                warnings += [f"{c.company}: {w}" for w in g["warnings"]]
                continue
            present = {role: f for role, f in (("current", c.current), ("previous", c.previous)) if f}
            row_warnings: list[str] = []
            evidence = [_evidence(role, f, args.metric, c.company, ctx, row_warnings) for role, f in present.items()]
        except ToolError as e:
            raise ToolError(f"{c.company}: {e}") from None
        missing = [role for role in ("current", "previous") if role not in present]
        rows.append({"company": c.company, "reported": {r: _reported(f) for r, f in present.items()},
                     "calculated": None, "missing": missing, "evidence": evidence})
        warnings += [f"{c.company}: {w}" for w in row_warnings]
        warnings.append(f"{c.company}: no {' or '.join(missing)} figure was found, so its growth can't be calculated.")

    warnings += _fiscal_year_warnings(args.companies, ctx)
    figures = [f for c in args.companies for f in (c.current, c.previous) if f]
    currencies = {f.currency or "none stated" for f in figures}
    if len(currencies) > 1:
        warnings.append(f"Figures are in different currencies ({', '.join(sorted(currencies))}) and are not converted. "
                        "Each growth rate is in its own currency, so exchange rates can move them.")
    units = {f.unit for f in figures}
    if len(units) > 1:
        warnings.append(f"Companies report in different units ({', '.join(sorted(units))}); read each amount with its unit.")
    periods = {(_norm(c.current.period), _norm(c.previous.period)) for c in args.companies if c.current and c.previous}
    if len(periods) > 1:
        warnings.append("The companies' figures are for differently labelled periods, so their growth covers different years.")

    rates = {r["company"]: Decimal(r["calculated"]["growth_percent"])
             for r in rows if r["calculated"] and r["calculated"]["growth_percent"] is not None}
    comparable = len(rates) == len(rows) and len(currencies) == 1 and len(periods) == 1
    higher = None
    if comparable:
        leaders = [name for name, rate in rates.items() if rate == max(rates.values())]
        if len(leaders) == 1:
            higher = leaders[0]
        else:
            warnings.append(f"{' and '.join(leaders)} have the same growth rate.")
    else:
        warnings.append("No higher-growth company is named, because the growth rates aren't directly comparable.")
    return {"metric": args.metric, "rows": rows, "higher_growth": higher, "comparable": comparable,
            "warnings": warnings, "scope_note": SCOPE_NOTE}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _growth(metric: str, company: str | None, current: Figure, previous: Figure, ctx: ToolContext) -> dict:
    if current.currency != previous.currency:
        raise ToolError(f"the figures are in different currencies ({current.currency or 'none stated'} vs "
                        f"{previous.currency or 'none stated'}); currencies are never converted")
    if _norm(current.period) == _norm(previous.period):
        raise ToolError("the current and previous figures are for the same period")
    warnings: list[str] = []
    evidence = [_evidence("current", current, metric, company, ctx, warnings),
                _evidence("previous", previous, metric, company, ctx, warnings)]
    if current.unit != previous.unit:
        warnings.append(f"units differ ({current.unit} vs {previous.unit}); both were converted to the same scale first")

    cur, prev = current.value * SCALES[current.unit], previous.value * SCALES[previous.unit]
    with localcontext() as dec:
        dec.prec = 50  # the default 28 digits can't hold the largest allowed ratio to 2 decimals
        change = (cur - prev) / SCALES[current.unit]
        growth = (cur - prev) / prev * 100 if prev > 0 else None
        growth = growth.quantize(Decimal("0.01"), ROUND_HALF_UP) if growth is not None else None

    calculated = {"change": f"{change.normalize():f}", "change_unit": current.unit,
                  "growth_percent": f"{growth:f}" if growth is not None else None}
    if prev == 0:
        calculated.update(direction="undefined", note="The previous value is zero, so a percentage change is undefined.")
    elif prev < 0:
        calculated.update(direction="undefined", note="The previous value is negative, so a percentage change isn't meaningful.")
    else:
        calculated["direction"] = "growth" if change > 0 else "decline" if change < 0 else "no change"
    return {"metric": metric, "company": company,
            "reported": {"current": _reported(current), "previous": _reported(previous)},
            "calculated": calculated, "evidence": evidence, "warnings": warnings}


def _evidence(role: str, fig: Figure, metric: str, company: str | None, ctx: ToolContext, warnings: list[str]) -> dict:
    """Checks the figure against its passage; returns where it came from. Soft mismatches go to `warnings`."""
    chunk = ctx.passage(fig.passage)
    text, value = chunk["text"], float(abs(fig.value))
    if value not in numbers(text):
        raise ToolError(f"the {role} value {fig.value:f} does not appear in passage {fig.passage}; "
                        "pass the number exactly as printed there, with its unit")
    if not _period_found(fig.period, text):
        warnings.append(f"the {role} period {fig.period} isn't mentioned in {fig.passage}")
    if _norm(metric) not in _norm(text):
        warnings.append(f"'{metric}' isn't mentioned in {fig.passage}; check it is the same metric")
    if company and not _company_found(company, f"{text} {chunk['doc_name']}"):
        warnings.append(f"{company} isn't named in {fig.passage} or its file name; check the figure is theirs")
    quote = next((line.strip() for line in text.splitlines() if value in numbers(line)), "")
    return {"figure": role, "passage": fig.passage, "filename": chunk["doc_name"],
            "pages": chunk.get("pages", [chunk["page"]]), "quote": quote}


def _fiscal_year_warnings(companies: list[CompanyFigures], ctx: ToolContext) -> list[str]:
    ends = {}
    for c in companies:
        if c.fiscal_year_end:
            month = MONTHS[c.fiscal_year_end.month - 1]
            text = ctx.passage(c.fiscal_year_end.passage)["text"].lower()
            if not re.search(rf"\b(?:{month.lower()}|{month[:3].lower()})\b", text):
                raise ToolError(f"{c.company}: {month} isn't mentioned in {c.fiscal_year_end.passage}")
            ends[c.company] = month
    warnings = []
    if len(set(ends.values())) > 1:
        listed = ", ".join(f"{name}: {month}" for name, month in ends.items())
        warnings.append(f"Fiscal years end in different months ({listed}), so the same year label covers different months.")
    unstated = [c.company for c in companies if c.company not in ends]
    if unstated:
        warnings.append(f"Fiscal year end not confirmed for {', '.join(unstated)}; the periods may not cover the same months.")
    return warnings


def _reported(fig: Figure) -> dict:
    return {"value": f"{fig.value:f}", "unit": fig.unit, "currency": fig.currency,
            "period": fig.period, "passage": fig.passage}


def _norm(text: str) -> str:
    return " ".join(normalize_fiscal_years(text).lower().split())


def _period_found(period: str, text: str) -> bool:
    years = set(_YEAR.findall(_norm(period)))
    return years <= set(_YEAR.findall(_norm(text))) if years else _norm(period) in _norm(text)


def _company_found(company: str, haystack: str) -> bool:
    names = set(re.findall(r"[a-z]{4,}", company.lower())) - _GENERIC
    return not names or bool(names & set(re.findall(r"[a-z]+", haystack.lower())))


# ── Dispatch ────────────────────────────────────────────────────────────────

TOOLS = {
    "search_documents": (SearchArgs, search_documents,
                         "Search the documents available to this request (hybrid search with reranking). "
                         "Returns passages labelled C1, C2... with filename and pages. Cite those labels "
                         "when passing figures to the other tools."),
    "calculate_growth": (GrowthArgs, calculate_growth,
                         "Percentage growth of one metric between two periods, computed exactly in Python. "
                         "Copy each figure as printed from a passage returned by search_documents, with that "
                         "passage's label; a figure not found in its passage is rejected."),
    "prepare_comparison": (ComparisonArgs, prepare_comparison,
                           "Compare one metric's growth across 2-4 companies. It calculates each company's "
                           "growth itself, so calculate_growth isn't needed first. It checks the evidence and "
                           "warns about different fiscal-year ends, currencies, units or missing figures. "
                           "Omit a figure the documents don't contain; never estimate it."),
}


def _plain_schema(model: type[BaseModel]) -> dict:
    """The model's JSON schema with $defs inlined and titles dropped: shorter, and nothing for Claude to resolve."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = walk(defs[node["$ref"].rsplit("/", 1)[-1]]) if "$ref" in node else {}
        out.update({k: walk(v) for k, v in node.items() if k not in ("$ref", "title")})
        return out

    return walk(schema)


TOOL_DEFINITIONS = [{"name": name, "description": description, "input_schema": _plain_schema(schema)}
                    for name, (schema, _, description) in TOOLS.items()]


def run_tool(name: object, arguments: object, ctx: ToolContext) -> dict:
    """
    Run one tool call from Claude. Only names in TOOLS run, and only after
    their arguments pass the schema; nothing Claude sends is ever run as code.
    Returns {"ok", "result" or "error", "ms"}. An error message is safe to send
    back to Claude, so it can correct the call.
    """
    start = time.perf_counter()
    try:
        if not isinstance(name, str) or name not in TOOLS:
            raise ToolError(f"unknown tool; the only tools are {', '.join(TOOLS)}")
        schema, tool, _ = TOOLS[name]
        try:
            args = schema.model_validate(arguments)
        except ValidationError as e:
            problems = e.errors(include_url=False, include_input=False)[:5]
            raise ToolError("invalid arguments: " + "; ".join(
                f"{'.'.join(map(str, p['loc'])) or 'input'}: {p['msg']}" for p in problems)) from None
        outcome = {"ok": True, "result": tool(args, ctx)}
    except ToolError as e:
        outcome = {"ok": False, "error": str(e)}
    except (vector_store.IndexDamagedError, vector_store.IndexOutdatedError):
        outcome = {"ok": False, "error": "the document index can't be used right now"}
    outcome["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return outcome
