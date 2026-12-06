"""Small synthetic financial reports shared by the agent tests (fixture: finance_index in conftest.py)."""
import hashlib

import numpy as np

from rag import document_registry, vector_store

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


def add_document(name: str, privacy: str, pages: list[str]) -> str:
    """Index and register a document, one chunk per page. Returns its doc_id."""
    chunks = [{"doc_name": name, "page": i + 1, "text": t, "doc_id": doc_id(name)} for i, t in enumerate(pages)]
    vector_store.add_chunks(chunks, [np.ones(384, dtype=np.float32).tolist()] * len(chunks))
    document_registry.add(doc_id(name), name, privacy, name)
    return doc_id(name)
