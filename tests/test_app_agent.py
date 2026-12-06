"""
App-level tests (Streamlit AppTest) for Agent Mode: normal chat stays the
default and keeps its own history, only sendable documents are offered,
Personal documents wait for approval, and a result shows its figures table,
sources and tool activity. A fake Claude replays scripted replies: no network,
no API key, no cost.
"""
import sys
from pathlib import Path

import anthropic
import httpx
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.fake_claude import SEARCH_BOTH, FakeClaude, answer_reply, compare_reply, reply
from tests.finance_docs import doc_id

APP = str(Path(__file__).parent.parent / "app.py")
NW, CB, BUDGET = (doc_id(n) for n in ("northwind_robotics_2024.pdf", "cobalt_harbor_2024.pdf", "household_budget.pdf"))


@pytest.fixture
def claude(finance_index, monkeypatch):
    fake = FakeClaude()
    monkeypatch.setattr(anthropic, "Anthropic", lambda *args, **kwargs: fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    return fake


def agent_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.radio(key="mode").set_value("agent").run()
    return at


def ask(at: AppTest, question: str) -> None:
    at.chat_input(key="agent_input").set_value(question).run()
    at.run()  # the approval path calls st.rerun(); AppTest doesn't always apply it


def texts(elements) -> str:
    return " ".join(str(e.value) for e in elements)


def test_normal_chat_is_the_default(claude):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert at.radio(key="mode").value == "chat"
    assert not at.multiselect and at.chat_input[0].placeholder == "Ask a question about your documents…"


def test_only_sendable_documents_are_offered(claude):
    at = agent_app()
    picker = at.multiselect(key="agent_docs")
    assert set(picker.value) == {NW, CB}  # Personal is opt-in
    assert not any("board_forecast" in o for o in picker.options)
    assert any("household_budget.pdf" in o for o in picker.options)
    assert "1 Restricted document(s) are never sent" in texts(at.caption)


def test_agent_answer_shows_table_sources_and_tool_activity(claude):
    claude.replies = [reply(*SEARCH_BOTH), compare_reply, answer_reply]
    at = agent_app()
    ask(at, "Compare Northwind and Cobalt revenue growth.")

    assert "Northwind Robotics' total revenue rose" in texts(at.markdown)
    assert "Higher growth in Total revenue:** Northwind Robotics" in texts(at.markdown)
    assert "✅ Answer check" in texts(at.caption)
    assert len(at.dataframe) == 1
    labels = [e.label for e in at.expander]
    assert "📌 Sources" in labels and "🛠 Tool activity — 3 tool call(s), 3 round(s)" in " ".join(labels)
    assert "Fiscal year end not confirmed" in texts(at.warning)
    assert len(claude.requests) == 3


def test_personal_document_waits_for_approval(claude):
    claude.replies = [reply({"type": "text", "text": "No figures needed."})]
    at = agent_app()
    at.multiselect(key="agent_docs").set_value([BUDGET]).run()
    ask(at, "How did my savings change?")
    assert "Personal" in texts(at.warning) and claude.requests == []

    at.button(key="approve_agent").click().run()
    assert len(claude.requests) == 1
    assert "household_budget.pdf" in claude.requests[0]["messages"][0]["content"]


def test_declining_sends_nothing(claude):
    at = agent_app()
    at.multiselect(key="agent_docs").set_value([BUDGET, NW]).run()
    ask(at, "How did my savings change?")
    at.button(key="cancel_agent").click().run()
    assert claude.requests == []
    assert "nothing was sent to Claude" in texts(at.markdown)


def test_agent_answers_stay_out_of_normal_chat(claude):
    claude.replies = [reply({"type": "text", "text": "No figures needed."})]
    at = agent_app()
    ask(at, "Hello agent")
    at.radio(key="mode").set_value("chat").run()
    assert at.session_state["messages"] == []
    assert not any("Hello agent" in m.value for m in at.markdown)


def test_api_failure_is_shown_safely(claude):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    claude.replies = [anthropic.RateLimitError("error", response=httpx.Response(429, request=request), body=None)]
    at = agent_app()
    ask(at, "Revenue?")
    assert "rate limit" in texts(at.error)


def test_no_documents_selected(claude):
    at = agent_app()
    at.multiselect(key="agent_docs").set_value([]).run()
    at.chat_input(key="agent_input").set_value("Revenue?").run()  # the warning shows on the submitting run
    assert "Select at least one document" in texts(at.warning) and claude.requests == []
