"""
app.py — the main Streamlit application for the Personal AI Document Assistant.

WHAT THIS APP DOES:
  1. Upload PDFs → extract text → split into chunks → embed → store vectors on disk
  2. User asks a question → find matching chunks → send to Claude → show answer + sources

RUN WITH:
  streamlit run app.py
"""

import hashlib
import time
import logging
import streamlit as st
from pathlib import Path
import sys

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).parent))

# Check HTTPS certificates against the Windows certificate store (as browsers
# and pip do), not the certifi list that requests/httpx ship with. Networks
# that inspect HTTPS (antivirus web shields, office networks) use a certificate
# Windows trusts but certifi doesn't, which made every Claude and Hugging Face
# call fail with CERTIFICATE_VERIFY_FAILED.
import truststore
truststore.inject_into_ssl()

from rag import settings
from rag.reindex import reindex_all
from rag.text_chunker import chunk_document
from rag.embeddings import embed_texts
from rag import vector_store
from rag import document_registry
from rag.embeddings import query_cache as embedding_cache
from rag.retriever import results_cache, retrieve_with_info
from rag.agent import run_agent
from rag.answer_generator import MAX_HISTORY_TURNS, generate_answer
from rag.citation_check import REASONS, problems
from security.pdf_validator import (
    PDFValidationError,
    safe_display_name,
    safe_storage_path,
    validate_pdf_bytes,
)
from security.pdf_sandbox import extract_pages_with_timeout
from security.prompt_guard import sanitize_chunk_text, scan_for_injection
from security.privacy_gate import needs_approval, privacy_levels_of

UPLOAD_DIR = Path(__file__).parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)


def render_answer(text: str) -> str:
    """
    Make model or user text safe to show with st.markdown.

    - '$' is escaped: Streamlit reads $...$ as LaTeX math, which silently eats
      the text between two dollar amounts.
    - '![' is escaped: the browser loads a markdown image by itself, so a PDF
      that tricks the model into writing one could send data to any server
      with no click. Escaped, it shows as plain text and nothing is fetched.
    """
    return text.replace("$", r"\$").replace("![", r"!\[")

st.set_page_config(
    page_title="Personal AI Document Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Personal AI Document Assistant")
st.caption("Upload PDFs, ask questions, get answers with sources.")

def _rebuild_index() -> int:
    """Clear chunks, the registry, and the uploaded files the registry tracks. Works on a damaged index."""
    try:
        for record in document_registry.list_all().values():
            (UPLOAD_DIR / Path(record["stored_path"]).name).unlink(missing_ok=True)
    except vector_store.IndexDamagedError:
        pass  # registry unreadable: we can't tell which uploads were ours, so leave them all
    cleared = vector_store.clear_all()
    document_registry.clear_all()
    return cleared


def _show_diagnostics() -> None:
    """Developer panel: cache counts and last timings. Never question text, excerpts or keys."""
    if not st.session_state.get("diagnostics"):
        diagnostics_box.empty()
        return
    with diagnostics_box.container():
        rows = []
        for c in (embedding_cache, results_cache):
            s = c.stats()
            rows.append({"Cache": s["name"], "Hits": s["hits"], "Misses": s["misses"],
                         "Hit rate": "–" if s["hit_rate"] is None else f"{s['hit_rate']:.0%}",
                         "Entries": f"{s['entries']}/{s['max_entries']}",
                         "Memory": f"{s['approx_bytes'] / 1024:.0f} KB", "Expires after": f"{s['ttl_s'] / 60:.0f} min"})
        st.dataframe(rows, hide_index=True)
        if last := st.session_state.get("last_timings"):
            search = "" if last["search_ms"] is None else f"search {last['search_ms']:.0f} ms ({last['cache']}), "
            st.caption(f"Last question: {search}total {last['total_s']:.1f} s.")
        st.caption("These caches skip local work only (embedding, search, reranking), so they save time, not "
                   "Claude API calls or cost. Searches that include a Personal document are never cached.")


# ── Sidebar: Upload + Document Management ───────────────────────────────────
with st.sidebar:
    st.header("📂 Documents")

    # A crash mid-save can leave the index unreadable. Offer a way out instead
    # of a traceback; nothing else on the page can work until it's rebuilt.
    try:
        vector_store.total_chunks()
        document_registry.list_all()
        vector_store.check_compatible()
    except vector_store.IndexDamagedError:
        st.error(
            "The search index is damaged, probably by an interrupted save. "
            "Click **Rebuild index**, then upload your PDFs again."
        )
        if st.button("Rebuild index", key="rebuild_damaged"):
            _rebuild_index()
            st.rerun()
        st.stop()
    except vector_store.IndexOutdatedError as e:
        # Searching would mix vectors from two setups. Rebuild from the stored
        # PDFs instead; nothing is uploaded again or deleted.
        # Informational, not a warning: this is a routine one-time step, not a fault.
        st.info(
            "**One-time update needed.** Your documents were indexed with different search "
            f"settings ({e}). Click **Re-index documents**: it re-reads your stored PDFs, "
            "takes a few seconds, and deletes nothing."
        )
        if st.button("Re-index documents", key="reindex"):
            with st.spinner("Re-indexing your documents…"):
                report = reindex_all(UPLOAD_DIR)
            message = (f"Re-indexed {report['documents']} document(s): {report['chunks']} chunks "
                       f"({report['reused']} reused, {report['embedded']} newly embedded).")
            if report["missing"]:
                message += f" Stored file missing, please re-upload: {', '.join(report['missing'])}."
            if report["dropped_legacy"]:
                message += f" {report['dropped_legacy']} chunk(s) from before document IDs were dropped; re-upload those files."
            st.session_state["flash"] = message
            st.rerun()
        st.stop()

    # A message set right before st.rerun() is wiped by the redraw; show it now.
    if flash := st.session_state.pop("flash", None):
        st.success(flash)

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files to upload.",
    )

    if uploaded_files:
        seen_this_run = set()
        for uf in uploaded_files:
            display_name = safe_display_name(uf.name)

            # getvalue() reads the full buffer without disturbing any read
            # position, so it's safe to call again on every rerun.
            data = uf.getvalue()
            doc_id = hashlib.sha256(data).hexdigest()

            # Widget keys come from the content, and each file is shown once:
            # the same file picked twice would give two widgets one key, which
            # crashes the page.
            if doc_id in seen_this_run:
                st.info(f"ℹ️ {display_name} was selected twice — showing it once.")
                continue
            seen_this_run.add(doc_id)
            file_key = doc_id[:16]

            # Whole-document duplicate detection: identical bytes mean this
            # is the same file, full stop — skip before any parsing, chunking
            # or embedding work happens at all.
            if document_registry.is_indexed(doc_id):
                existing = document_registry.get(doc_id)
                st.info(
                    f"ℹ️ {display_name} is identical to an already-loaded "
                    f"document ('{existing['display_name']}') — skipped."
                )
                continue

            with st.expander(f"📄 {display_name}", expanded=True):
                privacy = st.selectbox(
                    "Privacy level",
                    options=list(document_registry.PRIVACY_LEVELS),
                    index=list(document_registry.PRIVACY_LEVELS).index(document_registry.DEFAULT_PRIVACY),
                    key=f"privacy_{file_key}",
                    help=(
                        "Public — no restriction. "
                        "Personal — you'll be asked to approve sending its excerpts "
                        "to Claude each time it's used in an answer. "
                        "Restricted — never sent to Claude, under any circumstance."
                    ),
                )

                if st.button("Add to index", key=f"add_{file_key}"):
                    save_path = None
                    with st.spinner(f"Processing {display_name}…"):
                        try:
                            # Validate BEFORE writing anything, so a rejected
                            # upload never lands in the uploads directory.
                            validate_pdf_bytes(data, uf.name)

                            # Stored under a random name: a hostile filename
                            # cannot escape the uploads directory or overwrite
                            # an existing file.
                            save_path = safe_storage_path(UPLOAD_DIR)
                            save_path.write_bytes(data)

                            # Extraction runs in an isolated, time-limited
                            # process — see security/pdf_sandbox.py.
                            pages = extract_pages_with_timeout(save_path, display_name)
                            chunks = chunk_document(pages, settings.CHUNK_STRATEGY, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)

                            # Sanitize text and scan for injection phrasing
                            # BEFORE it is ever placed in a prompt or stored.
                            flagged_patterns = set()
                            for chunk in chunks:
                                chunk["text"] = sanitize_chunk_text(chunk["text"])
                                flagged_patterns.update(scan_for_injection(chunk["text"]))
                                chunk["doc_id"] = doc_id

                            texts = [c["text"] for c in chunks]
                            embeddings = embed_texts(texts)
                            new_count = vector_store.add_chunks(chunks, embeddings)

                            document_registry.add(
                                doc_id=doc_id,
                                display_name=display_name,
                                privacy=privacy,
                                stored_path=save_path.name,
                                flagged=bool(flagged_patterns),
                            )

                            if flagged_patterns:
                                st.warning(
                                    f"⚠️ {display_name} contains phrasing that looks like "
                                    "a prompt-injection attempt. It was still indexed — "
                                    "the app treats document content as data, never as "
                                    "instructions — but you should know it's there."
                                )
                            # No st.rerun(): the document list below is drawn
                            # after this, so it already includes the new file,
                            # and the message (and any warning above) stays.
                            st.success(f"✅ {display_name} — {new_count} chunks added ({privacy})")

                        except PDFValidationError as e:
                            if save_path:
                                save_path.unlink(missing_ok=True)
                            st.error(f"❌ {e}")
                        except Exception:
                            # The browser gets a generic message (exception text
                            # can carry internal paths); the full traceback goes
                            # to the terminal so the failure can be diagnosed.
                            logger.exception("Indexing failed for %s", display_name)
                            if save_path:
                                save_path.unlink(missing_ok=True)
                            st.error(f"❌ Could not process {display_name}.")

    st.divider()

    # List loaded documents
    PRIVACY_ICON = {"public": "🌐", "personal": "🔒", "restricted": "⛔"}
    docs = vector_store.list_documents()
    legacy_count = sum(1 for d in docs if d["doc_id"] is None)

    if docs:
        st.subheader("Loaded documents")
        for doc in docs:
            record = document_registry.get(doc["doc_id"]) if doc["doc_id"] else None

            if record:
                badge = PRIVACY_ICON[record["privacy"]]
                if record.get("flagged"):
                    badge += " ⚠️"
            else:
                badge = "⚠️ excluded (pre-dates document IDs)"

            col1, col2 = st.columns([3, 1])
            col1.write(f"📄 {doc['doc_name']} {badge}")

            # No delete for legacy entries — there is no stored_path on record
            # to find the matching file on disk. Rebuild index clears them.
            if doc["doc_id"]:
                if col2.button("🗑", key=f"del_{doc['doc_id']}", help=f"Remove {doc['doc_name']}"):
                    removed = vector_store.remove_document(doc["doc_id"])
                    file_record = document_registry.remove(doc["doc_id"])
                    if file_record:
                        (UPLOAD_DIR / file_record["stored_path"]).unlink(missing_ok=True)
                    st.session_state["flash"] = f"Removed {doc['doc_name']} ({removed} chunks + file deleted)"
                    st.rerun()

        if legacy_count:
            st.caption(
                f"⚠️ {legacy_count} document(s) pre-date privacy classification and "
                "are excluded from answers. Click **Rebuild index** below, then "
                "re-upload them."
            )
    else:
        st.info("No documents loaded yet. Upload a PDF above.")

    # Search settings: apply to the next question, no re-index needed.
    # Defaults come from rag/settings.py (chosen by the Phase 3 and 4 benchmarks).
    with st.expander("🔎 Search settings"):
        st.selectbox(
            "Search method", settings.SEARCH_MODES, key="search_mode",
            index=settings.SEARCH_MODES.index(settings.SEARCH_MODE),
            format_func={"semantic": "Semantic (meaning)", "bm25": "Keyword (BM25)",
                         "hybrid": "Hybrid (both, fused)"}.get,
        )
        st.toggle("Rerank results", value=settings.RERANK_ENABLED, key="rerank",
                  help="A local AI model re-reads the top candidates next to your question and keeps the best. "
                       "About 1 second slower; nothing leaves your computer.")
        st.slider("Candidates to rerank", 5, 50, settings.RERANK_CANDIDATES, key="candidates",
                  disabled=not st.session_state.get("rerank", settings.RERANK_ENABLED))
        st.slider("Excerpts sent to Claude", 1, 10, settings.FINAL_K, key="final_k",
                  help="More excerpts = more context for Claude, and a slightly higher API cost per question.")

    st.toggle("🧪 Developer diagnostics", value=False, key="diagnostics",
              help="Cache hits and timings. Counts only: no questions or document text.")
    diagnostics_box = st.empty()
    _show_diagnostics()

    st.divider()
    st.caption(f"Total chunks stored: {vector_store.total_chunks()}")

    if vector_store.total_chunks() > 0 or document_registry.list_all():
        if st.button("Rebuild index", help="Clear all stored chunks, then re-upload your PDFs."):
            cleared = _rebuild_index()
            st.session_state["flash"] = f"Index cleared ({cleared} chunks). Re-upload your PDFs."
            st.rerun()

# ── Main Area: Chat Interface ────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_personal" not in st.session_state:
    # Set when retrieval returned at least one "personal"-classified chunk:
    # {"question":, "chunks":, "history":}. The answer is NOT generated — and
    # no API call is made — until the user explicitly approves it below.
    st.session_state.pending_personal = None


METHOD_NAMES = {"semantic": "semantic search", "bm25": "keyword search (BM25)", "hybrid": "hybrid search"}


def _evidence(chunks: list[dict], info: dict | None) -> dict | None:
    """What the Evidence details panel shows: ranks, documents, pages, scores, timings. No chunk text."""
    if not info:
        return None
    return {"info": info, "rows": [
        {"final": c["final_rank"], "original": c["original_rank"], "doc_name": c["doc_name"],
         "pages": c.get("pages") or [c["page"]], "score": c.get("rerank_score")}
        for c in chunks
    ]}


def _pages(pages: list[int]) -> str:
    return f"pages {pages[0]}–{pages[-1]}" if len(pages) > 1 else f"page {pages[0]}"


def _render_check(check: dict | None) -> None:
    """One line saying whether every statement is backed by a quoted passage (see rag/citation_check.py)."""
    if not check or check["status"] not in ("verified", "partial"):
        return
    failing = problems(check["claims"])
    if not failing:
        backed = sum(c["status"] == "supported" for c in check["claims"])
        st.caption(f"✅ Answer check: all {backed} statement(s) with facts are backed by a quoted passage.")
        return
    lines = [f"⚠️ **Answer check:** {len(failing)} statement(s) couldn't be confirmed from your documents:"]
    lines += [f"- “{c['text']}” — {REASONS[c['status']]}" for c in failing]
    st.warning(render_answer("\n".join(lines)))


def _render_extras(sources: list[dict], evidence: dict | None, check: dict | None = None) -> None:
    """Answer check, sources with their quotes, a fallback notice, and optional Evidence details under an answer."""
    _render_check(check)
    if evidence and evidence["info"]["rerank_fallback"]:
        st.caption(f"⚠️ Reranking unavailable ({evidence['info']['rerank_fallback']}); "
                   "used the search order instead.")
    if sources:
        with st.expander("📌 Sources"):
            for s in sources:
                st.markdown(render_answer(f"**[{s['n']}] {s['doc_name']}** — {_pages(s['pages'])}"))
                for quote in s["quotes"]:
                    st.markdown(render_answer(f"> {quote}"))
    if evidence:
        info = evidence["info"]
        with st.expander("🔍 Evidence details"):
            method = METHOD_NAMES[info["mode"]] + (" + reranking" if info["reranked"] else "")
            timing = f"search {info['retrieval_ms']:.0f} ms"
            if info["reranked"] or info["rerank_fallback"]:
                timing += f" · reranking {info['rerank_ms']:.0f} ms ({info['candidates']} candidates)"
            st.caption(f"Found with **{method}** · {timing}")
            for r in evidence["rows"]:
                moved = f" (search rank #{r['original']})" if r["original"] != r["final"] else ""
                score = f" · relevance score {r['score']:.2f}" if r["score"] is not None else ""
                st.markdown(render_answer(f"**#{r['final']}**{moved} · {r['doc_name']} — {_pages(r['pages'])}{score}"))
            if info["reranked"]:
                st.caption("Relevance scores compare excerpts with each other; they are not a chance of being correct.")


def _show_answer(result: dict, used_privacy: list[str], evidence: dict | None = None) -> None:
    with st.chat_message("assistant"):
        st.markdown(render_answer(result["answer"]))
        _render_extras(result.get("sources", []), evidence, result.get("check"))
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", []),
        # Shown again on redraw; never sent to Claude (history is role + content only).
        "evidence": evidence,
        "check": result.get("check"),
        # Remembered so a later call that resends this answer as history is
        # gated the same way as the documents it came from.
        "used_privacy": used_privacy,
    })


# ── Mode ─────────────────────────────────────────────────────────────────────
MODES = {"chat": "💬 Normal RAG Chat", "agent": "📊 Financial AI Agent"}
mode = st.radio("Mode", list(MODES), format_func=MODES.get, horizontal=True, key="mode",
                label_visibility="collapsed")


# ── Financial AI Agent (rag/agent.py) ────────────────────────────────────────
# A separate conversation: agent answers never become normal-chat history, and
# each agent question is sent on its own, without earlier turns.

def _amount(fig: dict | None) -> str:
    if not fig:
        return "missing"
    currency = f" {fig['currency']}" if fig.get("currency") else ""
    return f"{fig['value']} {fig['unit']}{currency} ({fig['period']}) [{fig['passage']}]"


def _growth_cell(row: dict) -> str:
    calc = row["calculated"]
    if not calc:
        return "missing " + " and ".join(row.get("missing", []))
    if calc["growth_percent"] is None:
        return "undefined"
    return f"{calc['growth_percent']}% ({calc['direction']})"


def _agent_summary(result: dict) -> str:
    u = result["usage"]
    return f"{u['tool_calls']} tool call(s), {u['rounds']} round(s), {u['seconds']} s"


def _render_agent_result(result: dict) -> None:
    """Answer, answer check, figures table, warnings, sources and tool activity of one agent run."""
    show = {"error": st.error, "stopped": st.warning}.get(result["status"], st.markdown)
    show(render_answer(result["answer"]))
    if result["status"] == "verified":
        st.caption("✅ Answer check: every figure matches a searched passage or a Python calculation.")
    elif result["status"] == "partial":
        lines = ["⚠️ **Answer check:** some statements couldn't be confirmed from your documents:"]
        lines += [f"- “{p['text']}” — {p['reason']}" for p in result["check"]["problems"]]
        st.warning(render_answer("\n".join(lines)))

    rows = result["calculations"]
    if rows:
        st.markdown("**Figures** — values as reported in the documents; change and growth calculated by Python")
        st.dataframe([{
            "Company": r.get("company") or "",
            "Metric": r["metric"],
            "Previous": _amount(r["reported"].get("previous")),
            "Current": _amount(r["reported"].get("current")),
            "Change": f"{r['calculated']['change']} {r['calculated']['change_unit']}" if r["calculated"] else "",
            "Growth": _growth_cell(r),
        } for r in rows], hide_index=True, use_container_width=True)
    comparison = result["comparison"]
    if comparison and comparison["higher_growth"]:
        st.markdown(render_answer(f"**Higher growth in {comparison['metric']}:** {comparison['higher_growth']}"))
    warnings = (comparison["warnings"] if comparison else []) + [w for r in rows for w in r.get("warnings", [])]
    if warnings:
        st.warning(render_answer("**Check before relying on this:**\n" + "\n".join(f"- {w}" for w in warnings)))
    if comparison:
        st.caption(comparison["scope_note"])

    if result["sources"]:
        with st.expander("📌 Sources"):
            for s in result["sources"]:
                st.markdown(render_answer(f"**[{s['label']}] {s['doc_name']}** — {_pages(s['pages'])}"))
                st.markdown(render_answer("> " + s["text"].replace("\n", "\n> ")))
    with st.expander(f"🛠 Tool activity — {_agent_summary(result)}"):
        for s in result["steps"]:
            mark = "✅" if s["ok"] else "❌"
            st.markdown(render_answer(f"{mark} Round {s['round']} · **{s['tool']}** · {s['ms']:.0f} ms"))
            st.code(s["input"], language="json")
            if s["error"]:
                st.caption(render_answer(f"Refused: {s['error']}"))
        for error in result["errors"]:
            st.caption(render_answer(error))
        u = result["usage"]
        st.caption(render_answer(f"{u['input_tokens']:,} input + {u['output_tokens']:,} output tokens · "
                                 f"about ${u['cost_usd']:.3f}"))


def _ask_agent(question: str, doc_ids: list[str], approved: bool) -> None:
    with st.chat_message("assistant"):
        with st.status("The agent is working…", expanded=True) as status:
            result = run_agent(question, set(doc_ids), personal_approved=approved, on_progress=status.write)
            status.update(label=f"Agent finished: {_agent_summary(result)}", expanded=False,
                          state="error" if result["status"] == "error" else "complete")
        _render_agent_result(result)
    st.session_state.agent_messages.append({"role": "assistant", "result": result})
    st.session_state.last_timings = {"search_ms": None, "cache": None, "total_s": result["usage"]["seconds"]}
    _show_diagnostics()


if mode == "agent":
    st.session_state.setdefault("agent_messages", [])
    st.session_state.setdefault("pending_agent", None)
    registry = document_registry.list_all()
    usable = {d: r for d, r in registry.items() if r["privacy"] in ("public", "personal")}
    st.caption("Ask a financial question. Claude chooses from three tools: document search, a growth "
               "calculator and a comparison. Python runs them and checks every figure. Each question "
               "is sent on its own, without earlier turns.")
    # Personal documents are opt-in: selecting one means an approval prompt per question.
    st.session_state.setdefault("agent_docs", [d for d, r in usable.items() if r["privacy"] == "public"])
    st.session_state.agent_docs = [d for d in st.session_state.agent_docs if d in usable]
    selected = st.multiselect(
        "Documents the agent may use", list(usable), key="agent_docs",
        format_func=lambda d: f"{PRIVACY_ICON[usable[d]['privacy']]} {usable[d]['display_name']}")
    if len(registry) > len(usable):
        st.caption(f"⛔ {len(registry) - len(usable)} Restricted document(s) are never sent to Claude, "
                   "so they aren't listed.")
    if not usable:
        st.info("Upload a Public or Personal PDF to use the agent.")

    for msg in st.session_state.agent_messages:
        with st.chat_message(msg["role"]):
            if "result" in msg:
                st.caption(f"Agent finished: {_agent_summary(msg['result'])}")
                _render_agent_result(msg["result"])
            else:
                st.markdown(render_answer(msg["content"]))

    pending = st.session_state.pending_agent
    if pending is not None:
        personal = sorted(usable[d]["display_name"] for d in pending["doc_ids"]
                          if d in usable and usable[d]["privacy"] == "personal")
        st.warning(f"This question would send passages from **Personal** document(s) ({', '.join(personal)}) "
                   f"to the Claude API, over up to {settings.AGENT_MAX_CYCLES} rounds. Proceed?")
        col1, col2 = st.columns(2)
        if col1.button("✅ Send to Claude", key="approve_agent"):
            st.session_state.pending_agent = None
            _ask_agent(pending["question"], pending["doc_ids"], approved=True)
            st.rerun()
        elif col2.button("❌ Don't send", key="cancel_agent"):
            st.session_state.pending_agent = None
            st.session_state.agent_messages.append({"role": "assistant", "content": (
                "Okay — nothing was sent to Claude. Unselect the Personal documents to ask without them.")})
            st.rerun()
    elif question := st.chat_input("Ask a financial question, e.g. compare two companies' revenue growth",
                                   key="agent_input", disabled=not usable):
        if not selected:
            st.warning("Select at least one document for the agent to use.")
        else:
            st.session_state.agent_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(render_answer(question))
            if any(usable[d]["privacy"] == "personal" for d in selected):
                # Nothing is sent until the user approves, on the next run, above.
                st.session_state.pending_agent = {"question": question, "doc_ids": list(selected)}
                st.rerun()
            else:
                _ask_agent(question, selected, approved=False)

    if st.session_state.agent_messages and st.button("🗑 Clear agent chat", key="clear_agent_chat"):
        st.session_state.agent_messages = []
        st.session_state.pending_agent = None
        st.rerun()
    st.stop()


# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(render_answer(msg["content"]))
        _render_extras(msg.get("sources", []), msg.get("evidence"), msg.get("check"))

# Approval gate: a Personal-classified answer is waiting on a yes/no click.
# Rendered before the chat input so it takes priority over asking a new question.
if st.session_state.pending_personal is not None:
    pending = st.session_state.pending_personal
    personal_docs = sorted({
        c["doc_name"] for c in pending["chunks"] if c.get("privacy") == "personal"
    })
    if personal_docs:
        st.warning(
            f"This answer would send excerpts from **Personal** document(s) "
            f"({', '.join(personal_docs)}) to the Claude API. Proceed?"
        )
    else:
        st.warning(
            "This answer would resend earlier replies that used **Personal** "
            "documents to the Claude API, as conversation context. Proceed?"
        )
    col1, col2 = st.columns(2)
    approve = col1.button("✅ Send to Claude", key="approve_personal")
    cancel = col2.button("❌ Don't send", key="cancel_personal")

    if approve:
        with st.spinner("Generating answer…"):
            result = generate_answer(pending["question"], pending["chunks"], history=pending["history"])
        # Tagged personal even if only the history was: this answer was built
        # with Personal content in its context.
        used = sorted(set(privacy_levels_of(pending["chunks"])) | {"personal"})
        _show_answer(result, used, pending.get("evidence"))
        st.session_state.pending_personal = None
        st.rerun()
    elif cancel:
        _show_answer({
            "answer": "Okay — I won't send that Personal data to Claude. Ask something else, or mark the document Public if you'd like it answered automatically.",
            "sources": [],
        }, [])
        st.session_state.pending_personal = None
        st.rerun()

# Input — only offered once any pending approval is resolved.
elif question := st.chat_input("Ask a question about your documents…"):
    if vector_store.total_chunks() == 0:
        st.warning("Please upload at least one PDF document first.")
    else:
        # Capture the conversation so far BEFORE adding the current question,
        # so the question is not part of its own history.
        history = list(st.session_state.messages)

        # Show user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(render_answer(question))

        started = time.perf_counter()
        with st.spinner("Searching documents…"):
            rerank = st.session_state.get("rerank", settings.RERANK_ENABLED)
            chunks, info = retrieve_with_info(
                question,
                top_k=st.session_state.get("final_k", settings.FINAL_K),
                # The follow-up rewriter is a Claude call that runs before any
                # approval prompt. Once the conversation holds a Personal
                # answer, skip it and search with the question as typed.
                history=None if needs_approval([], history[-MAX_HISTORY_TURNS:]) else history,
                mode=st.session_state.get("search_mode", settings.SEARCH_MODE),
                rerank=rerank,
                candidates=st.session_state.get("candidates", settings.RERANK_CANDIDATES),
            )
        evidence = _evidence(chunks, info)

        # Only the turns that will actually be resent (see trim_history).
        if needs_approval(chunks, history[-MAX_HISTORY_TURNS:]):
            # Stop here. No answer is generated and no API call is made until
            # the user explicitly approves on the next run, above.
            st.session_state.pending_personal = {
                "question": question,
                "chunks": chunks,
                "history": history,
                "evidence": evidence,
            }
            st.rerun()
        else:
            with st.spinner("Generating answer…"):
                result = generate_answer(question, chunks, history=history)
            _show_answer(result, privacy_levels_of(chunks), evidence)
            st.session_state.last_timings = {"search_ms": info["retrieval_ms"] + info["rerank_ms"],
                                             "cache": info["cache"], "total_s": time.perf_counter() - started}
            _show_diagnostics()

# Clear chat button
if st.session_state.messages:
    if st.button("🗑 Clear chat", key="clear_chat"):
        st.session_state.messages = []
        # A pending approval belongs to the conversation being cleared;
        # approving it later would resend the history the user just wiped.
        st.session_state.pending_personal = None
        st.rerun()
