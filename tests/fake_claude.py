"""A scripted stand-in for the Claude client, and replies for the agent tests. No network, no API key."""
import copy
import itertools
import json
from types import SimpleNamespace

from tests.finance_docs import CB_IS, NW_IS

_ids = itertools.count(1)


class FakeClaude:
    """Stands in for anthropic.Anthropic: replays scripted replies and records every request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(copy.deepcopy(request))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply(request) if callable(reply) else reply

    def sent(self) -> str:
        """Everything sent to Claude, as one string."""
        return json.dumps(self.requests, default=str)


def reply(*blocks, stop=None, tokens=(1000, 200)):
    stop = stop or ("tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn")
    return SimpleNamespace(content=list(blocks), stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1]))


def tool(name, **arguments):
    return {"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": name, "input": arguments}


def text(t):
    return {"type": "text", "text": t}


def labels(request) -> dict[str, str]:
    """Passage text -> label, from the search results already in the request."""
    found = {}
    for message in request["messages"]:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") == "tool_result" and not block["is_error"]:
                for r in json.loads(block["content"]).get("results", []):
                    found[r["text"]] = r["passage"]
    return found


def tool_results(request) -> list[dict]:
    return [b for m in request["messages"] if isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_result"]


def fig(value, period, passage, unit="millions", currency="USD"):
    return {"value": value, "unit": unit, "currency": currency, "period": period, "passage": passage}


SEARCH_BOTH = (tool("search_documents", query="Northwind Robotics total revenue"),
               tool("search_documents", query="Cobalt Harbor Logistics total revenue"))


def compare_reply(request):
    p = labels(request)
    return reply(tool("prepare_comparison", metric="Total revenue", companies=[
        {"company": "Northwind Robotics", "current": fig(412.6, "FY2024", p[NW_IS]), "previous": fig(368.1, "FY2023", p[NW_IS])},
        {"company": "Cobalt Harbor Logistics", "current": fig(856.3, "FY2024", p[CB_IS]), "previous": fig(790.4, "FY2023", p[CB_IS])},
    ]))


def answer_reply(request):
    p = labels(request)
    return reply(text(f"Northwind Robotics' total revenue rose from 368.1 to 412.6 USD million [{p[NW_IS]}], "
                      f"a calculated growth of 12.09%. Cobalt Harbor Logistics' rose from 790.4 to 856.3 "
                      f"[{p[CB_IS]}], a calculated growth of 8.34%. Higher growth alone doesn't show better "
                      "overall performance."))
