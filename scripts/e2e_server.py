"""M13 step 5: the REAL app with a FAKE model, for the Playwright tests in web/e2e/.

    uv run python -m scripts.e2e_server            # port 8002
    uv run python -m scripts.e2e_server --port 8010

Playwright starts this itself (web/playwright.config.ts); you rarely run it by hand.

CONCEPT (END-TO-END WITHOUT THE MODEL): an e2e test drives a real browser against the
real server: auth, rate limits, the safety rules, the graph, the confirm endpoint, the
citation check. Only the LLM is replaced, because a real model costs money and answers
differently each run, and a test that sometimes fails teaches nobody anything.

SECURITY: this is a SEPARATE entry point, not a setting of the app. The app itself has
no "fake model" switch, so no wrong environment variable can turn one on in a real
deployment. And two guards keep every request on this machine:
  1. the API key is replaced by a fake one (an environment variable wins over .env), so
     even if a request DID go out, it couldn't spend anything;
  2. the provider URL points at a closed local port, so it couldn't go out anyway.
COST: $0. No key is read, no network is used (after the embedding model is cached).
"""

import argparse
import json
import os
import re
from functools import lru_cache

# BEFORE importing app: settings are read once, from the environment first, then .env.
os.environ["OPENROUTER_API_KEY"] = "e2e-fake-key-not-real"          # guard 1
os.environ["OPENROUTER_BASE_URL"] = "http://127.0.0.1:9/closed"     # guard 2 (port 9: nothing listens)
os.environ["AGENT_ENGINE"] = "langgraph"                            # the engine that can confirm
os.environ["DAILY_LLM_BUDGET_USD"] = "1000"                         # fake tokens still count as spend
# Every Playwright test runs from 127.0.0.1, so the default limits (10 per IP at once)
# would refuse the 11th chat of a run. Real limits are tested in tests/test_rate_limit.py.
os.environ["RATE_LIMIT_IP_BURST"] = "1000"
os.environ["RATE_LIMIT_MEMBER_BURST"] = "1000"

import uvicorn  # noqa: E402  (PYTHON: imports after code on purpose; see the comment above)
from openai.types.chat import ChatCompletion  # noqa: E402

from app import actions, llm_agent  # noqa: E402
from app.main import app  # noqa: E402


def _completion(message: dict, finish_reason: str) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "e2e", "object": "chat.completion", "created": 0, "model": "e2e-fake",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    })


def _text(content: str) -> ChatCompletion:
    return _completion({"role": "assistant", "content": content}, "stop")


def _tool(name: str, arguments: dict) -> ChatCompletion:
    call = {"id": "call_e2e", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return _completion({"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls")


class RuleModel:
    """Stands in for AsyncOpenAI, answering by RULES on the conversation so far.

    CONCEPT (RULES, NOT A SCRIPT): tests/conftest.py's FakeLLM returns a list of replies
    in order, which suits one test in one process. Here one server serves every browser
    test, in any order, so each answer must depend only on what was asked:
      - the last message is a tool result -> answer from it (citing a REAL source_id
        from the search, so the server's citation check keeps it);
      - the member asks for a card        -> request_id_card (the confirm flow);
      - a referral or coverage question   -> search_plan_documents;
      - a deductible question             -> get_deductible;
      - anything else                     -> a plain sentence.
    """

    def __init__(self) -> None:
        self.chat = self          # so `client.chat.completions.create` works
        self.completions = self

    async def create(self, *, messages, **kwargs) -> ChatCompletion:
        last = messages[-1]
        if last["role"] == "tool":
            return _answer_from(json.loads(last["content"]))
        asked = str(last.get("content") or "").lower()
        if "card" in asked:
            card = next((c for c in ("dental", "vision") if c in asked), "medical")
            return _tool("request_id_card", {"card": card})
        if "referral" in asked or "covered" in asked:
            return _tool("search_plan_documents", {"query": asked})
        if "deductible" in asked:
            return _tool("get_deductible", {})
        return _text("I can help with your claims, coverage, deductible and ID cards.")

    async def close(self) -> None:
        pass


def _answer_from(result: dict) -> ChatCompletion:
    sections = result.get("sections")
    if sections:
        first = sections[0]
        # The [marker] goes right after the sentence it supports, as the real prompt asks.
        return _text(f"Your plan documents answer this in the section \"{first['section']}\". "
                     f"[{first['source_id']}]")
    # PYTHON: a regex on the JSON text finds the first "remaining" wherever it sits in
    # get_deductible's result (the individual amount comes first).
    remaining = re.search(r'"remaining": (\d+(?:\.\d+)?)', json.dumps(result))
    if remaining:
        return _text(f"You have ${float(remaining[1]):,.0f} left on your deductible.")
    return _text("I couldn't find that in your plan documents.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8002)
    port = parser.parse_args().port
    # The same swap tests/conftest.py makes: llm_agent looks up _client() at each call.
    # lru_cache, because close_client() at shutdown uses cache_info() and cache_clear().
    fake = RuleModel()
    llm_agent._client = lru_cache(lambda: fake)  # type: ignore[assignment]
    # SDET (TEST ISOLATION): one server serves every browser test, and orders are kept
    # for its whole run. The app refuses a second card of the same kind within 14 days,
    # so the FIRST test that ordered Asha's dental card made every later one fail,
    # depending on the order the tests ran in (measured: 5 of 9 failed on the first run).
    # Each test must stand alone, so the wait is off HERE. The 14-day rule itself is
    # tested in tests/test_actions.py.
    actions.REORDER_WAIT_DAYS = 0
    # 127.0.0.1 only: this server is for the browser on this machine, never the network.
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
