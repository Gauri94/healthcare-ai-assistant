"""App settings, loaded from environment variables and the .env file.

CONCEPT (12-factor apps): configuration that changes between environments
(your laptop, CI, production) lives in ENVIRONMENT VARIABLES, not in code.
Secrets especially: the API key stays in .env (git-ignored) locally, and in a
secrets manager in production. The code only ever says "give me the key".

CONCEPT (pydantic-settings): BaseSettings works like a Pydantic BaseModel, but
fills its fields from environment variables (matched by name, case-insensitive)
and from .env. Values are type-checked: DAILY_LLM_BUDGET_USD=abc fails at
startup with a clear error, not halfway through a member's chat.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # SECURITY: SecretStr hides the value when printed or logged:
    #   print(settings.openrouter_api_key)  ->  **********
    # You must call .get_secret_value() to use it, which makes accidental leaks
    # (in logs, error pages, tracebacks) much less likely.
    # Default None = no key configured -> the app runs in rule-based fallback mode.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # CONCEPT: the model is CONFIGURATION, not code. Switching to another model is
    # a one-line .env change, e.g. LLM_MODEL=openai/gpt-5-mini. This makes model
    # bake-offs (same evals, different models) trivial.
    llm_model: str = "anthropic/claude-haiku-5.5"

    # Which agent implementation answers /chat:
    #   "langgraph" = app/graph_agent.py (LangGraph, remembers earlier turns)
    #   "loop"      = app/llm_agent.py   (hand-written loop, one turn at a time)
    # PYTHON: Literal[...] restricts the value to these exact strings; anything
    # else in .env fails validation at startup.
    agent_engine: Literal["langgraph", "loop"] = "langgraph"

    # Prices in USD per 1 million tokens, from OpenRouter's model list (Nov 2026).
    # If you change llm_model, update these too, or the spend tracker will be wrong.
    llm_price_input_per_m: float = 0.10
    llm_price_output_per_m: float = 0.50

    # ---- Guardrails on cost and runaway behaviour ----
    # max_tokens caps the output of ONE LLM call (output tokens are the expensive ones).
    # M10 step 4b-1b: 600 -> 1500. The cap counts everything the model writes, most
    # likely including reasoning the API doesn't show us: replies of 65 to 125 words hit
    # 600 and stopped mid-sentence (3 of 216 saved replies), and others came within 30
    # tokens of it. A cap is a LIMIT, not a target: a reply that needs 200 tokens still
    # costs 200. 1500 is 2.5 times the old cap and about 11 s at the measured 7 ms a
    # token, inside llm_timeout_s.
    llm_max_tokens: int = Field(default=1500, gt=0)
    # Max LLM calls in one agent loop. Stops a confused model from calling tools forever.
    max_agent_steps: int = 5
    # Give up on one LLM call after this many seconds.
    llm_timeout_s: float = 20.0
    # The app's own SPEND CAP: once today's LLM spend reaches this, the assistant
    # switches to rule-based fallback mode until tomorrow. A KILL SWITCH too:
    # set it to 0 to turn the LLM off instantly without a code change.
    daily_llm_budget_usd: float = 0.50

    # ---- M11 step 1: RATE LIMITS on /chat and /chat/confirm (app/rate_limit.py) ----
    # burst = messages that may come at once; per_hour = how fast the allowance comes back.
    # Per visitor IP: 10 at once, then 1 a minute, so at most about 70 replies (about $0.05)
    # in the first hour. The $0.50 day then needs 10 or more visitors, not one script.
    # Per member: twice that, because several visitors may share one demo login.
    # PYTHON: gt=0 refuses 0 at startup. "0 per hour" would lock a key out for good
    # after its burst; to switch the LLM off, DAILY_LLM_BUDGET_USD=0 is the kill switch.
    rate_limit_ip_burst: int = Field(default=10, gt=0)
    rate_limit_ip_per_hour: float = Field(default=60, gt=0)
    rate_limit_member_burst: int = Field(default=20, gt=0)
    rate_limit_member_per_hour: float = Field(default=120, gt=0)

    # ---- M9 step 4b: RETENTION (app/graph_agent.py, section 6) ----
    # A conversation's history (the member's words, tool results with claims and
    # balances, the replies) is DELETED after this many minutes without a message.
    # PYTHON: Field(gt=0) rejects 0 or less at startup: 0 would mean "no memory at all"
    # and a negative number would be a typo, so the server refuses to start.
    conversation_retention_minutes: float = Field(default=30, gt=0)
    # How often the background job looks for idle conversations to delete.
    retention_sweep_seconds: float = Field(default=60, ge=0)

    # ---- M10 step 3: the LLM JUDGE (scripts/llm_judge.py), an offline eval tool ----
    # None = the same model as llm_model. CONCEPT (SELF-PREFERENCE): a model grading
    # its own replies tends to rate them higher, so when the judge grades the agent's
    # real replies (step 4), a different, ideally stronger, model is the safer choice.
    # On our hand-written replies (step 3) it matters less. Cost is computed with the
    # llm_price_* settings above, so a different judge model makes the estimate rough.
    judge_model: str | None = None


# PYTHON: @lru_cache (from functools) REMEMBERS a function's return value. Calling
# the function again with the SAME arguments returns the saved result instead of
# running the body again. The cache is keyed by the arguments:
#
#     @lru_cache
#     def slow_square(n):
#         print(f"computing {n}...")
#         return n * n
#
#     slow_square(4)   # prints "computing 4...", returns 16
#     slow_square(4)   # prints nothing: returns the remembered 16 instantly
#     slow_square(5)   # new argument, so it computes again
#
# LRU = "Least Recently Used": when the cache is full (128 entries by default),
# the entry used longest ago is thrown away first.
#
# CONCEPT: on a function with NO arguments there's only one possible key, so the
# body runs EXACTLY ONCE and every later call gets the same object back. That's a
# simple way to make a SINGLETON (one shared instance for the whole app). Here it
# means the .env file is read and validated on the first call only, not on every
# request.
#
# Two extra tools lru_cache adds to the function:
#   get_settings.cache_clear()  -> forget the cached value; the next call recomputes.
#                                  Tests use this to reload settings after changing
#                                  environment variables.
#   get_settings.cache_info()   -> hits, misses and current size of the cache.
#
# When NOT to use it:
#   - results that should change over time ("current time", "today's spend"): the
#     cache would keep returning a stale value. That's why SpendTracker doesn't use it.
#   - unhashable arguments (lists, dicts): arguments become dictionary keys, so they
#     must be hashable. Strings, numbers and tuples are fine.
#   - methods on objects, with care: the cache holds a reference to `self`, which can
#     keep objects in memory longer than you'd expect.
@lru_cache
def get_settings() -> Settings:
    return Settings()
