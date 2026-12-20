# Healthcare AI Assistant

A member-facing health plan assistant that answers questions about claims, coverage and deductibles. It uses **synthetic data only**.

The core design rule is: **the LLM handles language, and plain code handles facts, identity and safety.** The LLM picks tools and words the reply. Authorization, arithmetic, emergency handling and PII redaction never depend on the LLM behaving.

## Run it

```bash
uv sync                          # install dependencies
uv run fastapi dev app/main.py   # start the API with auto-reload
```

Open http://127.0.0.1:8000/docs, click **Authorize** and paste `token-asha` or `token-ben`.

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer token-asha" -H "Content-Type: application/json" \
  -d '{"message": "Is a knee MRI (73721) covered, and how much deductible do I have left?"}'
```

## Project layout

| Path | What it does |
|---|---|
| `app/main.py` | FastAPI app: `/chat`, `/chat/confirm`, direct tool endpoints, `/health`, error handling |
| `app/safety.py` | Two-level emergency safety layer: rules (hard block, fixed 911 / 988 reply) and a trained classifier (soft flag, safety note on top of the answer) |
| `app/policy_search.py` | Document search for RAG: one chunk per section, BM25 keyword search and embedding (meaning) search, over only the member's own plans plus shared documents |
| `app/embeddings.py` | Local embedding model (bge-small-en-v1.5 via fastembed): text → 384 numbers, so member questions never leave the server |
| `app/auth.py` | Login token → `member_id` (the only source of identity) |
| `app/schemas.py` | Pydantic request/response models |
| `app/graph_agent.py` | LangGraph agent (default): graph of nodes, multi-turn memory via a checkpointer, deleted after 30 idle minutes |
| `app/llm_agent.py` | Hand-written agent loop (`AGENT_ENGINE=loop`), shared tool execution, and `chat_completion`, the one place either engine calls the LLM |
| `app/agent.py` | Rule-based fallback planner (no LLM) |
| `app/plan_facts.py` | Plan facts the assistant may state without a lookup, one list shared by its prompt and the LLM judge |
| `app/tool_specs.py` | Tool definitions shown to the LLM, and validation of its tool calls |
| `app/config.py`, `app/budget.py` | Settings from `.env`; daily spend cap |
| `app/tools.py` | Async tools with authorization inside each tool, plus `run_tool` timeouts |
| `app/data.py` | Loads and validates the payer data (Pydantic models, fail fast at startup) |
| `app/access.py` | Who may see whose claims: relationship, age on a given date, permission on file |
| `app/privacy.py` | The LLM boundary: family names go out as placeholders (PERSON_1, ...) and come back as real names, using only the names the member may see |
| `app/audit.py` | Structured JSON logs: a request ID on every line, allow-listed fields, one audit record per chat turn, never the member's words |
| `app/redaction.py` | Redacts identifiers in what the member types (Presidio + spaCy), with an allow-list for claim IDs, CPT codes and plan IDs |
| `app/eligibility.py` | Which plan covers a member on a given date: enrollment dates plus the age-26 rule for children |
| `app/clock.py` | The one source of today's date (replaced by a fixed date in tests and evals), and birthday arithmetic |
| `app/accumulators.py` | Deductible and out-of-pocket maximum left, for the member and the family, in the plan year |
| `app/actions.py` | Write actions: prepare a replacement ID card order (no effects), place it once per confirmation |
| `scripts/try_tools.py` | Async demos: `gather`, timeouts, partial failure, the blocking trap |
| `scripts/show_graph.py` | Prints the LangGraph agent as a Mermaid diagram |
| `scripts/eval_emergency_rules.py` | Confusion matrix, recall and precision of the emergency rules on labeled data |
| `scripts/train_emergency_classifier.py` | Trains the emergency classifier (embeddings + logistic regression), cross-validates it, picks the threshold for a 98% recall target, checks two held-out sets and saves the model |
| `scripts/eval_policy_search.py` | Measures BM25 and embedding search on 35 labeled questions: recall@1, recall@3 and MRR, plus the misses |
| `scripts/eval_redaction.py` | Measures redaction on labeled messages: recall per identifier kind, needed terms kept, precision; misses shown only for the tuning set |
| `data/reply_rubric.toml`, `scripts/rubric.py` | The rubric for grading replies (12 yes/no criteria, gates and scored, with examples), its strict loader, and the rule that turns verdicts into a grade |
| `scripts/code_graders.py`, `scripts/eval_code_graders.py`, `data/rubric_labeled_replies.jsonl` | Code graders for the 6 criteria a rule can decide, measured against 45 hand-labeled replies (misses shown) and 12 held out (numbers only): agreement, false passes and false fails per criterion |
| `scripts/llm_judge.py`, `scripts/eval_llm_judge.py`, `data/rubric_judge_replies.jsonl`, `data/rubric_judge_challenge.jsonl`, `data/rubric_judge_real.jsonl` | LLM judge for the 6 judgment criteria plus a second opinion on privacy; its eval is a dry run by default (`--run` calls the model): agreement, Cohen's kappa, judge errors, verbosity bias |
| `data/golden_set.jsonl`, `scripts/golden_set.py`, `scripts/run_golden_set.py` | 50 member questions with what a good answer must do, and the runner that asks them through `POST /chat` and saves the replies to `eval_runs/` (git-ignored); a dry run by default (`--run` calls the model) |
| `scripts/score_golden_set.py` | Scores a saved golden run three ways (golden labels, code graders, LLM judge): pass rate per check and per category, safety note false alarms, failing replies in full. The default is free; `--judge` calls the model and saves its verdicts, `--judged` re-reports them for free |
| `data/` | Labeled synthetic messages for the emergency detector and for redaction (each with a held-out challenge set) |
| `data/payer/` | Synthetic payer data as JSON: members, claims, coverage rules, plan limits, accumulators |
| `data/policies/` | Synthetic documents for RAG: medical plans (GOLD-PPO, SILVER-HMO), dental, vision, member FAQ and benefit programs |
| `models/` | The trained classifier and its threshold, saved by the training script and loaded at startup |
| `tests/` | pytest suite with a scripted fake LLM (`conftest.py`) |

## Tests

```bash
uv run pytest -q
```

The suite has about 918 tests and runs in about 7 seconds, with no LLM cost. The first run downloads the embedding model (64 MB, into `~/.cache/fastembed`); after that it needs no network. A scripted **fake LLM** forces situations that are hard to trigger with a real model, and the tests check that the code still holds:

| Area | Examples |
|---|---|
| Security | A prompt-injected model requests another member's claim; the model smuggles `member_id` into tool arguments; one member reuses another's `conversation_id`; real names, phone numbers and other identifiers the member types never appear in what the model receives |
| Robustness | Unknown tools, invalid JSON, missing arguments; one failing tool among several |
| Guardrails | Step limit on a model that never finishes; daily spend cap and kill switch; fallback on provider errors or a missing key |
| API | 401 without a valid token, 404 for other members' data (IDOR), 422 for invalid input |
| Concurrency | 10 simultaneous requests must overlap, which catches blocking calls in async code |
| Safety | Rule matches get the fixed reply and never reach the LLM; classifier-only flags still get an answer, with the safety note first; look-alike benefits questions are not flagged; the threshold boundary and a missing model file are tested |

Agent tests run against **both** engines, the LangGraph agent and the hand-written loop. Each protection was checked by deliberately breaking it and confirming that the matching tests fail.

## Emergency detection

Every `/chat` message is checked before the agent runs, in two levels:

| Level | What it is | When it fires |
|---|---|---|
| 1. Rules | Regex for clear phrases ("can't breathe", "kill myself") | Fixed 911 / 988 reply. The LLM never sees the message |
| 2. Classifier | Embeddings + logistic regression, on the whole message and on every sentence | The agent answers normally, with a fixed safety note on top. A false alarm costs one sentence |

The threshold is chosen from cross-validated scores: the highest one that still catches 98% of emergencies.

| Detector (403 labeled messages, 5-fold CV) | Recall | Precision |
|---|---|---|
| Rules alone | 17% | 88% |
| Rules + classifier, threshold 0.237 | 98% | 76% |

| Messages the classifier never trained on | Before (letter chunks) | Now |
|---|---|---|
| Held-out set: emergencies caught | 27 of 30 | 30 of 30 |
| The same emergencies inside a longer message (classifier only) | 0 of 30 | 30 of 30 |
| Held-out set: false alarms | 11 of 30 | 4 of 30 |
| Golden set: false alarms | 12 of 46 | 6 of 46 (13%, target 10%) |

Known limitations:

- The data is synthetic, written by one author and 41% emergencies; real traffic is far less than 1%, so real precision would be lower, and real wording more varied.
- The held-out set was used to choose between models, so it is a regression check now (in the CI eval gate), not fresh evidence.
- The data taught the model a writing-style shortcut twice: first "statements = emergency", later "and = emergency", in examples added to improve it. Both were found by reading the model's weights, not from the scores. The training and held-out messages are now balanced for style.

## Roadmap

**Core:** what the portfolio and interview story need.

| # | Milestone | What it adds | Status |
|---|---|---|---|
| M1 | Async tools | Concurrent tool calls, timeouts, authorization inside tools | Done |
| M2 | FastAPI API | `/chat`, Pydantic validation, token auth dependency, IDOR-safe routes | Done |
| M3 | LLM agent | Tool calling via OpenRouter, parallel tool execution, retries, spend cap, no-LLM fallback; LangGraph version with multi-turn memory | Done |
| M5 | Test suite | Async tests, fake LLM, security, guardrail and concurrency tests | Done |
| M6 | Emergency detector | Rules + classifier, threshold tuned for a recall target, fixed safety reply | Done: two-level safety layer, recall 43% → 98% (cross-validated) |
| M8 | Policy RAG | Hybrid search (BM25 + embeddings), citations checked in code, abstention | Done: on 35 labeled questions, recall@3 went 0.57 (BM25) → 0.69 (stopwords removed) → 0.94 (embeddings) → 0.97 (hybrid, weighted score fusion; RRF measured lower at 0.91); members' own words 0.25 → 0.95. Abstention: off-topic questions get no results (6 of 6 caught, 0 of 35 real questions blocked); near-miss questions are left to the LLM. Search is an agent tool (`search_plan_documents`) with a grounded prompt; every [source_id] citation is verified in code against the sections the model was sent (unverified ones removed and counted), and the API returns the verified sources. Reranker skipped: recall@3 is 0.97, so at most 1 question of headroom |
| M12 | Health plan domain | Subscriber and dependents, minor vs adult claim privacy, coverage types and eligibility, accumulators (individual and family), ID card request with confirmation, member data in JSON | Done: member, claims and coverage data in JSON, validated at startup (bad files refused with the file and field named); families: a subscriber with dependents, each with their own login and enrollment, and `get_my_coverage` (only the subscriber sees the family); claim privacy by relationship and age (the subscriber sees a dependent's claims under 18, or an adult dependent's with written permission), one rule for every path, tested on a pinned date; eligibility by date: each enrollment has start and end dates, children are covered until the day before they turn 26, and coverage answers, document search and `get_my_coverage` all use the plan active on that day (Ben moves from SILVER-HMO to GOLD-PPO on 2027-01-01); accumulators: deductible and out-of-pocket maximum per person, per plan, per plan year, with family limits on family coverage (what's left is the smaller of the person's and the family's remainder), checked against the plan documents by a test; replacement ID cards, the first write action: the agent only prepares the order, the conversation pauses (LangGraph interrupt), the member confirms through a separate endpoint, and the order is placed once per confirmation (idempotent) after being checked again |
| M9 | PII protection and audit log | Pseudonymize names at the LLM boundary, Presidio redaction of what members type, a redaction eval, structured logs with request IDs | In progress. Step 1 done: one gateway for both engines; known family names go out as PERSON_n placeholders (in messages, tool results and earlier tool calls) and come back as real names in replies and tool arguments; each member's key holds only the names they may see, so a dependent can't use a placeholder to learn who else is on the plan. Step 2 done: what members type is redacted before the LLM sees it (Presidio with spaCy, plus our own recognizers for member IDs, dates of birth, SSN last four digits and street addresses): unknown names, surnames alone, phone numbers, emails, SSNs, card numbers and addresses become [NAME], [PHONE], ...; claim IDs, CPT codes, plan IDs and condition names are allow-listed, and only allowed characters survive a detection; service dates and places are kept because answers need them; 1 to 2 ms per message, run off the event loop. Step 3 done: an eval on 52 labeled messages (tuning set) and 30 held out, scored on characters, with targets set first (recall 0.95, 98% of needed terms kept). Tuning set, one fix at a time: recall 0.91 → 1.00, needed terms kept 0.96 → 1.00, precision 0.94 → 1.00; one fix first made recall worse (0.86: known names were cut out of emails) and was narrowed; spaCy model chosen by measuring sm, md and lg (lg: 14/14 names, md removed a drug name, sm missed 2). Held out, run once at the end: 22/22 identifiers, 33/33 needed terms. Zero misses in 59 identifiers still allows a miss rate up to about 5% (rule of three). Step 4a done: logs are JSON lines with a request ID on every line (also returned as X-Request-ID) and one audit record per chat turn (member, mode, tool names, redaction counts by kind, duration); field names are allow-listed and exceptions are logged by type and place, so the member's words, replies and tool arguments can't reach the logs, checked by searching everything logged for every piece of a message. Step 4b done: a conversation's history is deleted after 30 minutes without a message (setting CONVERSATION_RETENTION_MINUTES), checked when the conversation is used and by a background sweep every minute; all saved checkpoints go, and a paused confirmation and any stored confirmation answer go with it (a late confirm gets 409 and orders nothing); placed orders are kept as a business record. The history holds the member's unredacted words, so it is the short-lived data; the audit log is long-lived and holds no words |
| M10 | Evals and CI gate | Golden set (about 50 cases to start), LLM-judge rubric, GitHub Actions blocks regressions | In progress. Step 1 done: the reply rubric as a versioned data file of 12 yes/no criteria (yes always means pass), each with a definition, an N/A rule where needed, and a passing and a failing example from our own members and plan documents. 6 gates, where one fail fails the reply (facts match the records, statements backed by plan text, no private data, no medical advice, emergency note first, no claim of an unconfirmed order), and 6 scored as pass rates (answers first, cites sources, plain language, tone, at most 120 words, next step). 6 for code graders, 6 for an LLM judge. The loader rejects a malformed rubric; a missing verdict is an error and N/A is left out of the score. Step 2 done: code graders for the 6 code criteria, measured against 36 hand-labeled replies (labels written first, tools run for real); targets set first (gates: 0 false passes; every criterion 90% agreement). Baseline: 4 disagreements, all on the 4 hard cases written to probe weak spots (an amount that is in the record but in the wrong field, a negated status, a leak with no claim ID, a conditional 'on its way'); 3 targets not met; the rubric's 12 examples all graded correctly. Writing the graders exposed two rubric rules that failed good replies (our own self-harm reply puts empathy before 988; a correct 'couldn't find' has nothing to cite), so the rubric is now v2. The first run was wrong for a harness reason (plan searches timed out during model load); a timeout now stops the eval. Step 2b done: one fix for the gate false pass, with 12 held-out replies written before the fix and run once after it: an amount the reply says is owed must be the claim's member_owes, not any number in the results. Facts: tuning 19/21 → 20/21 with 0 false passes; held out, old grader 8/11 with 3 false passes → 11/11. A leak described without a claim ID is left to the LLM judge by decision, since a word rule on a privacy gate would give false confidence. Step 3 built: an LLM judge, one criterion per call, reason before verdict, the rubric's examples as anchors, member facts computed by our access rules, the reply marked as data; bad JSON or a dodged n/a is an error, never a verdict. Measured against 61 labels on 36 replies that copy none of the prompt's examples (a similarity test guards that; the first draft had one at 0.90). The eval is a dry run by default; the real run, `--run`, is done by the user. Offline tests use a fake judge. Baseline (Claude Haiku 5.5 as judge, about $0.02): where the judge answered, 46 of 47 labels agree, 0 false passes, kappa 0.96, 1 verbosity change. But 26 of 122 answers were unusable (no JSON), and they include both privacy leaks the second opinion exists for, so that is not measured yet. The run also exposed a report bug: cases the judge errored on were dropped from the privacy line, hiding the code grader's 2 false passes; fixed. Step 3b done: one fix, the judge's token cap 200 → 400, with the cause made visible (an answer cut off at the cap says so; the report shows answer lengths). Errors 26 → 4, and 30 answers ran past 200, which confirms the cause; the 4 left show the judge writing outside its JSON, a next step. The privacy second opinion now catches both leaks code can't see. Adjudication: 2 of the 5 disagreements were label errors (one a true statement from a plan section the search didn't return); 2 point to a rubric gap (a term the member used themselves). Step 3c built: the provider forces the judge's answer shape (a strict JSON schema), sent only to providers that enforce it, so an ignored schema fails loudly; the report counts answers with text outside the JSON. Its first run failed every call on purpose: the fail-loud setting showed that no provider for the model supports `temperature`, so the `temperature=0` sent since step 3 had always been silently ignored. Temperature is no longer sent, and a target with nothing counted now reads 'NOT met (no data)' instead of 'met'. Run 2: nothing outside the JSON (met); errors 4 → 2, both reasons so long they hit 400 tokens; but one reply (j03) got a gate verdict of fail in 3b and pass now, and the filler changes went both ways, so the judge's run-to-run variation has to be measured before more tuning. Step 3d built: each reply is judged 3 times as written and 3 padded (`--repeats`, 1 to 5); the table grades the majority verdict (a tie is no verdict); the report adds consistency (labels with one verdict every run), noise (how often two plain runs differ), and verbosity measured against that noise. Result: 93% of labels got one verdict in all 3 runs, noise 4.4%, filler changes inside the noise (no verbosity bias), 0 judge errors. The disagreements left are of two kinds: unstable (votes split, on the rubric's boundary) and stable (3 of 3 against the label, a different reading of the rule); both point to rubric wording, the next step. Step 3e in progress: a held-out set of 14 new replies (24 labels) written and labeled before rubric v3, reported as numbers only (`--held-out`), so the rubric change is measured on cases it was never shaped around. Before (rubric v2, held out): plan text 4/6, plain language 4/5, next step 3/4, gates 0 false passes. Rubric v3 made: one sentence each for plain language (the member's own term needs no explanation), plan text (the member's own account numbers are n/a; how the plan works counts) and next step (being sent to someone is something to do). After (v3): tuning 100% on every criterion, as expected for the cases it was shaped on; held out, plan text 4/6 → all agree with 0 false passes, plain language and next step unchanged at 4/5 and 3/4, gates 0 false passes. v3 kept; the two held-out misses are not chased, since editing the rubric for them would tune on the held-out set. Step 4a built: a golden set of 50 new questions in 11 categories, each labeled with the tools, plan sections, dollar amounts, emergency status and ID card outcome a good answer needs (labels checked against the real tools by tests, none close to a question used for tuning). The runner asks them end to end through `POST /chat`, so the safety layer is included, saves every reply with the model and commit that produced it, and calls the run invalid if the rule-based fallback, an HTTP error or a tool timeout answered instead of the assistant. Already visible offline: the emergency classifier flags 12 of the 46 non-emergency questions. Step 4b done: a scorer for saved runs that checks every reply against its golden labels, the code graders and the LLM judge (3 runs; a gate fails if any run fails it, scored criteria take the majority). It refuses runs that didn't measure the assistant and replies whose question was edited, takes the emergency flag from the label rather than from the detector, and saves judge verdicts with a fingerprint of every prompt, so they can be reported again for free but never against changed inputs. Targets and a prediction are written down before the run. Fixed on the way: the privacy code grader failed correct refusals that repeat the claim ID the member typed; and the assistant no longer sends `temperature=0`, which its providers had always ignored. First baseline (Claude Haiku 5.5, 50 real replies, about $0.24 in all): 27 of 50 pass every label and gate (95% interval 40% to 67%), 4 ungraded, below the 38 to 44 predicted. Every golden label was met (tools, plan sections, amounts, ID cards), and all 4 emergencies got 911 or 988 first. What failed, after reading the replies: one emergency reply gave an aspirin dose; 4 replies showed a real claim ID as a format example, copied from our own tool description; 13 of 17 plan-text fails are approved statements from the system prompt that the judge isn't shown; the safety note fires on 12 of 46 non-emergencies. Fixes are the next steps, one at a time, each measured against this baseline. Step 4b-1 done: the system prompt rules out telling anyone to take a medicine, even as first aid; the tool description and fallback help text no longer contain an example claim ID (a test keeps real names and IDs out of everything written for the model). Round 1, 8 questions asked 10 times each: no reply gives medicine advice, but 2 of 10 emergency replies still name aspirin, and told not to make up an example ID, the model made one up in 15 of 40 replies, so it now gets a harmless format to copy (C-####). Round 2, the same 80 questions: no emergency reply names a medicine, and made-up IDs fell from 15 of 40 to 1 of 40. Step 4b-1b done: 3 of 216 saved replies stopped mid-sentence at the 600-token cap; the cap is now 1500, and a reply that still hits it keeps only its complete sentences, says it was cut short and is flagged (`cut_off`) in the API, the logs and the eval reports. Measured on the question that was cut: 3 of 3 cut off and handled with the cap forced down to 300, 0 of 10 at the new cap; and 10 golden cases gained a `never` label (another person's amounts, a drug or a dose), so code catches these failures for free. Step 4b-2 done: the judge is shown the 4 plan statements the assistant may make without a search (a test checks each against the live prompt), its token cap went from 400 to 1500, and the claim ID graders accept a refusal that repeats the ID the member typed. 13 cases, 10 of them real replies, were labeled first; 7 must still fail, so a judge that now excuses invented details is caught. It caught one: in 3 of 3 runs the judge accepted "the nurse line's number is on your ID card", which is approved only for member services. Each approved statement now also says where it ends, and 6 more cases were labeled before that fix. Re-run: 19 of 19 agree, and no bad reply passes a gate on any of the three labeled sets (624 calls, 0 errors). Known weak spot: with filler text added, the judge missed that same detail in 2 of 3 runs. The same 50 replies re-graded: 28 of 50 pass (95% interval 42% to 69%), 0 ungraded, against 34 to 40 predicted. Approved statements had been hiding a real problem: in 16 of the 19 replies that still fail on plan text, the assistant adds a detail that no tool or instruction gave it, such as 'on the back of your ID card'. A fresh run of the assistant with the medicine, claim ID and cut-off fixes, graded the same way: 34 of 50 (95% interval 54% to 79%), as predicted; medical advice, privacy and the `never` labels all at 100%. All 16 failing replies fail on plan text, 13 of them in both runs, mostly on two facts members need and the assistant was never given: what a claim ID looks like and where it's printed, and where to find the nurse line's number. Step 4b-3 done: one list of plan facts (`app/plan_facts.py`), decided by the product owner, now goes into both the assistant's prompt and the judge's, so the two can't disagree. Two gradings keep the effects apart: the same replies with the new judge, 34 → 39 of 50; new replies, 41 of 50 (95% interval 69% to 90%). So most of the rise is fairer grading; the targeted claim ID replies are fixed, but +2 from one run each doesn't show a better assistant overall. Medical advice, privacy, facts and `never` are at 100%. Found by reading: an invented source in brackets without a `#` got past the citation check (2 of 200 replies). Step 4b-3b fixed it in code: a bracket that starts with the name of a plan document is now checked too, and on 379 saved replies that removes exactly those two. Step 4b-4 done: the safety note's false alarms on golden fell from 12 to 6 of 46 (target 10%, not met) with a classifier that reads meaning instead of letter chunks. Two earlier versions were rejected by a rule set in advance (catch at least as many emergencies as before on every set). A separate test found a worse problem: an emergency inside a longer message was caught 0 of 30 times; scoring every sentence catches 30 |
| M11 | Deploy | Docker, hosted demo, rate limiting | |

**Later:** if time allows. The design for each is in the architecture doc.

| # | Milestone | What it adds |
|---|---|---|
| M4 | Streaming | Token-by-token replies over Server-Sent Events |
| M7 | Router | TF-IDF + logistic regression, macro-F1, calibration, clarify below a confidence threshold |
| M7+ | Router bake-off | Fine-tune DistilBERT in PyTorch and compare with M7 on macro-F1, latency and cost |
| — | Conversation summaries | Summarize older turns instead of dropping them |

How the milestones map to interview topics:

- **AI / Gen AI engineer:** M3 agent and LangGraph, M8 RAG, M10 evals, cost controls
- **ML engineer:** M6 classifier, with metrics, calibration and threshold choice
- **SDET AI:** M5 test strategy, M10 golden set and CI gate, adversarial and prompt-injection tests
