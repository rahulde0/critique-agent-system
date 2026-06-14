# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Run the app:**
```bash
streamlit run app.py
```
Opens at http://localhost:8501. First run downloads `all-MiniLM-L6-v2` and builds the LanceDB knowledge base under `./.lancedb`.

**Run tests:**
```bash
PYTHONPATH=. python tests/test_logic.py    # dedup, scoring (pure logic, no network)
PYTHONPATH=. python tests/test_graph.py    # full LangGraph end-to-end with fake model/KB
PYTHONPATH=. python tests/test_annotate.py # bounding-box annotation rendering (PIL)
PYTHONPATH=. python tests/test_cost.py     # pricing helpers
PYTHONPATH=. pytest tests/test_redesign.py # redesign prompt bounds (faked)
pytest                                      # run all (if pytest installed)
```

**Draw the graph:**
```bash
PYTHONPATH=. python scripts/draw_graph.py  # regenerates docs/graph.png
```

**Environment setup:**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows
source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

Create `.env` in the project root:
```env
OPENROUTER_API_KEY=sk-or-...
# Optional overrides:
CRITIQUE_MODEL=openai/gpt-4o-mini
REDESIGN_MODEL=google/gemini-2.5-flash-image
```

## Architecture

This is a LangGraph multi-agent pipeline with a Streamlit UI. All agents route through OpenRouter (OpenAI-compatible API).

### Graph topology (runtime)

```
START → dispatch (Send × N) → agent (×5 parallel) → coordinator → chat ⇄ chat
```

- `dispatch` (`src/graph/nodes.py`) emits one `Send("agent", ...)` per selected agent — the **map step**.
- Five `agent_node` instances run in parallel; each appends to `reports` via `operator.add` reducer — the **reduce step**.
- `coordinator_node` deduplicates findings semantically, scores the design, and streams an executive summary.
- `chat_node` calls `interrupt()` to pause and await a user question, then resumes via `Command(resume=question)`.

### Key files

| File | Role |
|------|------|
| `src/graph/state.py` | `CritiqueState` TypedDict — `reports` and `usage` use `operator.add` reducers; `messages` uses `add_messages` |
| `src/graph/nodes.py` | All four nodes as closures (`make_agent_node`, `make_coordinator_node`, `make_chat_node`) |
| `src/graph/builder.py` | Wires and compiles the graph with `InMemorySaver` checkpointer |
| `src/agents/specs.py` | Five `AgentSpec` dataclasses (`VISUAL`, `UX`, `MARKET`, `ACCESSIBILITY`, `CONTENT`) in the `SPECS` dict |
| `src/agents/critique.py` | Pure dedup/score logic (`prepare`) and prompt builders (`summary_messages`, `answer_messages`) |
| `src/agents/redesign.py` | Opt-in redesign agent (image + HTML); runs **outside** the graph after a report exists |
| `src/core/schemas.py` | Pydantic contracts: `Finding`, `AgentReport`, `ConsolidatedReport`, `Citation`, `Region` |
| `src/core/llm.py` | `LLMFactory` (ChatOpenAI → OpenRouter); `multimodal_messages`; `generate_image` (direct urllib, bypasses LangChain) |
| `src/rag/knowledge_base.py` | `KnowledgeBase` Repository — LanceDB + local sentence-transformers embedder; `embed()` is also used by coordinator for dedup |
| `src/rag/seed_data.py` | `SEED_KNOWLEDGE` corpus (Nielsen heuristics, UX laws, WCAG, CRO principles) |
| `config.py` | `Settings` dataclass, `SUPPORTED_MODELS`, `PRICING` table, `price_for`/`estimate_cost` helpers |
| `app.py` | Streamlit UI — drives the graph with `stream_mode="updates"` (progress) and `"messages"` (streaming tokens) |

### Design patterns in use

- **Map-reduce fan-out** — `Send` + `operator.add` reducer; parallel agents can't clobber each other's writes.
- **Human-in-the-loop** — `chat_node` uses LangGraph's `interrupt()` / `Command(resume=...)` natively.
- **Repository** — `KnowledgeBase` hides all LanceDB details; swap the store without touching agents.
- **Factory** — `LLMFactory` centralises ChatOpenAI construction; injected into node closures in `build_graph`.
- **Declarative agents** — agents are data (`AgentSpec`), not subclasses; a single generic `agent_node` runs all of them.

### Structured output contract

Agents call `factory.structured(model, AgentReport, include_raw=True)`. The `include_raw=True` flag returns `{"raw": AIMessage, "parsed": AgentReport}` so `_unpack_structured` can read token usage for the cost table. For models without tool support, set `STRUCTURED_OUTPUT_METHOD=json_mode` in `.env`.

### Image generation

`generate_image` in `src/core/llm.py` calls OpenRouter directly via `urllib` with `"modalities": ["image","text"]`. LangChain is bypassed here because it does not surface images the model *returns*.

### Adding an agent

Add one `AgentSpec` to `src/agents/specs.py` and register it in `SPECS`. Add matching seed entries in `src/rag/seed_data.py` with the same `category` value so findings are grounded. No new node class needed.

### Production persistence

Swap `InMemorySaver` in `src/graph/builder.py` for `SqliteSaver`/`PostgresSaver` to persist sessions across restarts. Set `LANGSMITH_API_KEY` + `LANGSMITH_TRACING=true` for LangSmith tracing.
