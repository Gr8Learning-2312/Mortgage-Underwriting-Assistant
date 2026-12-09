# Mortgage Underwriting Agents

A multi-agent system that underwrites residential mortgage applications the way a senior underwriting team does. Four specialist AI agents analyse a loan file against a written policy manual. An independent Critic peer-reviews their work. A Decision Agent recommends approve, conditionally approve or deny. A senior underwriter signs off on every conditional approval before it is final.

It runs as three services: a **Streamlit app**, an **MCP tool server** (calculators plus policy search) and a **Critic agent** reached over the **A2A** protocol.

## Features

- **Supervisor planning.** An LLM Supervisor writes a case-specific plan, and that plan decides the order in which the specialists run.
- **Four specialist agents** (Credit, Income, Asset, Collateral). Each one chooses and calls tools over MCP, and cites policy sections.
- **MCP tool server** over Streamable HTTP, with 7 underwriting calculators (DTI, housing ratio, LTV, reserves, credit tier, large deposits, total obligations) and `retrieve_policies` (RAG over the policy PDF).
- **RAG over the policy manual.** The PDF is split on its numbered sections and stored in a persistent Chroma index, so every chunk can be cited as "policy 3.3".
- **Critic over A2A.** A separate service with its own Agent Card. It can send one analysis back for rework (up to `MAX_REVISIONS` times).
- **Decision Agent** with structured output. It gives a 0–100 risk score that has to match the decision band: 0–30 approve, 31–60 conditional, 61–100 deny.
- **Human in the loop.** A conditional approval pauses the run, which is saved to SQLite, until a senior underwriter approves or overrides it in the Review queue. An override needs a written justification. Runs survive app restarts.
- **Compliance.** PII is removed *before* the workflow runs: names, SSN, contact details and employer, including any that appear in free-text notes. Every analysis is screened for Fair Lending (ECOA) language.
- **Evaluation.** Six DeepEval agentic metrics (Task Completion, Tool Correctness, Argument Correctness, Step Efficiency, Plan Quality, Plan Adherence), available in the UI and from the command line.
- **Reports.** A decision banner, risk score, conditions, credit memo, every analysis with the MCP calls behind it, an audit trail, an optional executive summary and a Markdown download.

## Architecture

```mermaid
flowchart LR
    U([Loan officer / underwriter]) --> UI[Streamlit app<br/>:8501]
    UI -->|PII removed first| G

    subgraph G[LangGraph workflow - in the app process]
        direction TB
        S[Supervisor<br/>LLM plan] --> SP[Credit / Income /<br/>Asset / Collateral]
        SP --> S
        S --> CN[Critic node]
        CN --> S
        S --> D[Decision Agent]
        D -->|conditional approval| H[Human review<br/>interrupt]
    end

    SP <-->|Streamable HTTP| MCP[MCP tool server :8765<br/>7 calculators + retrieve_policies]
    MCP --> V[(Chroma policy index<br/>storage/chroma)]
    CN <-->|A2A JSON-RPC| C[Critic A2A service :9105<br/>Agent Card + critic skill]
    G <--> CK[(SQLite checkpoints<br/>storage/checkpoints.sqlite)]
    UI --> E[DeepEval suite]
```

The workflow graph itself is rendered live on the app's **How it works** tab. A larger static diagram is in [`docs/architecture.html`](docs/architecture.html).

## Folder structure

```
mortgage-underwriting-agents/
├── app/
│   ├── main.py                 # Streamlit UI (UI code only)
│   ├── config.py               # all settings, read from .env / environment
│   ├── errors.py               # user-facing errors with a "how to fix" hint
│   ├── llm.py                  # chat model and embeddings factory
│   ├── schemas.py              # loan application schema (input validation)
│   ├── agents/                 # LangGraph: state, prompts, Supervisor, specialists,
│   │                           #   Critic node, Decision Agent, human review, graph
│   ├── tools/                  # the 7 calculators and the shared case metrics
│   ├── mcp_tools/              # MCP server (separate process) and client
│   ├── a2a_critic/             # Critic reasoning, A2A server (separate process), A2A client
│   ├── database/               # PDF ingestion and Chroma vector store
│   ├── compliance/             # PII sanitization and Fair Lending bias screen
│   ├── services/               # run / resume / list cases, reports, sample loading
│   ├── evaluation/             # DeepEval metrics and test-case building
│   └── utils/                  # logging, service health checks
├── scripts/
│   ├── build_vectorstore.py    # build the policy index (run once)
│   ├── run_case.py             # run one case from the terminal
│   └── run_eval.py             # DeepEval scorecard from the terminal
├── data/
│   ├── underwriting_policies.pdf
│   └── mortgage_test_cases.json
├── docs/architecture.html
├── tests/                      # pytest suite (no API key or network needed)
├── storage/                    # created at runtime, git-ignored (index, checkpoints, case registry)
├── .env.example
├── requirements.txt            # pinned versions
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

## Prerequisites

- **Python 3.13** (for the local setup), or **Docker** with Docker Compose v2.
- An **OpenAI API key**. Any OpenAI-compatible endpoint also works: set `OPENAI_BASE_URL`.
- Free local ports **8501** (app), **8765** (MCP server) and **9105** (Critic).
- About 1 GB of disk space for the dependencies.

A full run of one case makes roughly 15–25 calls to the model (with the default `gpt-4o-mini`, a few US cents). One evaluation makes another 10–20 judge calls per case.

## Setup option A: local virtual environment

Run every command from the repo root.

**1. Clone and create the virtual environment**

macOS / Linux:
```bash
git clone https://github.com/Gr8Learning-2312/Mortgage-Underwriting-Assistant.git
cd Mortgage-Underwriting-Assistant
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
git clone https://github.com/Gr8Learning-2312/Mortgage-Underwriting-Assistant.git
cd Mortgage-Underwriting-Assistant
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**2. Add your API key**

macOS / Linux: `cp .env.example .env`. Windows: `copy .env.example .env`.

Open `.env` and replace `your-openai-api-key` with your key. Everything else has a working default.

**3. Build the policy index (once)**

```bash
python scripts/build_vectorstore.py
```

This embeds `data/underwriting_policies.pdf` into `storage/chroma`. Run it again only if the PDF or `EMBEDDING_MODEL` changes. Stop the MCP server first.

**4. Start the three services: one terminal each, venv activated in each**

| Terminal | Command | Listens on |
|---|---|---|
| 1 - MCP tool server | `python -m app.mcp_tools.server` | http://127.0.0.1:8765/mcp |
| 2 - Critic A2A service | `python -m app.a2a_critic.server` | http://127.0.0.1:9105 (Agent Card at `/.well-known/agent-card.json`) |
| 3 - Streamlit app | `streamlit run app/main.py` | http://localhost:8501 |

Open http://localhost:8501. The sidebar shows a green check for the API key, the policy index, the MCP server and the Critic. **Run underwriting** is enabled once all four are green.

To use a remote MCP server or Critic, set `MCP_SERVER_URL` or `CRITIC_A2A_URL` in `.env` and restart the app. No code changes are needed.

## Setup option B: Docker

```bash
git clone https://github.com/Gr8Learning-2312/Mortgage-Underwriting-Assistant.git
cd Mortgage-Underwriting-Assistant
cp .env.example .env          # Windows: copy .env.example .env  - then put your key in .env
docker compose up --build
```

Open http://localhost:8501. Compose starts `mcp-server` (it builds the policy index on its first start, which takes about a minute), `critic-agent` and `app`, wired together by service name. The index, checkpoints and case registry live in the `storage` volume, so they survive restarts. Stop with `Ctrl+C`; `docker compose down -v` also deletes the volume.

## Using the app

| Tab | What it does |
|---|---|
| **New application** | Pick a sample case, upload a JSON file or paste JSON (same layout as `data/mortgage_test_cases.json`). Shows the key figures and the PII that will be removed, then runs the workflow with live progress. Tick *Send every decision to a senior underwriter* to force a human review on any case. |
| **Results** | Every run: decision banner, risk score, conditions, credit memo, each specialist's analysis with the MCP tool calls behind it, the Critic's review, compliance checks, the Supervisor's plan, the audit trail, an optional AI executive summary and a Markdown report download. |
| **Review queue** | Cases paused for sign-off. Approve the AI recommendation or override it (a written justification is required), and the run completes. |
| **Evaluation** | Score completed runs with the six DeepEval metrics, with thresholds, PASS/FAIL and the judge's reasons. |
| **How it works** | The live workflow graph and each agent's role. |

### Command-line alternatives

```bash
python scripts/run_case.py --case 2                 # run sample case 2; prompts for review if needed
python scripts/run_case.py --file my_app.json --force-review
python scripts/run_eval.py --cases 1 2 3            # run and score cases; exit code 2 if any check fails
```

Both scripts need the MCP server and the Critic running, just like the app.

## Running the tests

```bash
pytest
```

The suite needs no API key and no running services. It covers:

- the calculators and case metrics;
- PII removal and the bias screen;
- policy ingestion and retrieval on the real PDF with deterministic fake embeddings;
- the MCP server's tool registration and calls;
- the Critic over real A2A JSON-RPC (in-process);
- full graph runs with a scripted fake LLM: approve, Critic rework, pause then resume, forced review;
- the DeepEval wiring.

## Configuration

All settings live in `.env` (see [`.env.example`](.env.example) for the full list with comments). Environment variables override `.env`. The ones you are most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | - | Required |
| `OPENAI_BASE_URL` | blank | OpenAI-compatible gateway |
| `LLM_MODEL` | `gpt-4o-mini` | Model for every agent and the evaluation judge |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Policy index embeddings |
| `MCP_SERVER_URL` | `http://127.0.0.1:8765/mcp` | Where the app finds the MCP tools |
| `CRITIC_A2A_URL` | `http://127.0.0.1:9105` | Where the app finds the Critic's Agent Card |
| `MAX_REVISIONS` | `3` | Maximum Critic-requested reworks per case |
| `STORAGE_DIR` | `storage` | Index, checkpoints and case registry |

## Troubleshooting

**1. Sidebar shows "LLM API key - OPENAI_API_KEY is not set", or a service exits with `OPENAI_API_KEY is not set`.**
`.env` is missing or still holds the placeholder. Copy `.env.example` to `.env` in the repo root, set `OPENAI_API_KEY`, and restart all three services. With Docker, run `docker compose up` again; it reads `.env` at start-up.

**2. Sidebar shows "Policy index - Not built", or the MCP server exits with `no policy index found`.**
Run `python scripts/build_vectorstore.py` from the repo root (venv active), then start the MCP server. In Docker the `mcp-server` container builds the index itself; if that failed, its logs say why (`docker compose logs mcp-server`). The usual cause is a bad key.

**3. Sidebar shows "MCP tool server" or "Critic A2A service" as unreachable.**
The service is not running, or the URL in `.env` points somewhere else. Start it in its own terminal (`python -m app.mcp_tools.server` or `python -m app.a2a_critic.server`), check that `MCP_SERVER_URL` / `CRITIC_A2A_URL` match the port, and press **Refresh status** in the sidebar.

**4. `Address already in use` / `[WinError 10048]` when starting a service.**
Another process holds port 8765, 9105 or 8501, often an earlier copy of the same service. Stop it, or pick another port: for example `python -m app.mcp_tools.server --port 8766`, with `MCP_SERVER_URL=http://127.0.0.1:8766/mcp` in `.env`. For the app, use `streamlit run app/main.py --server.port 8502`.

**5. `ModuleNotFoundError: No module named 'app'`, or packages missing.**
The virtual environment is not active, or the requirements were installed into a different Python. Activate `.venv` (see Setup step 1), run `pip install -r requirements.txt` again (it also installs this project in editable mode), and run commands from the repo root. Check `python --version` shows 3.13.

`pip show mortgage-underwriting-agents` should list the project. If it doesn't, check that `pyproject.toml` is in the repo root and that the last line of `requirements.txt` is `-e .`: that line installs the `app` package, and it needs `pyproject.toml` to work.

**Also:**
- A model error such as `401` or `model not found` means `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `LLM_MODEL` need to agree. `429` means a rate limit: wait and retry.
- On Windows, rebuilding the index while the MCP server is running fails because the files are locked. Stop the server first.
- Changing `EMBEDDING_MODEL` needs an index rebuild.

## Licence

MIT. See [LICENSE](LICENSE).
