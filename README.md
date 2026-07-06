# SafeSpend AI

SafeSpend AI is a modular, multi-agent personal finance concierge designed to assist users in logging expenditures, querying spending summaries, and seeking constructive budget advice. The system utilizes Google's Gemini models alongside an SQLite backend database to act as an agent skill, while operating under automated security guardrails and human-in-the-loop triaging.

This project was built as a capstone submission for the Kaggle AI Agents Course, showcasing key concepts from multi-agent orchestration, tool usage, safety guardrails, and programmatic evaluations.

---

## Architecture & System Design

The system coordinates four specialized agents managed by a central orchestrator:

[ User Prompt ]
│
▼
Security Guardrail Agent (Audit) ──► [Risk Detected?] ──► Block Transaction
│ (If Safe)
▼
Orchestrator / Routing Agent ─────► Classifies Intent (LOG, SUMMARY, ADVICE)
│
├─► LOG ──────► 3. Tracker Agent ──► [Amount >= $100?] ──► (Human-in-the-Loop Gate) ──► Log to DB Tool
├─► SUMMARY ──► Read DB Tool ──────────────────────────────────────────────────────────► Output Summary
└─► ADVICE ───► 4. Advisor Agent (Reads DB Context) ──────────────────────────────────► Output Suggestions

### Specialized Agents

1. **Security & Risk Guardrail Agent**: Scans incoming inputs for highly risky behavior (such as gambling, betting, or lottery-related interactions) and preemptively blocks execution.
2. **Orchestrator Routing Agent**: Uses strict structured schema generation to map user inputs to specific system actions (`LOG`, `SUMMARY`, or `ADVICE`).
3. **Transaction Tracker Agent**: Extracts unstructured transaction data (amount, category, description) into standard parameters, featuring a Human-in-the-Loop gateway that requests approval before saving single transactions exceeding $100.
4. **Budget Advisor Agent**: Generates actionable, context-aware financial suggestions based on real-time spending profiles read from the database.

---

## Advanced Features & Core Concepts Applied

* **Dynamic Model Selection**: Programmatically lists available models via the API key to identify and bind the optimal active model, reducing model-not-found (`404`) errors.
* **Rate-Limit Resilience (429 Backoff)**: Handles the 5 Requests-Per-Minute (RPM) limitation of the Gemini free tier by catching `ResourceExhausted` exceptions and dynamically pausing execution to reset safety quotas.
* **Structured Outputs**: Employs native `typing.TypedDict` schema validations to ensure LLM interactions return deterministic and clean JSON structures.
* **Agent Skills (Database Tooling)**: Utilizes a persistent SQLite backend to store, update, and summarize categorical spending data.
* **Automated Evaluation Harness**: Includes an integrated evaluation module that runs deterministic validation assertions to test routing, safety guardrails, and high-value transaction interception.

---

## Tech Stack

* **Language**: Python 3.8+
* **LLM API**: Google Generative AI Python SDK (`google-generativeai`)
* **Database**: SQLite3 (Standard Library)
* **Type System**: Python standard `typing`

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/safespend-ai.git
cd safespend-ai

2. Install Dependencies
Make sure you have the required Google Generative AI package installed:
