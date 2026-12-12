# SHL Assessment Recommender: Starter Repo

Starter repository for the **Conversational SHL Assessment Recommender** assignment. Read the assignment PDF for the problem statement, and **[CONTRACT.md](CONTRACT.md)** for the rules your submission must follow.

## What's here

```
.env.example                    # the only env vars you get: OPENAI_API_KEY, OPENAI_BASE_URL, PORT
CONTRACT.md                     # repo layout, runtime rules, API schema, limits
data/shl_product_catalog.json   # the SHL product catalog
sample_cases/                   # sample conversations (C1–C10)
scripts/validate_submission.sh  # run before submitting
```

## Getting started

1. Use this repo as your starting point (fork it or copy it into a fresh repo).
2. `cp .env.example .env` and fill in your own key and base URL for local development.
3. Build your service anywhere in the repo, plus a `Dockerfile` at the root, following [CONTRACT.md](CONTRACT.md).
4. Run the validator until it reports **READY**.
5. Push, and submit your repository URL.

## Running the service

Use Python **3.11.x** for local development (the Docker image uses the same version). With pip, install dependencies using `python -m pip install -r requirements.txt`. Or create the Conda environment with `conda env create -f environment.yml` and activate it with `conda activate shl-assessment-recommender`.

The local `.env` file is loaded automatically. It is ignored by Git and excluded from the Docker build. For deployments, inject `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `PORT` through the environment. Start the API with:

```bash
uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
```

The service also starts without model credentials and uses its local catalog-based fallback. Do not commit a `.env` file or credentials.

`sample_cases/` shows example conversations; use them to test your agent's behaviour.

## Models you can use

These models are enabled on the OpenAI-compatible endpoint at `OPENAI_BASE_URL`. Use the exact model IDs below:

| Model ID | Use |
|----------|-----|
| `claude-haiku-5.5` | Chat / LLM |
| `azure_ai/Microsoft-Decision-1` | Decision model |
| `text-embedding-3-small` | Embeddings (the only embedding model allowed) |

Use only these models. Calls to any other model may fail.

## Validating your submission

```bash
./scripts/validate_submission.sh
```

From Windows PowerShell with Git for Windows installed, invoke Bash explicitly:

```powershell
& "C:\Program Files\Git\bin\bash.exe" ./scripts/validate_submission.sh
```

Requires `docker`, `curl` and `jq` (plus `sqlite3` or `python3` if you commit a Chroma index). It makes no LLM calls, so it costs nothing. It checks the contract only, not the quality of your agent.

To iterate faster without Docker, start your server locally **with a dummy key** and point the validator at it:

```bash
OPENAI_API_KEY=dummy PORT=8000 <your start command> &
./scripts/validate_submission.sh --url http://localhost:8000
```

Run the full Docker check at least once before submitting.
