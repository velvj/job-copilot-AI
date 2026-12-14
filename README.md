# Job Copilot

An AI assistant that answers questions about job postings, with a source cited for every answer. If the postings don't contain the answer, it says so instead of guessing. An agent can also search the postings, score a resume against a job, and do calculations.

## Features

- **Cited answers.** Every answer points to the job posting it came from.
- **No made-up answers.** It replies "I don't know" when the postings don't cover the question.
- **Hybrid search.** Combines keyword search (BM25) with semantic search, so both exact terms and paraphrased questions match.
- **Tool-using agent.** Chooses its own tools: search postings, score a resume, or calculate.
- **Measured quality.** An evaluation suite checks both what was retrieved and how correct the answers are.
- **Runs anywhere.** Ships as a Docker image.

## How it works

```mermaid
flowchart LR
    A[Job postings<br/>TXT / PDF] --> B[Split into chunks]
    B --> C[Create embeddings]
    C --> D[(Chroma vector DB)]
    Q[User question] --> E[Hybrid search<br/>keyword + semantic]
    D --> E
    E --> F[Gemini LLM]
    F --> R[Answer with citations]
```

1. Job postings are split into overlapping chunks and converted to embeddings, which are stored in Chroma.
2. For each question, keyword and semantic search results are merged using Reciprocal Rank Fusion.
3. The top matches go to Gemini, which answers only from those sources and cites them.

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic |
| LLM | Google Gemini (`google-genai`) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector database | Chroma |
| Keyword search | rank-bm25 |
| Tooling | Python 3.12, uv, Docker |

## Getting started

**Prerequisites:** [uv](https://docs.astral.sh/uv/) and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/<your-username>/job-copilot.git
cd job-copilot
uv sync
cp .env.example .env              # add your Gemini API key
uv run python -m rag.ingest       # build the search index
uv run uvicorn main:app --reload
```

Open the interactive API docs at http://127.0.0.1:8000/docs.

### Run with Docker

```bash
docker build -t job-copilot .
docker run --rm --env-file .env -p 8000:8000 job-copilot
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Ask a question; returns an answer with cited sources |
| `POST` | `/agent` | Ask the agent; it picks and runs tools as needed |
| `GET` | `/health` | Health check |

**Example**

```json
POST /ask
{ "question": "Which jobs require FastAPI?" }
```

## Evaluation

The suite runs 10 test questions, 2 of which are designed to have no answer in the data. Each result is scored on:

- **Retrieval accuracy:** whether the correct posting was found.
- **Answer accuracy:** whether the answer is correct, graded by an LLM judge.

```bash
uv run python -m evals.run_evals
```

| Metric | Score |
|---|---|
| Answer accuracy | 9 / 10 |
| Retrieval accuracy | 10 / 10 |

## Design decisions

- **Security:** API keys stay in `.env`, which is excluded from both Git and Docker. Agent tools validate their inputs, and the resume tool cannot read files outside its folder.
- **Reliability:** API calls retry with exponential backoff when rate-limited, and the agent stops after 5 steps.
- **Performance:** repeated questions are served from a cache, and each request logs its timings and token usage.
- **Docker:** CPU-only PyTorch keeps the image smaller. The container runs as a non-root user, and the model is bundled so it works offline.

## Project structure

```
main.py        API routes
llm.py         Gemini client with retry logic
agent.py       Agent and its tools
rag/           Chunking, embeddings, search and answer generation
evals/         Evaluation questions and runner
data/          Sample job postings and resume
Dockerfile
```

## Roadmap

- Cross-encoder reranking for better result ordering
- Streaming responses
- A larger evaluation set
- Cloud deployment

## Data

The job postings come from public listings. The PDF postings and the resume are synthetic sample data.