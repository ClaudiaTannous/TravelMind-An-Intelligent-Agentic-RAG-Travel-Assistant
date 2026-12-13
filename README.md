# TravelMind

**Information Retrieval · Final project · Option 3 — Agentic RAG**  
Claudia Tannous and Dima Mousa · University of Haifa

TravelMind is a travel assistant that combines a searchable collection of 250 attractions with weather forecasts and currency conversion. A LangChain agent decides which tools a question needs and can use one result to guide the next search.

> I’m visiting Barcelona tomorrow with 2,000 ILS. Convert my budget to euros, check the forecast, and suggest three places that suit the weather.

For this request, the agent can convert the budget independently, but it needs the forecast before choosing what to search for. If rain is likely, it can look for indoor attractions. The interface shows the tools called, the retrieved places, their similarity scores and the sources behind the recommendations.

[Setup](#setup) · [Demo](#demo) · [Architecture](#architecture) · [Evaluation](#evaluation) · [Limitations](#limitations)

## Setup

The instructions below use Windows PowerShell and Python 3.13. Run all commands from the repository root after cloning. You need Git, internet access and a [Groq API key](https://console.groq.com/keys).

### 1. Clone and install

```powershell
git clone https://github.com/ClaudiaTannous/TravelMind-An-Intelligent-Agentic-RAG-Travel-Assistant.git TravelMind
Set-Location TravelMind
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for the remaining commands.

### 2. Configure Groq

Create a file named `.env` next to `app.py`. If you already have one, keep your existing key. The example below shows the expected variable names.

```dotenv
GROQ_API_KEY=replace_with_your_own_key
GROQ_MODEL=openai/gpt-oss-20b
```

Use a Groq model available to your account that supports tool calling. Keep credentials out of source code, screenshots and `.env.example`. Before committing, run these checks.

```powershell
git check-ignore -v --no-index .env
git ls-files .env
```

The first command should show an ignore rule. The second should print nothing. If a real key was committed, revoke it and remove it from the affected commits.

### 3. Build the local search index

The application reads `data/processed/attractions.json`. The generated files in `vectorstore/` can be rebuilt locally.

```powershell
python src/check_attractions.py
python -m src.preprocessing
python -m src.embeddings
python -m src.retriever
```

The first embedding run downloads the model. For the supplied dataset, expect 250 documents, an embedding matrix of shape `(250, 384)` and a FAISS index with 250 vectors. The retrieval script also runs a sample Paris search.

Rebuild the embeddings and index whenever the searchable text, document order or embedding model changes. A text edit can leave IDs unchanged, so an ID check alone cannot detect every stale index.

### 4. Launch TravelMind

```powershell
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or use the local URL printed by Streamlit. Leave the terminal running. Press **Ctrl + C** to stop the server.

For a terminal-only conversation, run `python -m src.agent`. Enter `/new` to start a fresh thread or `exit` to quit.

## Demo

Start with **New conversation** and ask the following questions in order. Expand **Tools, sources and similarity scores** after each answer. These are expected behaviors to check during a demonstration.

| Turn | User message                                           | What to check                                                                                        |
| ---- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| 1    | I’m going to Barcelona tomorrow with 2,000 ILS.        | The agent retains the destination, date and original budget.                                         |
| 2    | What will the weather be like there?                   | The weather request uses Barcelona and tomorrow’s date.                                              |
| 3    | Based on that forecast, suggest three places to visit. | The agent retrieves Barcelona attractions and cites the sources. It can reuse the previous forecast. |
| 4    | How much is my budget in the local currency?           | The agent converts 2,000 ILS to EUR and reports the rate date.                                       |
| 5    | I’m going to London instead. Convert the same budget.  | The agent uses the original 2,000 ILS and switches to GBP.                                           |

For a **single-request demonstration**, start a new conversation and use the Barcelona question at the top of this README. Look for all three tools in the execution log. The order of the currency call can vary.

For a **missing-data test**, ask “What is the exact ticket price for the Louvre?” The dataset has no verified ticket prices. The answer should acknowledge that limitation.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit or terminal] --> A[LangChain agent]
    A <--> M[Thread memory]
    A --> D{Next action}
    D -->|Search| R[FAISS retrieval]
    D -->|Forecast| W[Open-Meteo]
    D -->|Convert| C[Frankfurter]
    R --> T[Tool result]
    W --> T
    C --> T
    T --> A
    D -->|Respond| F[Answer or clarification]
    F --> UI
```

### Tool selection

| Tool                 | Input                                       | Output                                                                                    |
| -------------------- | ------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `search_attractions` | Search phrase and city                      | Up to five matching records with metadata, source URLs and cosine similarity scores       |
| `weather_tool`       | City and day offset from 0 to 15            | Local forecast date, temperatures, precipitation probability, wind speed and weather code |
| `currency_tool`      | Amount, source currency and target currency | Converted amount and, for different currencies, reference rate and rate date              |

The agent receives tool results and decides whether to call another tool, ask for clarification or answer. The attraction tool returns records directly to the agent, which writes the final answer. The separate `src/rag.py` pipeline can also be tested independently.

LangGraph’s `InMemorySaver` keeps messages under a conversation ID. The interface displays tool calls from the current turn only. A follow-up can use earlier results without repeating the same API request.

### Retrieval design

1. **Preprocessing.** Normalize whitespace, skip repeated IDs and empty search text, and preserve metadata. Each attraction is short enough to serve as one retrieval unit.
2. **Embedding.** Encode each record with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Store normalized 384-dimensional vectors alongside their ordered document IDs.
3. **Indexing.** Add the vectors to [FAISS](https://github.com/facebookresearch/faiss) using `IndexFlatIP`. With normalized queries and records, the inner product equals cosine similarity.
4. **Ranking.** For a city-specific query, rank all 250 records, keep matches for that city and return up to five. The model uses the indoor/outdoor labels when selecting recommendations.

## Data and attribution

The collection covers **Amsterdam, Barcelona, London, Paris and Rome**, with 50 records per city. It includes museums, gardens, streets, monuments and other places of interest. The JSON and CSV contain the same records. Index only the JSON to avoid duplicate results.

The listings were adapted from 22 English [Wikivoyage](https://en.wikivoyage.org/) district guides by Wikivoyage contributors. Summaries and classifications were prepared with AI assistance. Each record carries a source URL. The adapted dataset is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain the attribution and source links when redistributing it.

Weather data comes from [Open-Meteo](https://open-meteo.com/). Currency reference rates come from [Frankfurter](https://frankfurter.dev/). The Groq-hosted model receives conversation content and tool results. Avoid entering sensitive personal information.

## Evaluation

### Component checks

| Command                      | Purpose                                                                    |
| ---------------------------- | -------------------------------------------------------------------------- |
| `python -m src.retriever`    | Build the index and inspect a ranked search                                |
| `python -m src.rag`          | Test answer generation with retrieved sources                              |
| `python -m src.weather_api`  | Test valid destinations, an unsupported city and an invalid forecast range |
| `python -m src.currency_api` | Test currency conversion, same-currency handling and invalid inputs        |
| `python -m src.agent`        | Inspect tool calls, response times and follow-up behavior                  |

### Optional retrieval benchmark

If `evaluation/benchmark_search.py` is included in your checkout, run the following before changing retrieval.

```powershell
python evaluation/benchmark_search.py baseline
```

The benchmark uses 15 target attractions, each with a direct question and a paraphrase. It writes per-query results to `evaluation/search_baseline.csv`. The script supplies the city, so these metrics evaluate ranking within a known city. Agent routing and answer accuracy require separate tests.

| Metric | Interpretation                                                   |
| ------ | ---------------------------------------------------------------- |
| Hit@1  | Fraction of questions with the expected attraction at rank 1     |
| Hit@5  | Fraction with the expected attraction anywhere in the first five |
| MRR@5  | Mean of 1 divided by the target’s rank, with zero for a miss     |

For example, a target at rank 2 contributes 0 to Hit@1, 1 to Hit@5 and 0.5 to MRR@5. The benchmark has one target per question and does not measure the quality of open-ended itineraries.

## Limitations

- Entrance fees and opening hours are unverified. Missing values do not mean free admission or guaranteed access.
- Forecasts are limited to the supported dates. Exchange rates are indicative and may differ from card or bank rates.
- The attraction and weather tools cover five cities. The retrieval collection is English and the agent is instructed to search in English.
- Similarity scores measure text similarity, not factual confidence. Inspect the cited guides for important details.
- Conversation history is temporary. Starting a new conversation switches threads, and restarting the process clears in-memory history.

## Troubleshooting

| Symptom                         | Action                                                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Missing `attractions.json`      | Confirm the path is `data/processed/attractions.json`. The file should begin with `[`, not a CSV header.                        |
| Missing index or mismatched IDs | Run `python -m src.embeddings` followed by `python -m src.retriever`.                                                           |
| Groq authentication error       | Check the root `.env` and model access, then restart Streamlit. Keep the key private.                                           |
| Empty page during startup       | Check the VS Code terminal for import errors and confirm Streamlit uses the same virtual environment as the installed packages. |

add
