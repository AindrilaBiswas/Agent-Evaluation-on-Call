# Agent Evaluation on Call

Upload a call recording (Hindi/English/Hinglish), get it transcribed, and have an LLM evaluate the agent's performance across a set of QA parameters — greeting, product knowledge, objection handling, compliance, tone, closure, and resolution.

Two-step pipeline: **audio → transcript → structured evaluation (JSON)**, rendered in a simple local web UI.

## How it works

1. Upload a `.wav` or `.mp3` call recording through the browser.
2. The backend transcribes it (OpenAI Whisper or Gemini, your choice).
3. The transcript is sent to an LLM with a fixed evaluation prompt covering 8 QA parameters.
4. Results — per-parameter scores, justifications, strengths, and improvement areas — render in the browser alongside the full transcript.

## Project structure
.
├── app.py # FastAPI app: routes, evaluation prompt, HTML frontend
├── openai_gemini_credentials.py # Loads .env, exposes API keys, model names, and client getters
├── requirements.txt
└── .env # Your actual keys (gitignored, never committed)

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root with:

```bash
OPENAI_API_KEY=""
GEMINI_API_KEY=""
PROVIDER=gemini # or "openai"
```

Run the app:

```bash
uvicorn app:app --reload
```

Open **http://localhost:8000**, drop in a call recording, and click Analyze.

## Switching providers

Change `PROVIDER` in `.env` to `openai` or `gemini` — no code changes needed. The app fails fast at startup with a clear error if the API key for the active provider is missing.

| Provider | Transcription | Evaluation |
|---|---|---|
| `openai` | Whisper (`whisper-1`) | `gpt-4o-mini` |
| `gemini` | Gemini multimodal | Same Gemini model |

Model names are set in `openai_gemini_credentials.py` (`OPENAI_TRANSCRIBE_MODEL`, `OPENAI_EVAL_MODEL`, `GEMINI_MODEL`) — update them there if a model gets deprecated or you want to try a different tier.

## Costs

- **OpenAI**: no free tier. Whisper bills per minute of audio; `gpt-4o-mini` bills per token (input + output).
- **Gemini**: free through Google AI Studio within daily rate limits (no credit card needed); paid per-token if you attach billing or exceed the free quota. Free-tier usage may be used by Google to improve their products — avoid it for real customer call data.

## Notes / known limitations

- Whisper API caps input at 25MB per file — long calls will need chunking (not yet implemented).
- Evaluation parameters are hardcoded in `EVAL_PARAMETERS` in `app.py` — no config file yet.
- No speaker diarization (agent vs. customer) is applied automatically; the LLM infers roles from context in the transcript.
- Gemini model IDs get retired/renamed periodically — if you hit a `404 NOT_FOUND`, check [Google's model list](https://ai.google.dev/gemini-api/docs/latest-model) and update `GEMINI_MODEL`.

## Security

`.env` is gitignored and must never be committed.