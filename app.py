import json
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from openai_gemini_credentials import (
    PROVIDER,
    OPENAI_TRANSCRIBE_MODEL,
    OPENAI_EVAL_MODEL,
    GEMINI_MODEL,
    validate_credentials,
    get_openai_client,
    get_gemini_client,
)

validate_credentials()  # fail fast at startup if the active provider's key is missing

# ---------------------------------------------------------------------------
# Evaluation parameters
# ---------------------------------------------------------------------------

EVAL_PARAMETERS = [
    {
        "key": "opening_greeting",
        "name": "Opening & Greeting",
        "description": "Did the agent greet the customer professionally, introduce themselves, the bank, and state the purpose of the call clearly?",
    },
    {
        "key": "active_listening",
        "name": "Active Listening / Needs Understanding",
        "description": "Did the agent listen to the customer, acknowledge their concerns, and tailor the conversation to their stated needs rather than reading a script blindly?",
    },
    {
        "key": "product_knowledge",
        "name": "Product & Process Knowledge Accuracy",
        "description": "Did the agent give accurate information about the loan/product (ROI, EMI, tenure, eligibility, TAT) without factual errors?",
    },
    {
        "key": "objection_handling",
        "name": "Objection Handling",
        "description": "When the customer raised objections or hesitations, did the agent respond with a relevant, correct rebuttal rather than ignoring or dismissing it?",
    },
    {
        "key": "compliance",
        "name": "Compliance & Mandatory Disclosures",
        "description": "Did the agent make all mandatory disclosures (e.g. interest rates, fees, recording consent, terms) required for this type of call?",
    },
    {
        "key": "tone_empathy",
        "name": "Tone, Empathy & Communication",
        "description": "Was the agent's tone polite, empathetic, and professional throughout, avoiding rudeness, interruption, or pressure tactics?",
    },
    {
        "key": "call_closure",
        "name": "Call Closure & Next Steps",
        "description": "Did the agent summarize the call, confirm next steps, and close politely?",
    },
    {
        "key": "overall_resolution",
        "name": "Overall Resolution / Outcome",
        "description": "Was the customer's query/purpose of the call resolved or meaningfully progressed by the end of the call?",
    },
]


def build_evaluation_prompt(transcript: str) -> str:
    param_lines = "\n".join(
        f"{i+1}. {p['name']} ({p['key']}): {p['description']}"
        for i, p in enumerate(EVAL_PARAMETERS)
    )
    return f"""You are a call center QA evaluator reviewing a bank agent's call with a customer.
The transcript may contain a mix of Hindi and English (Hinglish); treat this as normal.

Evaluate the agent strictly on the following parameters:

{param_lines}

For EACH parameter, give:
- A score from 1 (very poor) to 5 (excellent)
- A short justification (1-2 sentences) citing what happened in the call
- If the parameter genuinely does not apply to this call, use score "NA" and explain why

Return ONLY valid JSON, no markdown fences, no extra text, in exactly this shape:

{{
  "parameters": [
    {{"key": "opening_greeting", "score": <1-5 or "NA">, "justification": "..."}},
    ...
  ],
  "overall_summary": "2-3 sentence overall summary of agent performance",
  "key_strengths": ["...", "..."],
  "key_improvements": ["...", "..."]
}}

Transcript:
\"\"\"
{transcript}
\"\"\"
"""


def _clean_json(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        raw = raw.rsplit("```", 1)[0]
    return json.loads(raw)


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------


def transcribe_openai(file_path: str) -> str:
    client = get_openai_client()
    with open(file_path, "rb") as f:
        result = client.audio.transcriptions.create(model=OPENAI_TRANSCRIBE_MODEL, file=f)
    return result.text


def evaluate_openai(transcript: str) -> dict:
    client = get_openai_client()
    response = client.chat.completions.create(
        model=OPENAI_EVAL_MODEL,
        messages=[{"role": "user", "content": build_evaluation_prompt(transcript)}],
        temperature=0,
    )
    return _clean_json(response.choices[0].message.content)


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------


def transcribe_gemini(file_path: str) -> str:
    client = get_gemini_client()
    uploaded = client.files.upload(file=file_path)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            uploaded,
            "Transcribe this call recording verbatim. It may contain a mix of "
            "Hindi and English (Hinglish). Output only the transcript text, "
            "no commentary, no speaker diarization needed.",
        ],
    )
    return response.text.strip()


def evaluate_gemini(transcript: str) -> dict:
    client = get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=build_evaluation_prompt(transcript),
        config={"response_mime_type": "application/json"},
    )
    return _clean_json(response.text)


# ---------------------------------------------------------------------------
# Provider dispatch
# ---------------------------------------------------------------------------


def transcribe_audio(file_path: str) -> str:
    return (
        transcribe_gemini(file_path) if PROVIDER == "gemini" else transcribe_openai(file_path)
    )


def evaluate_transcript(transcript: str) -> dict:
    return evaluate_gemini(transcript) if PROVIDER == "gemini" else evaluate_openai(transcript)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Agent Evaluation on Call")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE.replace("{{PROVIDER}}", PROVIDER)


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    suffix = Path(audio.filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        transcript = transcribe_audio(tmp_path)
        evaluation = evaluate_transcript(transcript)
    except Exception as e:
        raise HTTPException(500, f"Analysis failed ({PROVIDER}): {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    name_lookup = {p["key"]: p["name"] for p in EVAL_PARAMETERS}
    for item in evaluation.get("parameters", []):
        item["name"] = name_lookup.get(item["key"], item["key"])

    return JSONResponse(
        {
            "filename": audio.filename,
            "provider": PROVIDER,
            "transcript": transcript,
            "evaluation": evaluation,
        }
    )


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Agent Evaluation on Call</title>
<style>
  body { font-family: -apple-system, Segoe UI, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #1a1a1a; }
  h1 { font-size: 1.5rem; }
  .badge { display: inline-block; background: #eef2ff; color: #4338ca; padding: 2px 10px; border-radius: 12px; font-size: 0.8rem; font-weight: 600; margin-left: 8px; vertical-align: middle; }
  #dropzone { border: 2px dashed #999; border-radius: 10px; padding: 40px; text-align: center; cursor: pointer; }
  #dropzone.drag { background: #f0f6ff; border-color: #3b82f6; }
  button { background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-size: 1rem; margin-top: 16px; }
  button:disabled { background: #93b4e8; cursor: not-allowed; }
  #status { margin-top: 12px; color: #555; }
  table { width: 100%; border-collapse: collapse; margin-top: 20px; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e5e5e5; vertical-align: top; }
  th { background: #f7f7f7; }
  .score-5, .score-4 { color: #16a34a; font-weight: bold; }
  .score-3 { color: #ca8a04; font-weight: bold; }
  .score-2, .score-1 { color: #dc2626; font-weight: bold; }
  .score-NA { color: #999; }
  details { margin-top: 24px; }
  summary { cursor: pointer; font-weight: 600; }
  pre { white-space: pre-wrap; background: #fafafa; padding: 12px; border-radius: 6px; }
  ul { margin: 4px 0; }
</style>
</head>
<body>

<h1>Agent Evaluation on Call <span class="badge">{{PROVIDER}}</span></h1>
<p>Upload a call recording (.wav or .mp3). It will be transcribed and evaluated automatically.</p>

<div id="dropzone">
  <p>Drop audio file here, or click to select</p>
  <input type="file" id="fileInput" accept=".wav,.mp3" style="display:none">
</div>
<button id="analyzeBtn" disabled>Analyze Call</button>
<div id="status"></div>

<div id="results"></div>

<script>
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const analyzeBtn = document.getElementById('analyzeBtn');
const status = document.getElementById('status');
const results = document.getElementById('results');
let selectedFile = null;

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => { if (e.target.files.length) setFile(e.target.files[0]); });

function setFile(file) {
  selectedFile = file;
  dropzone.querySelector('p').textContent = `Selected: ${file.name}`;
  analyzeBtn.disabled = false;
}

analyzeBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  analyzeBtn.disabled = true;
  status.textContent = 'Transcribing and evaluating... this can take 30-60s.';
  results.innerHTML = '';

  const formData = new FormData();
  formData.append('audio', selectedFile);

  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: formData });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Request failed');
    }
    const data = await res.json();
    render(data);
    status.textContent = 'Done.';
  } catch (err) {
    status.textContent = 'Error: ' + err.message;
  } finally {
    analyzeBtn.disabled = false;
  }
});

function render(data) {
  const ev = data.evaluation;
  let rows = ev.parameters.map(p => `
    <tr>
      <td>${p.name}</td>
      <td class="score-${p.score}">${p.score}</td>
      <td>${p.justification}</td>
    </tr>
  `).join('');

  results.innerHTML = `
    <h2>Results: ${data.filename}</h2>
    <p><strong>Summary:</strong> ${ev.overall_summary}</p>
    <table>
      <tr><th>Parameter</th><th>Score</th><th>Justification</th></tr>
      ${rows}
    </table>
    <h3>Key Strengths</h3>
    <ul>${(ev.key_strengths||[]).map(s => `<li>${s}</li>`).join('')}</ul>
    <h3>Key Improvements</h3>
    <ul>${(ev.key_improvements||[]).map(s => `<li>${s}</li>`).join('')}</ul>
    <details>
      <summary>Full Transcript</summary>
      <pre>${data.transcript}</pre>
    </details>
  `;
}
</script>
</body>
</html>
"""