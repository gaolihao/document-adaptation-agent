# Document Editing Agent with Claim Checking

Give it a document and a request. It writes a version that fits the request, then checks it against your original to catch made-up claims.

**[Open the live demo](https://document-adaptation-agent.streamlit.app/)** (free, no sign-in). If it is asleep, click the button to wake it.

| Type | You give it | It writes |
|---|---|---|
| Proposal | A company profile and a client's request | A proposal that is open about what is missing |
| Report summary | A report and instructions | A summary for that audience |
| Product overview | Product details and a customer's needs | An overview for that customer |
| Resume | A resume and a job posting | The same resume, reworded for the job |
| Something else | Any document and instructions | A new version |

Built with Python, LangGraph, Gemini and Streamlit. It started as a [resume tailoring agent](https://github.com/gaolihao/Resume-Tailoring-Agent).

## How it works

```mermaid
flowchart TD
    A[Research agent<br>chooses its own tools] --> B[Work out what was asked for]
    B --> C[Compare it with the source]
    C --> D[Write a draft]
    D --> E{Model review<br>and word checks}
    E -- problems, up to 2 more tries --> D
    E -- approved, or out of tries --> F[PDF, Word and text]
```

1. **Research.** The model calls tools in a loop: `read_source`, `read_request` and `evidence_check`. If it skips the evidence checks, it is reminded once.
2. **Write and review.** A second model call reviews each draft. Then plain code checks it (`guardrails.py`), and **the code can overrule the model, never the other way round**.
3. **Be honest about leftovers.** Anything still unconfirmed after three drafts is shown to the user.

### What the code checks

- Numbers and names that are not in the source
- Promises of something the request asks for that the source does not mention, such as "works offline" or "evening support" (proposals and product overviews)
- Requirements copied from the request as if the source supported them
- Headings of roles or past projects that don't match the source
- Word limits given in the request

Facts from the request are allowed only in sections that restate it, such as "Your needs".

### What it can miss

The checks compare words, not meaning. They can miss an exaggeration, a promise worded differently from the request, a true number used for the wrong thing, or a made-up name at the start of a sentence. They can also flag harmless words. **Always read the result.**

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS or Linux: source .venv/bin/activate
pip install -e .
streamlit run streamlit_app.py
```

Without a model, the page runs a demo. The model's answers are prepared, with two made-up claims planted in each first draft. Everything else runs for real.

To use your own documents, copy `.env.example` to `.env` and set one of these:

- `GOOGLE_API_KEY`: a key from [Google AI Studio](https://aistudio.google.com/apikey)
- `MODEL_URL`: any server with OpenAI's chat format and tool calling, such as llama.cpp, so documents stay on your computer

From the command line:

```bash
doc-agent examples/proposal/source.txt --type proposal --request examples/proposal/request.txt
```

## Add a document type

Add one `DocumentType` to `src/doc_agent/doctypes.py`. It sets the labels, the writer's instructions, and how strict the checks are. The page, command line, prompts and checks pick it up.

## Safety

- The model can't choose a file or a link. Its tools only read the two inputs of that run.
- Links to private addresses are refused, including after a redirect.
- Each visitor's files go in a separate folder, deleted on **Start over** or after about six hours.

## Tests

```bash
pip install -e ".[dev]"
pytest
```
