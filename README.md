# Bakery Assistant (עוזר המאפייה)

**An AI assistant that helps bakery employees answer customers correctly, and practise service and sales.**
Built in Hebrew, for a phone, at the HIT *AI for Good* Buildathon (December 2026).

**Live demo:** _link coming soon_ · **Demo video:** _see below_

<p align="center">
  <img src="docs/screenshots/1-chat.jpg" width="200" alt="Employee chat: answer from the store's data, with the related policy">
  <img src="docs/screenshots/2-manager.jpg" width="200" alt="Manager: AI turns free text into a draft that the manager approves">
  <img src="docs/screenshots/3-practice.jpg" width="200" alt="Practice: a talking virtual customer">
  <img src="docs/screenshots/4-feedback.jpg" width="200" alt="Feedback: scores and improvements by the store's policies">
</p>

## The problem

In a busy bakery, new employees get questions they can't answer: *How much is this with the coffee deal? Does it contain nuts? Is it dairy?* An experienced colleague isn't always free, and a wrong answer about an allergen or a price costs money and trust.

## What it does

| Screen | Who | What happens |
|---|---|---|
| **Ask** | Employee | Asks in plain Hebrew and gets a short answer **from the store's approved data only**, with its sources and the related store policy. If the data doesn't say, it says so and points to the shift manager. It never guesses. |
| **Manage** | Owner | Writes a promotion in free text. The AI turns it into a structured draft, the app checks it (unknown products, missing dates, update vs. new) and **nothing is saved until the owner approves**. |
| **Practise** | Employee | Talks to an animated virtual customer by **voice or text**. At the end: scores, strengths and improvements **based on the store's own policies**, and a suggested next practice. |
| **Knowledge** | Everyone | The approved catalogue: 41 products, promotions and policies (demo data). |

## How the answers stay trustworthy

The language model is never simply trusted. Its reply goes through checks in Python before the employee sees it (`core/knowledge_chat.py`):

- The model receives only approved data (active, in-date promotions), marked as data and not as instructions.
- Every source it cites must exist in that data, and an answer must cite at least one.
- **Every number in the answer (price, quantity, date) must appear in a cited item or in the question.** Otherwise the answer is replaced.
- Allergen, kosher and availability answers need a product whose field is actually filled in. If it isn't, the answer becomes "not enough information".
- If the model is unavailable, a plain search of the data answers simple questions, clearly labelled as *not AI*.

## Architecture

```mermaid
flowchart LR
    Phone["Phone web app<br/>web/static/index.html<br/>(Preact, RTL Hebrew)"] -->|JSON API| Server["web/server.py<br/>Python standard library"]
    Server --> Chat["knowledge_chat<br/>grounded Q&A + checks"]
    Server --> Ingest["ingestion<br/>free text → draft → approval"]
    Server --> Sim["simulation<br/>virtual customer + evaluation"]
    Server --> Audio["audio<br/>speech-to-text, text-to-speech"]
    Chat & Ingest & Sim --> LLM["llm<br/>one wrapper, JSON only"]
    Chat & Ingest & Sim --> Store[("store<br/>approved knowledge")]
    LLM --> Model["Gemini<br/>(OpenAI-compatible API)"]
    Audio --> Model
```

- **Backend:** Python, standard-library HTTP server, a JSON API over the team's modules. No framework.
- **Frontend:** one HTML file with Preact (no build step), right-to-left Hebrew, phone-first.
- **AI:** Gemini through its OpenAI-compatible endpoint. Any OpenAI-compatible provider works through environment variables.
- **Voice:** Gemini speech-to-text and text-to-speech.
- **Tests:** 100+ automated tests with `pytest`. The model is faked, so the tests never call a paid API.

## Run it locally

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your own API key in .env (never commit it)
python -m web.server               # open http://localhost:8000
```

Without a key, the chat still answers simple questions from the data (labelled *not AI*), and the other screens say clearly that AI is unavailable.

Tests: `python -m pytest -q`

## Hosting the public demo

`render.yaml` deploys the app to [Render](https://render.com) as a free web service. The API key is entered in Render's settings only, never in the repository.

With `--public` (used by `render.yaml`) the server:

- listens on the host's `$PORT`, with a `/healthz` check;
- limits AI calls per visitor per hour and for everyone per day (`DEMO_AI_PER_VISITOR`, `DEMO_AI_PER_DAY`), so the key's quota can't be drained;
- puts the demo data back 30 minutes after a visitor changes it (`DEMO_RESET_MINUTES`).

The microphone works on the hosted HTTPS link as well as on `localhost`.

## Team

| | Part |
|---|---|
| **Leonid** | Grounded employee chat and its answer checks (`core/knowledge_chat.py`), the shared model wrapper (`core/llm.py`), the phone web app and its API (`web/`): connecting the team's design to the backend, the talking customer and voice replies |
| **Or** | Knowledge store and manager intake: drafts, checks, approval (`core/store.py`, `core/ingestion.py`), demo data |
| **Anita** | Practice simulation and evaluation (`core/simulation.py`) |
| **Ilai** | Speech-to-text and text-to-speech (`core/audio.py`) |

The app's visual design was made by the team.

## Limits (honest list)

- All data is demo data, and the allergen details are synthetic. This is not verified manufacturer information.
- No user accounts. The screens are not a permission system.
- Practice scores are for training only, not an employee assessment.
- Voice recordings are sent to the AI provider for transcription.
- No measured effect on real sales or training yet.

More setup details in Hebrew, including the earlier Streamlit version: [README.he.md](README.he.md).
