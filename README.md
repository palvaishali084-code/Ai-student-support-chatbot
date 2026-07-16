# Student Support Chatbot

An end-to-end chatbot that answers common student questions about
**admissions, fees, and courses**.

- **Backend:** Python + Flask, with simple NLP (TF-IDF + cosine similarity via scikit-learn) for FAQ intent matching
- **Frontend:** React chat UI (single-file, runs directly in the browser — no build step needed)

## Project structure

```
student-chatbot/
├── backend/
│   ├── app.py            # Flask API (chat, health, faqs endpoints)
│   ├── intents.json       # FAQ dataset (admissions / fees / courses / small talk)
│   └── requirements.txt
├── frontend/
│   └── index.html         # React chat UI (loads React via CDN, no npm install required)
└── README.md
```

## 1. Run the backend

```bash
cd backend
pip install -r requirements.txt
python app.py
```

The API starts at `http://localhost:5000`.

**Endpoints:**
| Method | Route | Description |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/chat` | Body: `{"message": "..."}` → returns `{reply, tag, category, confidence}` |
| GET | `/api/faqs` | Returns all FAQs grouped by category |

Quick test:
```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "what documents do I need to apply?"}'
```

## 2. Run the frontend

No build tools required — just open the file:

```bash
cd frontend
open index.html        # macOS
# or double-click index.html in your file explorer
```

It loads React from a CDN directly in the browser and talks to the backend at
`http://localhost:5000`. If you serve it from a different backend URL, update
`API_BASE` near the top of the `<script>` block in `index.html`.

(If you'd rather run it as a proper dev server: `npx serve frontend` or
`python -m http.server` from inside the `frontend` folder both work fine too.)

## How the NLP works

1. Every FAQ entry in `intents.json` has a `tag`, a `category`, a list of
   example `patterns` (ways a student might phrase the question), and one or
   more `responses`.
2. On startup, all patterns across all intents are vectorized with
   **TF-IDF**.
3. When a message comes in, it's vectorized the same way and compared to
   every known pattern using **cosine similarity**.
4. The best-matching intent's response is returned — as long as the
   similarity score clears a confidence threshold (`0.30`). Below that,
   the bot admits it didn't understand and asks the student to rephrase.

## Extending it

- Add more Q&A pairs to `intents.json` (just add more `patterns` +
  `responses` under a `tag`/`category`) — no code changes needed.
- Swap in a stronger similarity threshold or a sentence-embedding model
  (e.g. `sentence-transformers`) if you outgrow TF-IDF.
- Add a `/api/chat` history/session id if you want multi-turn context.
