# Kanpo Chatbot Server

Vercel Python Runtime + FastAPI backend for the Kanpo chatbot frontend.

## Local checks

```bash
uv run --extra dev pytest -q -s
uv run python -c "from app.main import app; print(app.title)"
uv run python -c "from api.index import app; print(app.title)"
uv run --extra dev uvicorn app.main:app --reload --port 8000
```

## Vercel deployment

- Set the Vercel project Root Directory to `chatbot_server`.
- Keep Framework Preset on FastAPI or automatic detection.
- Do not set custom Build Command or Output Directory values.
- Vercel loads `api/index.py`, which exports the application from `app/main.py`.

## Required environment

Copy `.env.example` and set:

- `DATABASE_URL`: Supabase transaction pooler URL.
- `SUPABASE_URL`
- `SUPABASE_ANON_KEY`
- `OPENAI_API_KEY`
- `KB_SQLITE_PATH`: defaults to `data/db/chatbot.sqlite`.
- `FRONTEND_ORIGINS`: comma-separated allowed origins.

Apply the SQL files in `migrations/` to Supabase in numeric order before deployment.
