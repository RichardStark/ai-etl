# AGENTS.md

## Cursor Cloud specific instructions

### Project overview
This is a Chinese-language Knowledge Base ETL Admin Tool (知识库 ETL 管理台) — a Streamlit-based web UI that ingests documents (PDF/MD/TXT) and web URLs into a Supabase pgvector database via SiliconFlow embedding API. Only two source files: `admin.py` (Streamlit UI) and `ingest.py` (ETL logic).

### Running the app
```
streamlit run admin.py --server.port 8501 --server.headless true
```

### Required environment variables
The app reads from `.env.local` (fallback `.env`) in the project root. Required keys:
- `NEXT_PUBLIC_SUPABASE_URL` — Supabase project URL
- `NEXT_PUBLIC_SUPABASE_ANON_KEY` — Supabase anon key
- `SILICONFLOW_API_KEY` — SiliconFlow embedding API key

Optional (have defaults):
- `SILICONFLOW_BASE_URL` (default: `https://api.siliconflow.cn/v1`)
- `EMBEDDING_MODEL` (default: `BAAI/bge-m3`)

### Gotchas
- `ingest.py` creates Supabase and OpenAI clients at **module load time** (top-level), so the env vars must be set before importing. The Streamlit app imports from `ingest.py` at startup, meaning missing/invalid env vars will cause the sidebar "刷新统计" button to fail, but the UI itself still loads.
- `streamlit` is installed to `~/.local/bin`; make sure `$HOME/.local/bin` is on `PATH`.
- Linting: `ruff check .` — no config file needed, all checks pass with defaults.
- No automated test suite exists in this repo.
