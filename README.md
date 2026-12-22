# NoteFinder API

Small document search engine: Flask + SQLite, TF-IDF vectors and cosine similarity written in pure Python (no ML libraries). Add documents, search by keyword relevance, and find similar documents.

Built as a practice project for an AI/ML internship application. AI-assisted, synthetic data only. It is classic information retrieval, not a neural or LLM system.

Endpoints: `GET /api/health`, `POST/GET /api/docs`, `GET /api/search?q=`, `GET /api/docs/<id>/similar`.

Run: `pip install flask pytest && python -m pytest -q && python app.py`

On the free Vercel deploy the SQLite file is in `/tmp`, so documents reset when the instance recycles.

## Check the demo

[Open the service health check](https://notefinder-api.vercel.app/api/health). Use fictional examples only. The hosted database is temporary.

Send both title and body as strings. Invalid documents return HTTP 400 before indexing.
