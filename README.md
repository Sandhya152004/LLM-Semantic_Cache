# LLM Semantic Cache — Recruiter Demo UI

A thin frontend for the Cloudflare Worker semantic-cache project.

## Architecture

The frontend calls:

`https://my-cache.llm-cache.workers.dev`

The backend remains responsible for:

1. L1 exact KV lookup
2. BGE-small embedding
3. Vectorize semantic retrieval
4. semantic safety guards
5. LLM fallback
6. answer caching and semantic-vector storage

The frontend does not contain or duplicate cache logic.

## Run locally

Because this is a static frontend, it can be served with any static server.

For example:

```bash
python -m http.server 5500
```

Then open:

`http://localhost:5500`

## Important

The Worker currently returns normal JSON responses but does not expose CORS headers in the pasted Worker code. If the UI is hosted on a different origin, the browser will require CORS headers from the Worker.

This does not affect the backend logic. Add only the minimal CORS handling when connecting the deployed UI.
