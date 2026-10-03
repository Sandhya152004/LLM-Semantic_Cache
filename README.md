# LLM Semantic Cache

A production-style semantic caching layer for LLM-powered question answering, built with Cloudflare Workers, KV, Vectorize, and Workers AI.

The system avoids unnecessary LLM inference by first checking for an exact match and then searching for a high-confidence semantic match before falling back to the LLM.

## Live Demo

**Live application:**  
https://llm-semantic-cache-ui.pages.dev/

**Statistics dashboard:**  
https://llm-semantic-cache-ui.pages.dev/stats.html

---

## Overview

Repeated and semantically similar questions often result in unnecessary LLM inference.

This project implements a two-level cache:

```text
                    User Question
                         │
                         ▼
                Normalize Question
                         │
                         ▼
                  L1 · KV Exact Cache
                    │           │
                   HIT         MISS
                    │           │
                    │           ▼
                    │      BGE-small Embedding
                    │           │
                    │           ▼
                    │      Vectorize Search
                    │           │
                    │           ▼
                    │     Semantic Guards
                    │           │
                    │      High Confidence?
                    │        /        \
                    │      YES         NO
                    │       │           │
                    ▼       ▼           ▼
                 Cached Answer      LLM Fallback
                                     │
                                     ▼
                              Store for Reuse
