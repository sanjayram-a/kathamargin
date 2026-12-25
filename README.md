# KathaMargin

> **Status: 🚧 Under Construction** — Active hackathon build by **Team Resanus** for the Sarvam AI Year-End Hackathon. Expect frequent updates as we complete each milestone.

**An interruptible, voice-first deep reading studio for books, stories, PDFs, and dense research papers — powered end-to-end by Sarvam AI.**

> Upload a PDF, book page, story, or arXiv paper to parse layouts, tables, and math with **Sarvam Vision**, listen to a live two-voice audio discussion or debate in Tanglish/Hinglish/English (**Sarvam 105B** + **Bulbul v4 Flash**), and interrupt out loud via **Saaras v4** — where **Sarvam Prism** routes tough doubts into customizable deep-reasoning explanations and real-time interactive **3D visual diagrams**.

---

## Why KathaMargin?

People abandon long books, stories, technical PDFs, and especially research papers because static text feels passive and complex ideas are hard to visualize alone — while ordinary PDF-to-audio tools don't let you question or map out what you're hearing.

By combining full-document deep reasoning, custom system prompts, natural Indian code-mixed voice interruption, and voice-triggered 3D visuals, KathaMargin turns anything you read into an active, hands-free companion tailored to how you learn.

---

## Supported Document Modes

| Mode | Inputs | Default Audio Persona | 3D Explainer Focus |
| --- | --- | --- | --- |
| **Research Paper** *(Flagship)* | arXiv URL or PDF | Author vs. Reviewer #2 | Neural architectures, attention matrices, vector spaces, loss landscapes |
| **Book & Textbook** | Chapter PDF or photographed pages | Believer vs. Devil's Advocate / Prof vs. Student | Mental models, mechanical/scientific systems, hierarchies |
| **Story & Literature** | Short stories, chapters, regional scans | Expressive Narrator + Co-Host | 3D scene layouts, timelines, character-relationship graphs |
| **Any PDF / Custom** | Decks, manuals, whitepapers, notes | Driven by editable Custom System Prompt | Custom visual explanations & recall maps |

---

## Architecture Overview

```mermaid
flowchart LR
    U["PDF / arXiv / Image"] --> V["Sarvam Vision\n/doc-ai/v1/job/parse"]
    V --> C["Disk + SQLite Cache\n(Markdown + Keyterms)"]
    C --> L["Sarvam 105B\n(Full-Doc Prompt Cache)"]
    L --> T["Bulbul v4 Flash\n(2-Host Audio, Turn-by-Turn)"]
    M["User Voice Barge-In"] --> S["Saaras v4\n(Code-Mix + Keyterms)"]
    S --> P["Sarvam Prism\n/v2/systemone Router"]
    P -->|Quick Clarification| FC["Sarvam 105B Conversations"]
    P -->|Deep Reasoning| L
    P -->|3D Diagram| T3["Three.js Sandbox Stage"]
    FC --> T
```

---

## Sarvam AI Product Stack & Pricing

All endpoints share the single base URL **`https://api.sarvam.ai`** and authenticate via the **`api-subscription-key`** header.

| Model / API | Endpoint | Role in KathaMargin | Verified Pay-As-You-Go Rate (excl. GST) |
| --- | --- | --- | --- |
| **`sarvam-vision-v1`** | `POST /doc-ai/v1/job/parse` | Async PDF/image parsing → Markdown with intact tables, reading order & math | **₹0.50 / page** |
| **`sarvam-105b`** | `POST /v2/chat/completions` | Full-doc debate scripting, deep reasoning (`reasoning_effort`), 3D scene JSON | **₹10 / 1M** input, **₹0.25 / 1M** cached input, **₹25 / 1M** output |
| **`sarvam-105b-conversations`** | `POST /v2/chat/completions` | Instant spoken answers for quick voice interruptions (reasoning off) | Same Token Factory tier (no reasoning tokens) |
| **`sarvam-prism`** | `POST /v2/systemone` | Calibrated intent router (`choice` / `noul` / `score`) for voice barge-in | **₹4.00 / 1M** input, **₹0.00** output |
| **`saaras:v4`** | `POST /speech-to-text` | Speech-to-text (`mode=codemix`, `keyterms` up to 50 terms / 64 chars) | **₹0.49 / min** |
| **`bulbul:v4-flash`** | `POST /text-to-speech` (or `/stream`, `/ws`) | Sub-250ms multi-voice TTS with 200+ `<name>_<lang>_<style>` personas | **₹2.00 / 1k chars** |

> **Prompt Caching Tip:** Pass a consistent UUID in the **`x-session-affinity`** header on `/v2/chat/completions` and keep `[Base Rules + Custom Prompt + Full Parsed Document]` identical at the start of `messages` to trigger Sarvam's 40× cheaper cached input rate (₹0.25/1M vs ₹10/1M).

> **Doc AI Note:** `/doc-ai/v1/job/parse` is asynchronous (submit → poll `GET /doc-ai/v1/job/{job_id}/status` → fetch presigned URL at `GET /doc-ai/v1/job/{job_id}/download-url` → unzip Markdown). Always slice PDFs to the requested page range first.

---

## How to Get Your Sarvam API Key

1. Go to **[dashboard.sarvam.ai](https://dashboard.sarvam.ai)** and sign up / sign in.
   - New verified accounts receive free universal starter credits (typically ₹100–₹1,000 depending on active promos) usable across all Sarvam APIs — and credits do not expire.
2. Navigate to **Settings → API Keys** and click to generate a new key.
3. **Copy it immediately** — the dashboard only displays the key once. If lost, revoke it and create a new one.
4. Check your live balance anytime under **Settings → Billing**. (If credits hit zero, API calls return HTTP **`402`** rather than `429`.)
5. Store it locally in `.env` (already gitignored). **Never commit `.env` to GitHub.**

---

## Recommended Stack for Lowest Latency

Should we build KathaMargin with **Next.js (TypeScript)** full-stack or **React + TypeScript (Vite) + Python (FastAPI)**?

**Recommendation: React + TypeScript (Vite) frontend + Python (FastAPI async) backend**, deployed as a single persistent service (ideally in an **India/Mumbai region**).

| Factor | Next.js Full-Stack (TS / Vercel) | React + TS (Vite) + Python (FastAPI) |
| --- | --- | --- |
| **Pure API proxy overhead** | ~1–5 ms | ~1–5 ms (effectively tied — 99% of delay is network + model inference) |
| **Streaming TTS / STT WebSockets** | Poor on serverless (no persistent WS, cold starts) | **Native** — persistent async WS + `httpx.AsyncClient` HTTP/2 keep-alive |
| **Async Doc AI polling + caching** | Hits serverless timeouts (10–60s); ephemeral disk | **Native** — SQLite + local disk cache persist cleanly |
| **PDF page slicing & image prep** | Heavier/quirkier in Node serverless | **Best-in-class** (`pymupdf` / `pypdf` + Pillow) |
| **Three.js 3D sandbox lifecycle** | Requires `"use client"` / SSR guards | **Zero SSR friction** — pure client SPA |
| **Single-URL deployment** | Single URL on Vercel | Single URL — FastAPI serves API + Vite `dist/` (zero CORS preflight!) |
| **Official Sarvam SDK support** | `sarvamai` npm / community AI SDK | Official `sarvamai` Python SDK first-class |

### Biggest Real-World Latency Wins
1. **Deploy region beats language choice:** Hosting in Mumbai (`bom`) cuts ~150–220 ms off every round-trip to Sarvam compared to US-East.
2. **Reuse HTTP/2 connections:** One shared `httpx.AsyncClient` eliminates repeated TLS handshakes on every turn.
3. **Stream TTS audio:** Use `POST /text-to-speech/stream` or `wss://api.sarvam.ai/text-to-speech/ws` instead of waiting for full WAV synthesis.
4. **Route with Prism first (~44 ms):** Send quick clarifications to `sarvam-105b-conversations` (reasoning permanently off) so voice barge-in feels conversational.
5. **Prefetch 1 turn ahead:** Synthesize Bulbul audio only for the active/next turn, cached by `(text, voice_id, language)`.

---

## Quick Start: Test All Sarvam APIs

The smoke test script [`test_sarvam_api.py`](./test_sarvam_api.py) uses the **official [`sarvamai`](https://pypi.org/project/sarvamai/) PyPI SDK** (`>=0.1.52`) to verify every Sarvam API KathaMargin depends on:

- `client.chat_completion.list_models_v2()` *(free auth/connectivity check)*
- `client.chat.completions_v2(...)` *(for `sarvam-105b` + `session_affinity` caching & `sarvam-105b-conversations`)*
- `client.decisions.create(...)` *(for `sarvam-prism` calibrated routing)*
- `client.text_to_speech.convert(...)` *(for `bulbul:v4-flash` with `enable_cached_responses=True`)*
- `client.speech_to_text.transcribe(...)` *(for `saaras:v4` codemix + `keyterms`)*
- `client.doc_ai.parse(...)` / `get_status(...)` / `get_download_url(...)` *(for `sarvam-vision-v1`)*

### 1. Install official SDK & configure `.env`

```powershell
# Using the project virtual environment (recommended)
.\.venv\Scripts\activate
pip install -r requirements-test.txt

copy .env.example .env
# Edit .env and paste your SARVAM_API_KEY
```

### 2. Run the API tests

```powershell
# Core tests: models, sarvam-105b, sarvam-105b-conversations, sarvam-prism, bulbul:v4-flash, saaras:v4
# (Reuses Bulbul's generated WAV to round-trip test Saaras v4 STT automatically!)
python test_sarvam_api.py

# Free auth check only
python test_sarvam_api.py --only models

# Also test Sarvam Vision Parse (generates a tiny 1-page sample PDF — ~Rs 0.50)
python test_sarvam_api.py --with-vision

# Parse your own PDF or book-page image
python test_sarvam_api.py --only vision --doc path/to/page1.pdf

# Test prompt caching (sends 2nd turn with matching session_affinity + prefix)
python test_sarvam_api.py --only 105b --test-cache

# Save TTS credits while checking LLM + Prism routing
python test_sarvam_api.py --skip-tts

# Transcribe your own voice recording
python test_sarvam_api.py --only stt --audio path/to/voice.wav
```

Test artifacts (`bulbul_test.wav`, `vision_parsed/`, `last_results.json`) are saved to `test_outputs/` (gitignored).

---

## Credit-Saving Guardrails (₹1,000 Hackathon Budget)

- **Multi-layer caching:** Parsed Markdown (by file hash/arXiv ID), Bulbul audio (by `text + voice + language` hash), and 3D scene JSONs (by `doc + query` hash).
- **Page-range slicing:** Default to pages 1–5 instead of sending 50-page PDFs to Sarvam Vision.
- **`TEXT_ONLY_DEV_MODE=true`:** Skip TTS synthesis during UI/layout development (TTS + Vision dominate spend).
- **On-demand TTS:** Synthesize turn-by-turn on playback, never bulk-generate an entire 15-minute script upfront.
- **Pre-cached starter docs:** Ship 3 pre-parsed starter docs for zero-credit instant demos.
- **Explicit `max_tokens=4096`:** Prevent reasoning tokens on `sarvam-105b` from truncating final output.

---

## Repository Status

- [x] `.env.example` & `.gitignore`
- [x] [`test_sarvam_api.py`](./test_sarvam_api.py) — end-to-end smoke test for all 6 Sarvam APIs
- [x] Project README & architecture/stack guide
- [ ] Backend (`FastAPI` + SQLite cache + arXiv fetcher + Sarvam wrappers)
- [ ] Frontend (`React` + `TypeScript` + `Vite` + KaTeX viewer + Three.js sandbox stage)
- [ ] Pre-cached starter documents & live deployment
