#!/usr/bin/env python3
"""
KathaMargin — Official Sarvam AI SDK (`sarvamai`) Smoke Test Script

Uses the official PyPI `sarvamai` SDK to test every Sarvam model required by
KathaMargin:

  0. models   client.chat_completion.list_models_v2()   (free auth check)
  1. 105b     client.chat.completions_v2(...)           (sarvam-105b + reasoning + session_affinity)
  2. conv     client.chat.completions_v2(...)           (sarvam-105b-conversations)
  3. prism    client.decisions.create(...)              (sarvam-prism System-1 router)
  4. tts      client.text_to_speech.convert(...)        (bulbul:v4-flash -> .wav)
  5. stt      client.speech_to_text.transcribe(...)     (saaras:v4 codemix + keyterms)
  6. vision   client.doc_ai.parse / get_status / get_download_url (sarvam-vision-v1)

Setup:
  copy .env.example .env             # add your SARVAM_API_KEY
  pip install -r requirements-test.txt   (or use the project .venv)

Usage:
  python test_sarvam_api.py                       # runs models,105b,conv,prism,tts,stt
  python test_sarvam_api.py --all                 # includes Vision (1-page sample PDF, ~Rs 0.50)
  python test_sarvam_api.py --only models,prism   # run specific tests only
  python test_sarvam_api.py --skip-tts            # save TTS credits
  python test_sarvam_api.py --test-cache          # verify session_affinity prompt caching
  python test_sarvam_api.py --doc paper.pdf       # parse your own PDF/image with Sarvam Vision
  python test_sarvam_api.py --audio clip.wav      # transcribe your own audio with Saaras v4
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError


ROOT_DIR = Path(__file__).resolve().parent
ALL_KEYS = ["models", "105b", "conv", "prism", "tts", "stt", "vision"]


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def preview(text: str | None, limit: int = 150) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def format_api_error(exc: ApiError) -> str:
    code = getattr(exc, "status_code", None)
    hint = ""
    if code == 401:
        hint = " (Check SARVAM_API_KEY in .env)"
    elif code == 402:
        hint = " (Insufficient credits — check dashboard.sarvam.ai Settings -> Billing)"
    elif code == 429:
        hint = " (Rate limited — wait a moment and retry)"
    body = getattr(exc, "body", exc)
    return f"HTTP {code}{hint}: {str(body)[:500]}"


# ---------------------------------------------------------------------------
# Pure-Python minimal 1-page PDF generator for Vision smoke test
# ---------------------------------------------------------------------------
def build_sample_pdf(out_path: Path) -> Path:
    text_lines = [
        "KathaMargin Sample Research Snippet",
        "Title: Scaled Dot-Product Attention (Quick Smoke Test)",
        "Formula: Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V",
        "Table: Method | BLEU | Params",
        "RNN + Attention | 24.6 | 120M",
        "Transformer Base | 27.3 | 65M",
    ]
    stream_parts = ["BT", "/F1 12 Tf", "50 740 Td", "18 TL"]
    for line in text_lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_parts.append(f"({escaped}) Tj T*")
    stream_parts.append("ET")
    stream_bytes = "\n".join(stream_parts).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    out_path.write_bytes(buf.getvalue())
    return out_path


@dataclass
class TestConfig:
    api_key: str
    llm_model: str
    conv_model: str
    prism_model: str
    stt_model: str
    tts_model: str
    vision_model: str
    language_code: str
    speaker_a: str
    max_tokens: int
    out_dir: Path
    skip_tts: bool
    test_cache: bool
    doc_path: Path | None
    audio_path: Path | None
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class TestResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    latency_ms: float | None = None
    detail: str = ""


# ---------------------------------------------------------------------------
# Individual official-SDK tests
# ---------------------------------------------------------------------------
def test_models(client: SarvamAI, _cfg: TestConfig) -> TestResult:
    t0 = time.perf_counter()
    resp = client.chat_completion.list_models_v2()
    ms = (time.perf_counter() - t0) * 1000.0
    ids = [m.id for m in (resp.data or [])]
    return TestResult(
        name="list_models_v2",
        status="PASS",
        latency_ms=ms,
        detail=f"{len(ids)} models available: {', '.join(ids[:8])}{'...' if len(ids) > 8 else ''}",
    )


def test_105b(client: SarvamAI, cfg: TestConfig) -> TestResult:
    doc_prefix = (
        "Document Excerpt:\n"
        "Scaled Dot-Product Attention computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V. "
        "Scaling by 1/sqrt(d_k) prevents dot products from growing too large and pushing softmax "
        "into regions with extremely small gradients.\n\n"
        "Role: Generate two short punchy debate lines between Host A (Author) and Host B (Reviewer #2)."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": doc_prefix},
        {"role": "user", "content": "Debate why sqrt(d_k) scaling is needed in 2 short lines."},
    ]

    t0 = time.perf_counter()
    resp = client.chat.completions_v2(
        model=cfg.llm_model,
        messages=messages,
        session_affinity=cfg.session_id,
        reasoning_effort="low",
        max_tokens=cfg.max_tokens,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    content = (resp.choices[0].message.content or "") if resp.choices else ""
    usage = resp.usage.model_dump() if getattr(resp, "usage", None) else {}
    cached_note = ""

    if cfg.test_cache:
        t1 = time.perf_counter()
        resp2 = client.chat.completions_v2(
            model=cfg.llm_model,
            messages=messages
            + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Now give one Tanglish takeaway line."},
            ],
            session_affinity=cfg.session_id,
            reasoning_effort="low",
            max_tokens=cfg.max_tokens,
        )
        ms2 = (time.perf_counter() - t1) * 1000.0
        usage2 = resp2.usage.model_dump() if getattr(resp2, "usage", None) else {}
        details2 = usage2.get("prompt_tokens_details") or {}
        cached_tokens = details2.get("cached_tokens", usage2.get("cached_tokens"))
        cached_note = f" | cache_turn2={ms2:.0f}ms cached_tokens={cached_tokens}"

    return TestResult(
        name=cfg.llm_model,
        status="PASS",
        latency_ms=ms,
        detail=(
            f"tokens(in={usage.get('prompt_tokens')}, out={usage.get('completion_tokens')})"
            f"{cached_note} | reply='{preview(content, 120)}'"
        ),
    )


def test_conversations(client: SarvamAI, cfg: TestConfig) -> TestResult:
    t0 = time.perf_counter()
    resp = client.chat.completions_v2(
        model=cfg.conv_model,
        messages=[
            {
                "role": "system",
                "content": "You are KathaMargin's quick spoken doubt assistant. Reply in 1 short sentence.",
            },
            {
                "role": "user",
                "content": "Why do we divide QK^T by sqrt(d_k) before softmax?",
            },
        ],
        session_affinity=cfg.session_id,
        max_tokens=200,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    content = (resp.choices[0].message.content or "") if resp.choices else ""
    return TestResult(
        name=cfg.conv_model,
        status="PASS",
        latency_ms=ms,
        detail=f"reply='{preview(content, 140)}'",
    )


def test_prism(client: SarvamAI, cfg: TestConfig) -> TestResult:
    t0 = time.perf_counter()
    resp = client.decisions.create(
        model=cfg.prism_model,
        state=(
            "Context: Reading 'Attention Is All You Need', Section 3.2.1 Scaled Dot-Product Attention.\n"
            "User voice interruption: 'Wait, draw how Q, K, and V multiply into attention weights in 3D!'"
        ),
        questions={
            "route": {
                "type": "choice",
                "instructions": "Which KathaMargin pipeline should handle this user interruption?",
                "criteria": {
                    "quick_clarification": "Simple one-line definition or quick factual clarification",
                    "deep_reasoning": "Mathematical derivation, proof, or deep alignment check",
                    "generate_3d_diagram": "User wants to visualize a concept, matrix, architecture, or geometry in 3D",
                    "critique_debate": "Challenge baselines, assumptions, ablations, or ask hosts to debate harder",
                },
            },
            "needs_visual": {
                "type": "noul",
                "instructions": "Does the user explicitly or implicitly ask for a visual diagram?",
            },
        },
    )
    ms = (time.perf_counter() - t0) * 1000.0
    route_ans = resp.answers.get("route")
    visual_ans = resp.answers.get("needs_visual")
    route_str = (
        f"{route_ans.choice} (conf={route_ans.confidence:.3f})"
        if route_ans is not None and hasattr(route_ans, "choice")
        else str(route_ans)
    )
    visual_str = (
        f"p={visual_ans.noul:.3f}"
        if visual_ans is not None and hasattr(visual_ans, "noul")
        else str(visual_ans)
    )
    return TestResult(
        name=cfg.prism_model,
        status="PASS",
        latency_ms=ms,
        detail=f"route={route_str} | needs_visual({visual_str})",
    )


def test_tts(client: SarvamAI, cfg: TestConfig, out_audio_path: Path) -> TestResult:
    if cfg.skip_tts:
        return TestResult(
            name=cfg.tts_model,
            status="SKIP",
            detail="Skipped (TEXT_ONLY_DEV_MODE=true or --skip-tts)",
        )
    kwargs: dict[str, Any] = {
        "text": "Welcome to KathaMargin. Let us explore Scaled Dot-Product Attention together.",
        "language_code": cfg.language_code,
        "model": cfg.tts_model,
        "output_audio_codec": "wav",
        "speech_sample_rate": 22050,
        "enable_preprocessing": True,
        "enable_cached_responses": True,
    }
    if cfg.speaker_a:
        kwargs["speaker"] = cfg.speaker_a

    t0 = time.perf_counter()
    resp = client.text_to_speech.convert(**kwargs)
    ms = (time.perf_counter() - t0) * 1000.0
    if not resp.audios:
        raise RuntimeError(f"TTS response missing 'audios': {resp}")
    audio_bytes = base64.b64decode(resp.audios[0])
    out_audio_path.write_bytes(audio_bytes)
    return TestResult(
        name=cfg.tts_model,
        status="PASS",
        latency_ms=ms,
        detail=f"saved={out_audio_path.name} ({len(audio_bytes):,} bytes, speaker={cfg.speaker_a or 'default'})",
    )


def test_stt(client: SarvamAI, cfg: TestConfig, fallback_wav: Path) -> TestResult:
    target = cfg.audio_path if cfg.audio_path else fallback_wav
    if not target.exists():
        return TestResult(
            name=cfg.stt_model,
            status="SKIP",
            detail="No audio file available (pass --audio clip.wav or run without --skip-tts)",
        )
    mime = mimetypes.guess_type(str(target))[0] or "audio/wav"
    t0 = time.perf_counter()
    with target.open("rb") as fh:
        resp = client.speech_to_text.transcribe(
            file=(target.name, fh, mime),
            model=cfg.stt_model,
            mode="codemix",
            keyterms=["KathaMargin", "Scaled Dot-Product Attention", "Transformer"],
        )
    ms = (time.perf_counter() - t0) * 1000.0
    return TestResult(
        name=cfg.stt_model,
        status="PASS",
        latency_ms=ms,
        detail=(
            f"lang={resp.language_code} (p={resp.language_probability}) | "
            f"transcript='{preview(resp.transcript, 140)}'"
        ),
    )


def test_vision(client: SarvamAI, cfg: TestConfig) -> TestResult:
    if cfg.doc_path is not None:
        doc_file = cfg.doc_path
        if not doc_file.exists():
            raise FileNotFoundError(f"Document not found: {doc_file}")
    else:
        doc_file = build_sample_pdf(cfg.out_dir / "sample_paper.pdf")

    mime = mimetypes.guess_type(str(doc_file))[0] or "application/pdf"
    t_total = time.perf_counter()
    with doc_file.open("rb") as fh:
        job = client.doc_ai.parse(
            file=[(doc_file.name, fh, mime)],
            language=cfg.language_code,
            output_format="md",
            content_type="printed",
            model=cfg.vision_model,
        )
    submit_ms = (time.perf_counter() - t_total) * 1000.0
    job_id = job.job_id
    status = str(job.status or "pending").lower()

    deadline = time.time() + 90.0
    while status not in {"completed", "partially_completed", "failed", "error"}:
        if time.time() >= deadline:
            raise TimeoutError(f"Vision job {job_id} timed out in state '{status}'")
        time.sleep(2.0)
        st = client.doc_ai.get_status(job_id)
        status = str(st.status or "").lower()

    if status not in {"completed", "partially_completed"}:
        raise RuntimeError(f"Vision job {job_id} ended with status '{status}'")

    dl = client.doc_ai.get_download_url(job_id)
    dl_headers = dict(dl.headers or {})
    dl_resp = httpx.request(
        dl.method or "GET",
        dl.url,
        headers=dl_headers,
        timeout=60.0,
        follow_redirects=True,
    )
    dl_resp.raise_for_status()
    payload_bytes = dl_resp.content

    vision_dir = cfg.out_dir / "vision_parsed"
    vision_dir.mkdir(parents=True, exist_ok=True)
    extracted_preview = ""
    if payload_bytes[:2] == b"PK":
        zip_path = vision_dir / f"{job_id}.zip"
        zip_path.write_bytes(payload_bytes)
        with zipfile.ZipFile(io.BytesIO(payload_bytes)) as zf:
            zf.extractall(vision_dir / job_id)
            md_names = [n for n in zf.namelist() if n.endswith((".md", ".txt"))]
            if md_names:
                extracted_preview = zf.read(md_names[0]).decode("utf-8", errors="replace")
    else:
        raw_path = vision_dir / f"{job_id}.md"
        raw_path.write_bytes(payload_bytes)
        extracted_preview = payload_bytes.decode("utf-8", errors="replace")

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return TestResult(
        name=cfg.vision_model,
        status="PASS",
        latency_ms=total_ms,
        detail=(
            f"job={job_id} status={status} submit={submit_ms:.0f}ms "
            f"bytes={len(payload_bytes):,} | md='{preview(extracted_preview, 110)}'"
        ),
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Smoke-test all Sarvam AI APIs needed by KathaMargin using the official sarvamai SDK."
    )
    p.add_argument(
        "--only",
        help="Comma-separated subset to run: models,105b,conv,prism,tts,stt,vision",
    )
    p.add_argument("--all", action="store_true", help="Include Vision parse test too")
    p.add_argument(
        "--with-vision", action="store_true", help="Include Vision parse test (~Rs 0.50/page)"
    )
    p.add_argument("--skip-tts", action="store_true", help="Skip Bulbul TTS call")
    p.add_argument(
        "--test-cache",
        action="store_true",
        help="Run a 2nd turn on sarvam-105b to verify prompt caching",
    )
    p.add_argument("--doc", type=Path, help="PDF or image path for Vision parse test")
    p.add_argument("--audio", type=Path, help="Audio file path for Saaras v4 STT test")
    return p.parse_args()


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    args = parse_args()

    api_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if not api_key or api_key == "your_sarvam_api_key_here":
        print(
            "ERROR: SARVAM_API_KEY is missing or still set to the placeholder.\n"
            "  1. Copy .env.example to .env\n"
            "  2. Create a key at https://dashboard.sarvam.ai (Settings -> API Keys)\n"
            "  3. Paste it into .env as SARVAM_API_KEY=...\n",
            file=sys.stderr,
        )
        return 2

    out_dir = ROOT_DIR / os.environ.get("TEST_OUTPUT_DIR", "test_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TestConfig(
        api_key=api_key,
        llm_model=os.environ.get("SARVAM_LLM_MODEL", "sarvam-105b"),
        conv_model=os.environ.get("SARVAM_CONV_MODEL", "sarvam-105b-conversations"),
        prism_model=os.environ.get("SARVAM_PRISM_MODEL", "sarvam-prism"),
        stt_model=os.environ.get("SARVAM_STT_MODEL", "saaras:v4"),
        tts_model=os.environ.get("SARVAM_TTS_MODEL", "bulbul:v4-flash"),
        vision_model=os.environ.get("SARVAM_VISION_MODEL", "sarvam-vision-v1"),
        language_code=os.environ.get("DEFAULT_LANGUAGE_CODE", "en-IN"),
        speaker_a=os.environ.get("TTS_SPEAKER_HOST_A", "").strip(),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "4096")),
        out_dir=out_dir,
        skip_tts=args.skip_tts or env_bool("TEXT_ONLY_DEV_MODE", False),
        test_cache=args.test_cache,
        doc_path=args.doc,
        audio_path=args.audio,
    )

    if args.only:
        selected = [s.strip().lower() for s in args.only.split(",") if s.strip()]
        invalid = [s for s in selected if s not in ALL_KEYS]
        if invalid:
            print(f"ERROR: Unknown test key(s): {invalid}. Valid: {ALL_KEYS}", file=sys.stderr)
            return 2
    else:
        selected = ["models", "105b", "conv", "prism", "tts", "stt"]
        if args.all or args.with_vision or args.doc is not None:
            selected.append("vision")

    client = SarvamAI(api_subscription_key=cfg.api_key)
    wav_path = out_dir / "bulbul_test.wav"
    runners = {
        "models": lambda: test_models(client, cfg),
        "105b": lambda: test_105b(client, cfg),
        "conv": lambda: test_conversations(client, cfg),
        "prism": lambda: test_prism(client, cfg),
        "tts": lambda: test_tts(client, cfg, wav_path),
        "stt": lambda: test_stt(client, cfg, wav_path),
        "vision": lambda: test_vision(client, cfg),
    }

    print(f"KathaMargin Sarvam API Test (official sarvamai SDK) — Outputs: {out_dir}")
    print(f"Selected: {', '.join(selected)}\n")

    results: list[TestResult] = []
    for key in selected:
        print(f"-> Running [{key}] ...", end=" ", flush=True)
        try:
            res = runners[key]()
        except ApiError as exc:
            res = TestResult(name=key, status="FAIL", detail=format_api_error(exc))
        except Exception as exc:  # noqa: BLE001
            res = TestResult(name=key, status="FAIL", detail=str(exc))
        results.append(res)
        lat = f"{res.latency_ms:.0f}ms" if res.latency_ms is not None else "-"
        print(f"{res.status} ({lat})")
        if res.detail:
            print(f"   {res.detail}")

    summary_path = out_dir / "last_results.json"
    summary_path.write_text(
        json.dumps([r.__dict__ for r in results], indent=2), encoding="utf-8"
    )

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status == "SKIP")
    print(f"\nSummary: {passed} PASS, {skipped} SKIP, {failed} FAIL (saved to {summary_path.name})")
    if "vision" not in selected:
        print("Tip: Run with --with-vision (or --doc your.pdf) to test Sarvam Vision Parse (~Rs 0.50/page).")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
