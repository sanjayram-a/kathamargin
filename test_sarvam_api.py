#!/usr/bin/env python3
"""
KathaMargin — Sarvam AI API Smoke Test Script
Tests all 6 Sarvam models required by KathaMargin using only the Python
standard library (no extra pip installs needed):

  1. sarvam-105b                 (POST /v2/chat/completions, reasoning + session affinity)
  2. sarvam-105b-conversations   (POST /v2/chat/completions, low-latency voice replies)
  3. sarvam-prism                (POST /v2/systemone, real-time intent routing)
  4. bulbul:v4-flash             (POST /text-to-speech, expressive TTS -> .wav)
  5. saaras:v4                   (POST /speech-to-text, codemix + keyterms ASR)
  6. sarvam-vision-v1            (POST /doc-ai/v1/job/parse -> poll -> download markdown)

Usage:
  cp .env.example .env           # add your SARVAM_API_KEY
  python test_sarvam_api.py                      # runs core tests (skips Vision by default)
  python test_sarvam_api.py --all                # runs all 6 tests including Vision (1-page sample PDF)
  python test_sarvam_api.py --only prism,105b    # run specific tests only
  python test_sarvam_api.py --skip-tts           # save TTS credits
  python test_sarvam_api.py --test-cache         # verify x-session-affinity prompt caching
  python test_sarvam_api.py --doc paper.pdf      # parse your own PDF/image with Sarvam Vision
  python test_sarvam_api.py --audio clip.wav     # transcribe your own audio with Saaras v4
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
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Minimal .env loader (no python-dotenv dependency required)
# ---------------------------------------------------------------------------
def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib urllib)
# ---------------------------------------------------------------------------
class APIError(RuntimeError):
    def __init__(self, status: int, body: str, url: str) -> None:
        self.status = status
        self.body = body
        self.url = url
        hint = ""
        if status == 401:
            hint = " (Check SARVAM_API_KEY in .env)"
        elif status == 402:
            hint = " (Insufficient credits — check dashboard.sarvam.ai Settings -> Billing)"
        elif status == 429:
            hint = " (Rate limited — wait a moment and retry)"
        super().__init__(f"HTTP {status} from {url}{hint}: {body[:600]}")


def http_json(
    method: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers)
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return json.loads(raw) if raw else {}, elapsed_ms
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise APIError(exc.code, body, url) from exc


def http_bytes(
    method: str,
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[bytes, float]:
    req = urllib.request.Request(url, headers=headers or {}, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return raw, elapsed_ms
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise APIError(exc.code, body, url) from exc


def encode_multipart(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----KathaMargin{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8")
        )
        chunks.append(f"{value}\r\n".encode("utf-8"))
    for name, filename, content, content_type in files:
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode(
                "utf-8"
            )
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(chunks)
    return body, f"multipart/form-data; boundary={boundary}"


def http_multipart(
    url: str,
    headers: dict[str, str],
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, bytes, str]],
    timeout: float = 90.0,
) -> tuple[dict[str, Any], float]:
    body, content_type = encode_multipart(fields, files)
    req_headers = dict(headers)
    req_headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return json.loads(raw) if raw else {}, elapsed_ms
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        raise APIError(exc.code, body_text, url) from exc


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


# ---------------------------------------------------------------------------
# Test runner state
# ---------------------------------------------------------------------------
@dataclass
class TestConfig:
    api_key: str
    base_url: str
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

    @property
    def auth_headers(self) -> dict[str, str]:
        return {"api-subscription-key": self.api_key}


@dataclass
class TestResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    latency_ms: float | None = None
    detail: str = ""


def preview(text: str | None, limit: int = 160) -> str:
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Individual API tests
# ---------------------------------------------------------------------------
def test_105b(cfg: TestConfig) -> TestResult:
    url = f"{cfg.base_url}/v2/chat/completions"
    headers = {**cfg.auth_headers, "x-session-affinity": cfg.session_id}
    doc_prefix = (
        "Document Excerpt:\n"
        "Scaled Dot-Product Attention computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V. "
        "Scaling by 1/sqrt(d_k) prevents dot products from growing too large and pushing softmax "
        "into regions with extremely small gradients.\n\n"
        "Role: Generate two short punchy debate lines between Host A (Author) and Host B (Reviewer #2)."
    )
    messages = [
        {"role": "system", "content": doc_prefix},
        {"role": "user", "content": "Debate why sqrt(d_k) scaling is needed in 2 short lines."},
    ]
    payload = {
        "model": cfg.llm_model,
        "messages": messages,
        "reasoning_effort": "low",
        "max_tokens": cfg.max_tokens,
    }
    data, ms = http_json("POST", url, headers, payload, timeout=60.0)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    cached_note = ""

    if cfg.test_cache:
        # Second turn shares the exact same system prefix + session affinity header
        payload2 = {
            "model": cfg.llm_model,
            "messages": messages
            + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Now give one Tanglish takeaway line."},
            ],
            "reasoning_effort": "low",
            "max_tokens": cfg.max_tokens,
        }
        data2, ms2 = http_json("POST", url, headers, payload2, timeout=60.0)
        usage2 = data2.get("usage") or {}
        prompt_details = usage2.get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens", usage2.get("cached_tokens"))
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


def test_conversations(cfg: TestConfig) -> TestResult:
    url = f"{cfg.base_url}/v2/chat/completions"
    payload = {
        "model": cfg.conv_model,
        "messages": [
            {
                "role": "system",
                "content": "You are KathaMargin's quick spoken doubt assistant. Reply in 1 short sentence.",
            },
            {
                "role": "user",
                "content": "Why do we divide QK^T by sqrt(d_k) before softmax?",
            },
        ],
        "max_tokens": 200,
    }
    data, ms = http_json("POST", url, cfg.auth_headers, payload, timeout=30.0)
    choice = (data.get("choices") or [{}])[0]
    content = (choice.get("message") or {}).get("content") or ""
    return TestResult(
        name=cfg.conv_model,
        status="PASS",
        latency_ms=ms,
        detail=f"reply='{preview(content, 140)}'",
    )


def test_prism(cfg: TestConfig) -> TestResult:
    url = f"{cfg.base_url}/v2/systemone"
    payload = {
        "model": cfg.prism_model,
        "state": (
            "Context: Reading 'Attention Is All You Need', Section 3.2.1 Scaled Dot-Product Attention.\n"
            "User voice interruption: 'Wait, draw how Q, K, and V multiply into attention weights in 3D!'"
        ),
        "questions": {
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
    }
    data, ms = http_json("POST", url, cfg.auth_headers, payload, timeout=20.0)
    answers = data.get("answers") or {}
    route_ans = answers.get("route") or {}
    visual_ans = answers.get("needs_visual") or {}
    return TestResult(
        name=cfg.prism_model,
        status="PASS",
        latency_ms=ms,
        detail=(
            f"route={route_ans.get('choice') or route_ans.get('top_option')} "
            f"(conf={route_ans.get('confidence')}) | "
            f"needs_visual={visual_ans.get('top_option')} ({visual_ans.get('noul')})"
        ),
    )


def test_tts(cfg: TestConfig, out_audio_path: Path) -> TestResult:
    if cfg.skip_tts:
        return TestResult(
            name=cfg.tts_model,
            status="SKIP",
            detail="Skipped (TEXT_ONLY_DEV_MODE=true or --skip-tts)",
        )
    url = f"{cfg.base_url}/text-to-speech"
    payload: dict[str, Any] = {
        "model": cfg.tts_model,
        "text": "Welcome to KathaMargin. Let us explore Scaled Dot-Product Attention together.",
        "language_code": cfg.language_code,
        "output_audio_codec": "wav",
        "speech_sample_rate": 22050,
        "enable_preprocessing": True,
    }
    if cfg.speaker_a:
        payload["speaker"] = cfg.speaker_a

    data, ms = http_json("POST", url, cfg.auth_headers, payload, timeout=30.0)
    audios = data.get("audios") or []
    if not audios:
        raise RuntimeError(f"TTS response missing 'audios': {str(data)[:300]}")
    audio_bytes = base64.b64decode(audios[0])
    out_audio_path.write_bytes(audio_bytes)
    return TestResult(
        name=cfg.tts_model,
        status="PASS",
        latency_ms=ms,
        detail=f"saved={out_audio_path.name} ({len(audio_bytes):,} bytes, speaker={cfg.speaker_a or 'default'})",
    )


def test_stt(cfg: TestConfig, fallback_wav: Path) -> TestResult:
    target = cfg.audio_path if cfg.audio_path else fallback_wav
    if not target.exists():
        return TestResult(
            name=cfg.stt_model,
            status="SKIP",
            detail="No audio file available (pass --audio clip.wav or run without --skip-tts)",
        )
    mime = mimetypes.guess_type(str(target))[0] or "audio/wav"
    audio_bytes = target.read_bytes()
    url = f"{cfg.base_url}/speech-to-text"
    fields = [
        ("model", cfg.stt_model),
        ("mode", "codemix"),
        ("keyterms", json.dumps(["KathaMargin", "Scaled Dot-Product Attention", "Transformer"])),
    ]
    files = [("file", target.name, audio_bytes, mime)]
    data, ms = http_multipart(url, cfg.auth_headers, fields, files, timeout=45.0)
    transcript = data.get("transcript") or ""
    return TestResult(
        name=cfg.stt_model,
        status="PASS",
        latency_ms=ms,
        detail=(
            f"lang={data.get('language_code')} (p={data.get('language_probability')}) | "
            f"transcript='{preview(transcript, 140)}'"
        ),
    )


def test_vision(cfg: TestConfig) -> TestResult:
    if cfg.doc_path is not None:
        doc_file = cfg.doc_path
        if not doc_file.exists():
            raise FileNotFoundError(f"Document not found: {doc_file}")
    else:
        doc_file = build_sample_pdf(cfg.out_dir / "sample_paper.pdf")

    mime = mimetypes.guess_type(str(doc_file))[0] or "application/pdf"
    file_bytes = doc_file.read_bytes()

    parse_url = f"{cfg.base_url}/doc-ai/v1/job/parse"
    fields = [
        ("language", cfg.language_code),
        ("output_format", "md"),
        ("content_type", "printed"),
    ]
    files = [("file", doc_file.name, file_bytes, mime)]
    t_total = time.perf_counter()
    job, submit_ms = http_multipart(parse_url, cfg.auth_headers, fields, files, timeout=60.0)
    job_id = job.get("job_id")
    if not job_id:
        raise RuntimeError(f"Vision parse response missing 'job_id': {str(job)[:300]}")

    status_url = f"{cfg.base_url}/doc-ai/v1/job/{job_id}/status"
    status = job.get("status", "pending")
    deadline = time.time() + 90.0
    while status not in {"completed", "partially_completed", "failed", "error"}:
        if time.time() >= deadline:
            raise TimeoutError(f"Vision job {job_id} timed out in state '{status}'")
        time.sleep(2.0)
        st_data, _ = http_json("GET", status_url, cfg.auth_headers, timeout=20.0)
        status = str(st_data.get("status", "")).lower()

    if status not in {"completed", "partially_completed"}:
        raise RuntimeError(f"Vision job {job_id} ended with status '{status}'")

    dl_meta_url = f"{cfg.base_url}/doc-ai/v1/job/{job_id}/download-url"
    dl_meta, _ = http_json("GET", dl_meta_url, cfg.auth_headers, timeout=20.0)
    presigned_url = dl_meta.get("url")
    if not presigned_url:
        raise RuntimeError(f"Download metadata missing 'url': {str(dl_meta)[:300]}")
    dl_headers = dl_meta.get("headers") or {}
    payload_bytes, _ = http_bytes(
        dl_meta.get("method", "GET"), presigned_url, headers=dl_headers, timeout=60.0
    )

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
ALL_KEYS = ["105b", "conv", "prism", "tts", "stt", "vision"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Smoke-test all Sarvam AI APIs needed by KathaMargin."
    )
    p.add_argument(
        "--only",
        help="Comma-separated subset to run: 105b,conv,prism,tts,stt,vision",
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
        base_url=os.environ.get("SARVAM_BASE_URL", "https://api.sarvam.ai").rstrip("/"),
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
        selected = ["105b", "conv", "prism", "tts", "stt"]
        if args.all or args.with_vision or args.doc is not None:
            selected.append("vision")

    wav_path = out_dir / "bulbul_test.wav"
    runners = {
        "105b": lambda: test_105b(cfg),
        "conv": lambda: test_conversations(cfg),
        "prism": lambda: test_prism(cfg),
        "tts": lambda: test_tts(cfg, wav_path),
        "stt": lambda: test_stt(cfg, wav_path),
        "vision": lambda: test_vision(cfg),
    }

    print(f"KathaMargin Sarvam API Test — Base URL: {cfg.base_url}")
    print(f"Selected: {', '.join(selected)} | Outputs: {out_dir}\n")

    results: list[TestResult] = []
    for key in selected:
        print(f"-> Running [{key}] ...", end=" ", flush=True)
        try:
            res = runners[key]()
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
