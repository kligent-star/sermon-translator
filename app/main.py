import os
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import List
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from starlette.requests import Request
from openai import OpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Audio Translator Fast Read Speed V2")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# 12 minutes: keeps chunks smaller and safer while still fast
CHUNK_SECONDS = 720

TRANSLATION_SYSTEM_PROMPT = (
    "You are a precise translator for sermons, Bible teachings, prophetic messages, and Christian ministry content. "
    "Translate into the requested target language naturally and accurately. "
    "Preserve meaning, paragraph flow, tone, names, and theological terms. "
    "Do not summarize. Do not add commentary."
)

def require_api_key():
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")

def ffmpeg_exists() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=False)
        return True
    except FileNotFoundError:
        return False

def sanitize_stem(name: str) -> str:
    stem = Path(name).stem
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem)
    return safe[:80] or f"job_{uuid.uuid4().hex[:8]}"

def split_audio_ffmpeg(input_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "chunk_%03d.mp3"
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
        "-c:a", "libmp3lame", "-b:a", "96k",
        str(pattern)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg 분할 실패: " + result.stderr[:1200])
    chunks = sorted(out_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("오디오 청크가 생성되지 않았습니다.")
    return chunks

def transcribe_one(chunk_path: Path, source_lang: str) -> str:
    local_client = OpenAI(api_key=OPENAI_API_KEY)
    with open(chunk_path, "rb") as audio_file:
        kwargs = {
            "model": "gpt-4o-mini-transcribe",
            "file": audio_file,
            "response_format": "text",
        }
        if source_lang and source_lang.lower() != "auto":
            kwargs["language"] = source_lang
        transcript = local_client.audio.transcriptions.create(**kwargs)
        text = getattr(transcript, "text", None) or str(transcript)
        return text.strip()

def translate_text(text: str, target_lang: str) -> str:
    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT + f" Translate into {target_lang}."},
            {"role": "user", "content": text}
        ]
    )
    return response.output_text.strip()

def translate_long_text(text: str, target_lang: str, chunk_chars: int = 3500) -> str:
    paragraphs = [p.strip() for p in text.split("\\n\\n") if p.strip()]
    parts = []
    current = ""
    for para in paragraphs:
        if len(para) > chunk_chars:
            if current:
                parts.append(current)
                current = ""
            for i in range(0, len(para), chunk_chars):
                parts.append(para[i:i+chunk_chars])
            continue
        candidate = para if not current else current + "\\n\\n" + para
        if len(candidate) <= chunk_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = para
    if current:
        parts.append(current)

    translated = []
    for part in parts:
        translated.append(translate_text(part, target_lang))
    return "\\n\\n".join(translated)

def download_youtube_audio(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(out_dir / "youtube_audio.%(ext)s")
    cmd = [sys.executable, "-m", "yt_dlp", "-x", "--audio-format", "mp3", "-o", out_template, url]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        stderr = (result.stderr or "")[:1200]
        stdout = (result.stdout or "")[:1200]
        raise RuntimeError("유튜브 다운로드 실패:\\n" + (stderr or stdout or "yt-dlp 실행 실패"))
    found = list(out_dir.glob("youtube_audio.*"))
    if not found:
        raise RuntimeError("유튜브 오디오 파일을 찾을 수 없습니다.")
    return found[0]

def process_audio_path(input_file: Path, original_name: str, source_lang: str, target_lang: str, make_srt: bool):
    require_api_key()
    if not ffmpeg_exists():
        raise HTTPException(status_code=500, detail="FFmpeg가 설치되어 있지 않습니다. 먼저 FFmpeg를 설치해주세요.")

    safe_stem = sanitize_stem(original_name) + "_" + uuid.uuid4().hex[:6]
    session_dir = OUTPUT_DIR / safe_stem
    if session_dir.exists():
        shutil.rmtree(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)

    suffix = input_file.suffix or ".mp3"
    saved_file = session_dir / f"input{suffix}"
    shutil.copy2(input_file, saved_file)

    chunks_dir = session_dir / "chunks"
    chunks = split_audio_ffmpeg(saved_file, chunks_dir)

    transcripts = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=max(1, MAX_WORKERS)) as ex:
        futures = {
            ex.submit(transcribe_one, chunk_path, source_lang): idx
            for idx, chunk_path in enumerate(chunks, start=1)
        }
        for fut in as_completed(futures):
            idx = futures[fut]
            transcripts[idx - 1] = fut.result()

    all_transcripts = [f"[Chunk {i}]\\n{t}" for i, t in enumerate(transcripts, start=1)]
    merged_transcript = "\\n\\n".join(all_transcripts)
    merged_translation = translate_long_text(merged_transcript, target_lang)

    (session_dir / "transcript.txt").write_text(merged_transcript, encoding="utf-8")
    (session_dir / "translation.txt").write_text(merged_translation, encoding="utf-8")

    downloads = {
        "transcript_txt": f"/download/{safe_stem}/transcript_txt",
        "translation_txt": f"/download/{safe_stem}/translation_txt",
        "json": f"/download/{safe_stem}/json",
    }

    if make_srt:
        src_lines, tgt_lines = [], []
        def ts(x):
            h = x // 3600; m = (x % 3600) // 60; s = x % 60
            return f"{h:02d}:{m:02d}:{s:02d},000"
        for idx, t in enumerate(transcripts, start=1):
            start = (idx - 1) * CHUNK_SECONDS
            end = idx * CHUNK_SECONDS
            src_lines += [str(idx), f"{ts(start)} --> {ts(end)}", t.strip(), ""]
        translated_parts = [p.strip() for p in merged_translation.split("\\n\\n") if p.strip()]
        for idx, t in enumerate(translated_parts, start=1):
            start = (idx - 1) * CHUNK_SECONDS
            end = idx * CHUNK_SECONDS
            tgt_lines += [str(idx), f"{ts(start)} --> {ts(end)}", t.strip(), ""]
        (session_dir / "transcript.srt").write_text("\\n".join(src_lines), encoding="utf-8")
        (session_dir / "translation.srt").write_text("\\n".join(tgt_lines), encoding="utf-8")
        downloads["transcript_srt"] = f"/download/{safe_stem}/transcript_srt"
        downloads["translation_srt"] = f"/download/{safe_stem}/translation_srt"

    result_json = {
        "filename": original_name,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "chunk_count": len(chunks),
        "chunk_seconds": CHUNK_SECONDS,
        "max_workers": MAX_WORKERS,
        "mode": "fast_read" if not make_srt else "channel_mode",
        "transcript": merged_transcript,
        "translation": merged_translation,
    }
    (session_dir / "result.json").write_text(json.dumps(result_json, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "job_id": safe_stem,
        "filename": original_name,
        "chunk_count": len(chunks),
        "transcript": merged_transcript,
        "translation": merged_translation,
        "downloads": downloads,
    }

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/process_files")
async def process_files(
    files: List[UploadFile] = File(...),
    source_lang: str = Form("auto"),
    target_lang: str = Form("Korean"),
    mode: str = Form("fast"),
):
    require_api_key()
    temp_dir = OUTPUT_DIR / ("tmp_" + uuid.uuid4().hex[:8])
    temp_dir.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for upload in files:
            original_name = upload.filename or "audio_input.mp3"
            suffix = Path(original_name).suffix or ".mp3"
            temp_path = temp_dir / f"{uuid.uuid4().hex}{suffix}"
            with open(temp_path, "wb") as f:
                shutil.copyfileobj(upload.file, f)
            results.append(process_audio_path(temp_path, original_name, source_lang, target_lang, make_srt=(mode=="channel")))
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return JSONResponse({"mode": mode, "count": len(results), "results": results})

@app.post("/process_youtube")
async def process_youtube(
    youtube_url: str = Form(...),
    source_lang: str = Form("auto"),
    target_lang: str = Form("Korean"),
    mode: str = Form("fast"),
):
    require_api_key()
    temp_dir = OUTPUT_DIR / ("yt_" + uuid.uuid4().hex[:8])
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        audio_path = download_youtube_audio(youtube_url, temp_dir)
        result = process_audio_path(audio_path, audio_path.name, source_lang, target_lang, make_srt=(mode=="channel"))
        return JSONResponse({"mode": mode, "result": result})
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.get("/download/{session_name}/{kind}")
async def download_file(session_name: str, kind: str):
    session_dir = OUTPUT_DIR / session_name
    mapping = {
        "transcript_txt": session_dir / "transcript.txt",
        "translation_txt": session_dir / "translation.txt",
        "json": session_dir / "result.json",
        "transcript_srt": session_dir / "transcript.srt",
        "translation_srt": session_dir / "translation.srt",
    }
    path = mapping.get(kind)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")
    return FileResponse(path)
