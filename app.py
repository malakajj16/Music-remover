# -*- coding: utf-8 -*-
"""
صوت فقط | Vocals Only
=====================
موقع يشيل الموسيقى من أي أغنية ويخلي صوت المغني بس.
- تحط رابط يوتيوب  (أو ترفع ملف صوتي/فيديو)
- السيرفر ينزل الصوت، يفصل صوت المغني بنموذج ذكاء اصطناعي (MDX-Net / Kim_Vocal_2)
- يرجعلك ملف MP3 فيه الكلمات بصوت المغني بدون موسيقى

التشغيل:
    pip install -r requirements.txt
    python app.py
    افتح:  http://localhost:7860

تجربة سريعة بدون الموقع (على ملف عندك):
    python app.py --file song.mp3
"""

import os
import re
import sys
import time
import uuid
import queue
import shutil
import socket
import threading
import subprocess
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

# ─────────────────────────────── الإعدادات ───────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "work"            # ملفات مؤقتة (تنمسح وحدها)
MODELS_DIR = BASE_DIR / "models"        # النموذج ينزل هنا أول مرة (~65MB)

PORT = int(os.getenv("PORT", "7860"))
MAX_MINUTES = float(os.getenv("MAX_MINUTES", "12"))       # أقصى طول للأغنية
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "150"))  # أقصى حجم للملف المرفوع
KEEP_HOURS = float(os.getenv("KEEP_HOURS", "2"))          # بعدها تنمسح النتائج
MP3_BITRATE = os.getenv("MP3_BITRATE", "192k")
COOKIES_FILE = Path(os.getenv("YT_COOKIES", str(BASE_DIR / "cookies.txt")))  # اختياري

MODEL_NAME = os.getenv("VOCAL_MODEL", "Kim_Vocal_2.onnx")
MODEL_URL = ("https://github.com/TRvlvr/model_repo/releases/download/"
             "all_public_uvr_models/" + MODEL_NAME)

YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "www.youtu.be", "youtube-nocookie.com", "www.youtube-nocookie.com",
}

SR = 44100  # معدل العينات اللي يشتغل عليه النموذج


# ─────────────────────────────── ffmpeg ───────────────────────────────
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # يجيب ffmpeg جاهز مع pip (ويندوز/لينكس/ماك)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise RuntimeError("ffmpeg مش موجود. ثبّت: pip install imageio-ffmpeg")


FFMPEG = find_ffmpeg()


def decode_audio(path: Path) -> np.ndarray:
    """يحول أي ملف صوت/فيديو إلى مصفوفة [2, عدد العينات] بتردد 44.1kHz."""
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(path),
           "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError("ما قدرتش نقرأ الملف الصوتي. تأكد إنه ملف صوت أو فيديو سليم.")
    audio = np.frombuffer(p.stdout, dtype=np.float32).reshape(-1, 2).T
    return np.ascontiguousarray(audio)


def encode_mp3(audio: np.ndarray, out_path: Path, title: str = "") -> None:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    data = np.ascontiguousarray(audio.T.astype(np.float32)).tobytes()
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "f32le", "-ac", "2", "-ar", str(SR),
           "-i", "-", "-c:a", "libmp3lame", "-b:a", MP3_BITRATE]
    if title:
        cmd += ["-metadata", f"title={title} (Vocals)"]
    cmd.append(str(out_path))
    p = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("فشل حفظ ملف MP3: " + p.stderr.decode(errors="ignore")[-300:])


# ─────────────────────────── محرك فصل الصوت ───────────────────────────
class VocalSeparator:
    """
    فصل صوت المغني بنموذج MDX-Net (ONNX) — يشتغل على المعالج CPU بدون كرت شاشة.
    الفكرة: نحول الصوت لطيف ترددي (STFT)، النموذج يتنبأ بطيف الصوت البشري فقط،
    ونرجعه لموجة صوتية (iSTFT).
    """
    N_FFT = 7680
    HOP = 1024
    DIM_F = 3072
    DIM_T = 256

    def __init__(self, model_path: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, os.cpu_count() or 1)
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_path), opts,
                                         providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.chunk = self.HOP * (self.DIM_T - 1)       # طول القطعة بالعينات
        self.trim = self.N_FFT // 2                     # حواف نرميها من كل قطعة
        self.gen = self.chunk - 2 * self.trim           # الجزء المفيد من كل قطعة
        n = np.arange(self.N_FFT)
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * n / self.N_FFT)).astype(np.float32)
        # مقام إعادة البناء (overlap-add) — ثابت لأن طول القطعة ثابت
        env = np.zeros(self.N_FFT + self.HOP * (self.DIM_T - 1), dtype=np.float32)
        w2 = self.window ** 2
        for t in range(self.DIM_T):
            env[t * self.HOP: t * self.HOP + self.N_FFT] += w2
        self.env = np.maximum(env, 1e-8)

    # STFT مطابق لـ torch.stft(center=True, reflect)
    def _stft(self, x: np.ndarray) -> np.ndarray:
        pad = self.N_FFT // 2
        out = np.empty((1, 4, self.DIM_F, self.DIM_T), dtype=np.float32)
        for c in range(2):
            xp = np.pad(x[c], (pad, pad), mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(xp, self.N_FFT)[::self.HOP]
            spec = np.fft.rfft(frames * self.window, axis=1).T[: self.DIM_F]  # [F, T]
            out[0, 2 * c] = spec.real
            out[0, 2 * c + 1] = spec.imag
        return out

    # iSTFT مطابق لـ torch.istft(center=True)
    def _istft(self, spec: np.ndarray) -> np.ndarray:
        n_bins = self.N_FFT // 2 + 1
        wave = np.empty((2, self.chunk), dtype=np.float32)
        for c in range(2):
            full = np.zeros((n_bins, self.DIM_T), dtype=np.complex64)
            full[: self.DIM_F] = spec[0, 2 * c] + 1j * spec[0, 2 * c + 1]
            frames = np.fft.irfft(full.T, n=self.N_FFT, axis=1).astype(np.float32) * self.window
            y = np.zeros_like(self.env)
            for t in range(self.DIM_T):
                y[t * self.HOP: t * self.HOP + self.N_FFT] += frames[t]
            y /= self.env
            wave[c] = y[self.N_FFT // 2: self.N_FFT // 2 + self.chunk]
        return wave

    def separate(self, mix: np.ndarray, denoise: bool = False, progress=None) -> np.ndarray:
        """mix: [2, n] → يرجع صوت المغني [2, n]"""
        n = mix.shape[1]
        pad = self.gen - n % self.gen
        mix_p = np.concatenate([np.zeros((2, self.trim), np.float32), mix,
                                np.zeros((2, pad + self.trim), np.float32)], axis=1)
        out = np.zeros((2, n + pad), dtype=np.float32)
        total = (n + pad) // self.gen
        for k in range(total):
            i = k * self.gen
            spec = self._stft(mix_p[:, i: i + self.chunk])
            pred = self.sess.run(None, {self.input_name: spec})[0]
            if denoise:  # نمرر الإشارة مقلوبة كمان ونأخذ المتوسط → ضوضاء أقل
                pred = 0.5 * (pred - self.sess.run(None, {self.input_name: -spec})[0])
            out[:, i: i + self.gen] = self._istft(pred)[:, self.trim: self.trim + self.gen]
            if progress:
                progress((k + 1) / total)
        return out[:, :n]


_separator = None
_separator_lock = threading.Lock()


def get_separator() -> VocalSeparator:
    global _separator
    with _separator_lock:
        if _separator is None:
            MODELS_DIR.mkdir(exist_ok=True)
            path = MODELS_DIR / MODEL_NAME
            if not path.exists() or path.stat().st_size < 1_000_000:
                print(f"⬇️  تنزيل نموذج الذكاء الاصطناعي ({MODEL_NAME}) أول مرة فقط...")
                tmp = path.with_suffix(".part")
                urllib.request.urlretrieve(MODEL_URL, tmp)
                tmp.replace(path)
                print("✅ تم تنزيل النموذج")
            _separator = VocalSeparator(path)
        return _separator


# ─────────────────────────── التنزيل من يوتيوب ───────────────────────────
def is_youtube_url(url: str) -> bool:
    try:
        u = urlparse(url.strip())
        return u.scheme in ("http", "https") and (u.hostname or "").lower() in YOUTUBE_HOSTS
    except Exception:
        return False


def friendly_yt_error(msg: str) -> str:
    m = msg.lower()
    if ("confirm you" in m and "bot" in m) or "sign in to confirm" in m:
        return ("يوتيوب طلب تحقق من السيرفر (Sign in to confirm you're not a bot). "
                "الحل: حط ملف cookies.txt جنب app.py، أو ارفع ملف الأغنية مباشرة.")
    if any(k in m for k in ("failed to resolve", "name or service not known", "getaddrinfo",
                            "unable to connect", "timed out", "connection refused")):
        return "السيرفر ما يقدرش يوصل ليوتيوب (مشكلة إنترنت أو الاستضافة تحجب يوتيوب). جرب رفع الملف."
    if "private" in m:
        return "الفيديو خاص (Private) وما نقدروش نوصلوله."
    if "age" in m and ("restrict" in m or "confirm your age" in m):
        return "الفيديو مقيد بالعمر — يحتاج cookies.txt من حساب مسجل."
    if "unavailable" in m or "not available" in m:
        return "الفيديو غير متاح أو محذوف."
    if "live" in m:
        return "ما نقدروش نخدموا على بث مباشر."
    return "صار خطأ في تنزيل الفيديو من يوتيوب. تأكد من الرابط وجرب مرة ثانية."


def download_youtube(url: str, job_dir: Path, on_progress) -> tuple:
    import yt_dlp

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                on_progress(min(1.0, d.get("downloaded_bytes", 0) / total))

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(job_dir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "ffmpeg_location": FFMPEG,
        "max_filesize": int(MAX_UPLOAD_MB * 1024 * 1024 * 2),
        "progress_hooks": [hook],
    }
    try:
        import deno  # Deno من pip — يوتيوب يحتاجه لحل تحديات الجافاسكربت
        opts["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except Exception:
        pass
    if COOKIES_FILE.exists():
        opts["cookiefile"] = str(COOKIES_FILE)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info.get("_type") == "playlist":
                raise ValueError("هذا رابط قائمة تشغيل — حط رابط أغنية وحدة.")
            if info.get("is_live"):
                raise ValueError("ما نقدروش نخدموا على بث مباشر.")
            duration = info.get("duration") or 0
            if duration and duration > MAX_MINUTES * 60:
                raise ValueError(f"الأغنية أطول من {int(MAX_MINUTES)} دقيقة.")
            ydl.process_ie_result(info, download=True)
            title = info.get("title") or "song"
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(friendly_yt_error(str(e)))

    files = [f for f in job_dir.glob("source.*") if f.suffix not in (".part", ".ytdl")]
    if not files:
        raise ValueError("ما تنزلش الصوت من يوتيوب. جرب مرة ثانية.")
    return files[0], title


# ─────────────────────────── نظام المهام (طابور) ───────────────────────────
JOBS = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE = queue.Queue()


def safe_title(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", name).strip()
    return (name[:80] or "song")


def update(job_id, **kw):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kw)


def new_job(kind: str, title: str = "", **extra) -> str:
    job_id = uuid.uuid4().hex[:12]
    (WORK_DIR / job_id).mkdir(parents=True, exist_ok=True)
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "kind": kind, "status": "queued", "progress": 0.0,
                        "message": "في الانتظار...", "title": title, "created": time.time(),
                        "error": None, **extra}
    JOB_QUEUE.put(job_id)
    return job_id


def queue_position(job_id: str) -> int:
    with JOBS_LOCK:
        waiting = sorted((j["created"], j["id"]) for j in JOBS.values() if j["status"] == "queued")
    for i, (_, jid) in enumerate(waiting):
        if jid == job_id:
            return i + 1
    return 0


def process_job(job_id: str):
    job = JOBS[job_id]
    job_dir = WORK_DIR / job_id

    if job["kind"] == "youtube":
        update(job_id, status="downloading", message="جاري تنزيل الأغنية من يوتيوب...", progress=0.02)
        src, title = download_youtube(job["url"], job_dir,
                                      lambda p: update(job_id, progress=0.02 + 0.13 * p))
        update(job_id, title=title)
    else:
        src = Path(job["src"])

    update(job_id, status="separating", message="تجهيز الصوت...", progress=0.15)
    mix = decode_audio(src)
    seconds = mix.shape[1] / SR
    if seconds < 1:
        raise ValueError("الملف فاضي أو قصير جداً.")
    if seconds > MAX_MINUTES * 60:
        raise ValueError(f"الأغنية أطول من {int(MAX_MINUTES)} دقيقة.")

    update(job_id, message="الذكاء الاصطناعي يفصل صوت المغني عن الموسيقى...")
    sep = get_separator()
    vocals = sep.separate(mix, denoise=job.get("denoise", False),
                          progress=lambda p: update(job_id, progress=0.15 + 0.8 * p))

    update(job_id, status="encoding", message="حفظ الملف...", progress=0.96)
    out = job_dir / "vocals.mp3"
    encode_mp3(vocals, out, JOBS[job_id].get("title", ""))
    try:
        src.unlink()
    except Exception:
        pass
    update(job_id, status="done", message="جاهز ✅", progress=1.0, output=str(out),
           duration=round(seconds, 1))


def worker_loop():
    while True:
        job_id = JOB_QUEUE.get()
        try:
            process_job(job_id)
        except ValueError as e:
            update(job_id, status="error", error=str(e), message=str(e))
        except Exception as e:
            print("❌ خطأ في المهمة", job_id, repr(e))
            update(job_id, status="error", error="صار خطأ غير متوقع أثناء المعالجة. جرب مرة ثانية.",
                   message="خطأ")
        finally:
            JOB_QUEUE.task_done()


def cleanup_loop():
    while True:
        time.sleep(600)
        limit = time.time() - KEEP_HOURS * 3600
        with JOBS_LOCK:
            old = [jid for jid, j in JOBS.items()
                   if j["created"] < limit and j["status"] in ("done", "error")]
            for jid in old:
                JOBS.pop(jid, None)
        for jid in old:
            shutil.rmtree(WORK_DIR / jid, ignore_errors=True)


# ─────────────────────────────── الموقع (API) ───────────────────────────────
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    WORK_DIR.mkdir(exist_ok=True)
    threading.Thread(target=worker_loop, daemon=True).start()
    threading.Thread(target=cleanup_loop, daemon=True).start()
    threading.Thread(target=get_separator, daemon=True).start()  # تجهيز النموذج مسبقاً
    yield


app = FastAPI(title="Vocals Only", lifespan=lifespan)
# يسمح للصفحة تشتغل من GitHub Pages وتكلم السيرفر
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class YoutubeIn(BaseModel):
    url: str
    denoise: bool = False


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "model_ready": _separator is not None,
            "max_minutes": MAX_MINUTES, "max_upload_mb": MAX_UPLOAD_MB}


@app.post("/api/youtube")
def from_youtube(body: YoutubeIn):
    url = body.url.strip()
    if not is_youtube_url(url):
        raise HTTPException(400, "الرابط لازم يكون من يوتيوب (youtube.com أو youtu.be).")
    job_id = new_job("youtube", url=url, denoise=body.denoise)
    return {"job_id": job_id}


@app.post("/api/upload")
async def from_upload(file: UploadFile = File(...), denoise: bool = Form(False)):
    job_id = uuid.uuid4().hex[:12]
    tmp_dir = WORK_DIR / ("up_" + job_id)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "").suffix.lower()[:6] or ".bin"
    dst = tmp_dir / ("source" + ext)
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with open(dst, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise HTTPException(413, f"الملف أكبر من {int(MAX_UPLOAD_MB)} ميجا.")
            f.write(chunk)
    title = safe_title(Path(file.filename or "song").stem)
    jid = new_job("upload", title=title, src=str(dst), denoise=denoise)
    return {"job_id": jid}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(404, "المهمة غير موجودة أو انتهت صلاحيتها.")
        data = {k: job.get(k) for k in ("id", "status", "progress", "message", "title", "error", "duration")}
    data["progress"] = round(float(data["progress"] or 0) * 100, 1)
    data["queue_position"] = queue_position(job_id) if data["status"] == "queued" else 0
    return data


def _job_file(job_id: str) -> tuple:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        raise HTTPException(404, "الملف مش جاهز.")
    return Path(job["output"]), safe_title(job.get("title") or "song")


@app.get("/api/job/{job_id}/audio")
def job_audio(job_id: str):
    path, _ = _job_file(job_id)
    return FileResponse(path, media_type="audio/mpeg")


@app.get("/api/job/{job_id}/download")
def job_download(job_id: str):
    path, title = _job_file(job_id)
    return FileResponse(path, media_type="audio/mpeg", filename=f"{title} - vocals.mp3")


# ─────────────────────────────── التشغيل ───────────────────────────────
def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def cli_separate(path: str, denoise: bool):
    src = Path(path)
    print("🎵 قراءة:", src.name)
    mix = decode_audio(src)
    sep = get_separator()
    t0 = time.time()
    vocals = sep.separate(mix, denoise=denoise,
                          progress=lambda p: print(f"\r   فصل الصوت: {p*100:5.1f}%", end="", flush=True))
    print(f"\n⏱️  استغرق {time.time() - t0:.1f} ثانية")
    out = src.with_name(src.stem + " - vocals.mp3")
    encode_mp3(vocals, out, src.stem)
    print("✅ النتيجة:", out)


if __name__ == "__main__":
    if "--file" in sys.argv:
        cli_separate(sys.argv[sys.argv.index("--file") + 1], "--denoise" in sys.argv)
        sys.exit(0)
    import uvicorn
    get_separator()
    print("\n" + "═" * 50)
    print("  🎤 الموقع شغال:")
    print(f"     على هذا الجهاز:   http://localhost:{PORT}")
    print(f"     من تلفونك (نفس الواي فاي):  http://{lan_ip()}:{PORT}")
    print("═" * 50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
