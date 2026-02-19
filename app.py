import os
import tempfile
from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from faster_whisper import WhisperModel

API_TOKEN = os.getenv("API_TOKEN", "")
MODEL_SIZE = os.getenv("MODEL_SIZE", "small")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
THREADS = int(os.getenv("THREADS", "4"))

app = FastAPI()
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type=COMPUTE_TYPE, cpu_threads=THREADS)

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE, "compute_type": COMPUTE_TYPE, "threads": THREADS}

def _auth(auth: str | None):
    if not API_TOKEN:
        return
    if not auth or not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    if auth.split(" ", 1)[1] != API_TOKEN:
        raise HTTPException(status_code=403, detail="invalid token")

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...), authorization: str | None = Header(default=None)):
    _auth(authorization)

    suffix = os.path.splitext(file.filename or "audio.mp4")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name

    segments, info = model.transcribe(path, language="de", vad_filter=True)

    text_parts = []
    segs = []
    for s in segments:
        text_parts.append(s.text)
        segs.append({"start": s.start, "end": s.end, "text": s.text})

    return {"language": info.language, "duration": info.duration, "text": "".join(text_parts).strip(), "segments": segs}
