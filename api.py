import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from paddleocr import LayoutDetection

from layout_pipeline import CROP_DIR, OUTPUT_DIR, last_event, process_upload
from main import resolve_ollama_host

STATIC_DIR = Path(__file__).parent / "static"

ALLOWED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg"}

state: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    print("Finding Ollama server...")
    state["host"] = resolve_ollama_host()
    print(f"Connected to {state['host']}")

    CROP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    state["model"] = LayoutDetection(model_name="PP-DocLayoutV3", threshold=0.2)
    yield


app = FastAPI(title="Unlimited OCR", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "ollama": state.get("host")}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


def _save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}",
        )

    dest = OUTPUT_DIR / Path(file.filename or f"upload{suffix}").name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    return dest


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    dest = _save_upload(file)
    return last_event(process_upload(str(dest), state["model"], state["host"]))["result"]


@app.post("/ocr/stream")
async def ocr_stream(file: UploadFile = File(...)):
    dest = _save_upload(file)

    def generate():
        try:
            for event in process_upload(str(dest), state["model"], state["host"]):
                yield json.dumps(event) + "\n"
        except Exception as exc:  # surface pipeline errors to the frontend instead of a silent cutoff
            yield json.dumps({"stage": "error", "message": str(exc)}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@app.post("/ocr/bulk/stream")
async def ocr_bulk_stream(files: list[UploadFile] = File(...)):
    uploads = [(f.filename or f"upload_{i}", _save_upload(f)) for i, f in enumerate(files)]

    def generate():
        total = len(uploads)
        for index, (filename, dest) in enumerate(uploads):
            yield json.dumps({"stage": "file_start", "index": index, "total_files": total, "filename": filename}) + "\n"
            try:
                for event in process_upload(str(dest), state["model"], state["host"]):
                    yield json.dumps({**event, "index": index, "filename": filename}) + "\n"
            except Exception as exc:
                yield json.dumps({"stage": "error", "index": index, "filename": filename, "message": str(exc)}) + "\n"
        yield json.dumps({"stage": "bulk_complete", "total_files": total}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
