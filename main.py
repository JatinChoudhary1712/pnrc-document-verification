import base64
import io
import json
import re
import socket
import struct
import sys
from collections import Counter

import fitz
import openpyxl
import requests
from PIL import Image

# ----------------------------
# Configuration
# ----------------------------
MODEL = "GLM-OCR:latest"
JSON_DATA_PATH = "json_data"
AADHAR_FIELD = "Aadhar Card Document"
EXCEL_OUTPUT_PATH = "aadhar_extract.xlsx"
MAX_IMAGE_DIM = 4096
MAX_TOKENS = 8192

TEXT_PROMPT = "Text Recognition:"
TABLE_PROMPT = "Table Recognition:"


# ----------------------------
# Find Ollama Server
# ----------------------------
def resolve_ollama_host():
    candidates = ["http://localhost:11434"]

    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                fields = line.split()
                if fields[1] == "00000000":
                    gateway_ip = socket.inet_ntoa(
                        struct.pack("<L", int(fields[2], 16))
                    )
                    candidates.append(f"http://{gateway_ip}:11434")
                    break
    except OSError:
        pass

    for host in candidates:
        try:
            if requests.get(f"{host}/api/tags", timeout=2).ok:
                return host
        except requests.RequestException:
            continue

    raise RuntimeError(
        "Could not connect to Ollama. "
        "Ensure Ollama is running on port 11434."
    )


# ----------------------------
# Load & Resize Image
# ----------------------------
def load_image_b64(path: str, max_dim: int) -> str:
    if path.startswith(("http://", "https://")):
        raw = requests.get(path, timeout=30).content
    else:
        with open(path, "rb") as f:
            raw = f.read()

    if raw[:4] == b"%PDF":
        page = fitz.open(stream=raw, filetype="pdf")[0]
        raw = page.get_pixmap(dpi=200).tobytes("png")

    image = Image.open(io.BytesIO(raw)).convert("RGB")

    image.thumbnail((max_dim, max_dim), Image.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ----------------------------
# OCR
# ----------------------------
def run_ocr(
    host: str,
    prompt: str,
    image_b64: str | list[str] | None = None,
    model: str = MODEL,
):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": MAX_TOKENS,
            "num_ctx": 32768,
            "temperature": 0,
            "top_p": 0.00001,
            "top_k": 1,
            "repeat_penalty": 1.1,
        },
    }
    if image_b64 is not None:
        payload["images"] = image_b64 if isinstance(image_b64, list) else [image_b64]

    response = requests.post(
        f"{host}/api/generate",
        json=payload,
        timeout=300,
        stream=True,
    )

    if not response.ok:
        print(f"\nOllama error {response.status_code}: {response.text}")
    response.raise_for_status()

    # Small/ambiguous crops sometimes make the model answer correctly, then
    # keep going: either it echoes the answer again inside a spurious
    # "```markdown" fence, or it cycles the same phrase/paragraph outright,
    # with or without line breaks, until num_predict is hit. Check after
    # every streamed chunk and cut the connection the moment either happens,
    # instead of waiting out the full token budget.
    text = ""
    for line in response.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        text += chunk["response"]

        fence = text.find("```")
        if fence != -1:
            response.close()
            return text[:fence].rstrip()

        cut = cut_repeating_tail(text)
        if cut is not None:
            response.close()
            return cut

        if chunk.get("done"):
            break

    return text


def cut_repeating_tail(
    text: str, min_period: int = 4, min_total_span: int = 20, min_repeats: int = 4, max_period: int = 400
) -> str | None:
    n = len(text)
    for period in range(min_period, max_period + 1):
        repeats = max(min_repeats, -(-min_total_span // period))
        span = period * repeats
        if n < span:
            continue
        tail = text[-span:]
        block = tail[:period]
        if not all(tail[i * period:(i + 1) * period] == block for i in range(repeats)):
            continue
        start = n - span
        while start - period >= 0 and text[start - period:start] == block:
            start -= period
        return text[: start + period]
    return None


# ----------------------------
# Structuring
# ----------------------------
AADHAR_NO_LINE = re.compile(r"^\d{4}\s\d{4}\s\d{4}$")


def extract_aadhar_no(text: str) -> str | None:
    # Pull the number straight from the OCR text instead of trusting an LLM
    # to retype a 12-digit string - it's printed on its own line, twice, and
    # is the one field a token-predicting model has no business rewriting.
    candidates = []
    for line in text.splitlines():
        line = line.strip()
        if "VID" in line.upper():
            continue
        if AADHAR_NO_LINE.match(line):
            candidates.append(line.replace(" ", ""))

    if not candidates:
        return None

    return Counter(candidates).most_common(1)[0][0]


NAME_LINE = re.compile(r"[A-Za-z .]+")
DOB_LABEL = re.compile(r"\bDOB\b|date of birth", re.IGNORECASE)
DOB_VALUE = re.compile(r"\bDOB\b\s*[:\-]?\s*(\d{2})[/\-](\d{2})[/\-](\d{4})", re.IGNORECASE)
GENDER_VALUE = re.compile(r"\b(Male|Female|Transgender)\b", re.IGNORECASE)


def extract_dob(text: str) -> str | None:
    match = DOB_VALUE.search(text)
    if not match:
        return None
    day, month, year = match.groups()
    return f"{day}-{month}-{year}"


def extract_gender(text: str) -> str | None:
    match = GENDER_VALUE.search(text)
    return match.group(1).capitalize() if match else None


def extract_name(text: str) -> str | None:
    # The card's own name sits directly above the DOB line. The address
    # block further down (D/O: <father>, S/O:, C/O:, ...) is what the LLM
    # keeps confusing for the cardholder's name, so stop looking once we
    # hit DOB and never let it see that block at all.
    lines = [line.strip() for line in text.splitlines()]

    dob_index = next((i for i, line in enumerate(lines) if DOB_LABEL.search(line)), None)
    if dob_index is None:
        return None

    for line in reversed(lines[:dob_index]):
        if not line or "government" in line.lower() or "india" in line.lower():
            continue
        if NAME_LINE.fullmatch(line):
            return line

    return None


AADHAR_MARKERS = re.compile(r"aadhaar|unique identification authority|\buidai\b", re.IGNORECASE)
TWELFTH_MARKERS = re.compile(
    r"class[\s\-]*xii|senior secondary|senior school certificate|"
    r"higher secondary certificate|\b10\s*\+\s*2\b|\bintermediate\b",
    re.IGNORECASE,
)
TENTH_MARKERS = re.compile(
    r"\bclass[\s\-]*x\b|matriculation|\bssc\b|secondary school (certificate|examination)|\bhigh school\b",
    re.IGNORECASE,
)


def classify_document_text(text: str) -> str | None:
    # Order matters: check the more specific/exclusive markers first so a 12th
    # certificate's "... SCHOOL ... EXAMINATION" wording can't fall through to 10th.
    if AADHAR_MARKERS.search(text):
        return "aadhar"
    if TWELFTH_MARKERS.search(text):
        return "12th"
    if TENTH_MARKERS.search(text):
        return "10th"
    return None


def classify_document(url: str, host: str) -> str | None:
    image_b64 = load_image_b64(url, MAX_IMAGE_DIM)
    text = run_ocr(host, TEXT_PROMPT, image_b64)
    return classify_document_text(text)


def write_excel(rows: list[dict], path: str) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Aadhar"
    sheet.append(["Index", "Name", "Aadhar No", "DOB", "Gender", "OCR Text"])

    for row in rows:
        sheet.append([
            row["Index"],
            row.get("Name"),
            row.get("Aadhar No"),
            row.get("DOB"),
            row.get("Gender"),
            row.get("OCR Text"),
        ])

    workbook.save(path)


# ----------------------------
# Main
# ----------------------------
def parse_indices(arg: str) -> list[str]:
    if "-" in arg:
        start, end = arg.split("-", 1)
        return [str(i) for i in range(int(start), int(end) + 1)]
    return [arg]


def main():
    print("Finding Ollama server...")
    host = resolve_ollama_host()

    print(f"Connected to {host}")

    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    indices = parse_indices(arg)

    with open(JSON_DATA_PATH) as f:
        data = json.load(f)

    results = []

    for index in indices:
        record = data.get(index)
        if record is None:
            print(f"\nSkipping index {index}: not found in {JSON_DATA_PATH}")
            continue

        print(f"\n#################### RECORD {index} ####################")

        url = record[AADHAR_FIELD]

        if not isinstance(url, str) or not url.strip():
            print(f"\nSkipping index {index}: no {AADHAR_FIELD} uploaded")
            continue

        print(f"\nLoading {AADHAR_FIELD}...")
        image_b64 = load_image_b64(url, MAX_IMAGE_DIM)

        print("Running OCR (text)...")
        aadhar_text = run_ocr(host, TEXT_PROMPT, image_b64)

        print(f"\n========== {AADHAR_FIELD} TEXT OCR OUTPUT ==========\n")
        print(aadhar_text)

        results.append({
            "Index": index,
            "Name": extract_name(aadhar_text),
            "Aadhar No": extract_aadhar_no(aadhar_text),
            "DOB": extract_dob(aadhar_text),
            "Gender": extract_gender(aadhar_text),
            "OCR Text": aadhar_text,
        })

    write_excel(results, EXCEL_OUTPUT_PATH)
    print(f"\nSaved {len(results)} record(s) to {EXCEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()