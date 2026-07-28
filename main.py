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
STRUCTURE_MODEL = "llama3.2:3b"
JSON_DATA_PATH = "json_data"
AADHAR_FIELD = "Aadhar Card Document"
EXCEL_OUTPUT_PATH = "aadhar_extract.xlsx"
MAX_IMAGE_DIM = 4096
MAX_TOKENS = 8192

TEXT_PROMPT = "Text Recognition:"

STRUCTURE_PROMPT_TEMPLATE = """\
Below is raw OCR output extracted from an Aadhar Card. The OCR text may \
contain noise, garbled characters, or stray translated fragments - ignore \
anything that doesn't look like a real field value.

Using ONLY the information below, return a single valid JSON object with \
exactly these keys: Name, Aadhar No, Gender, DOB.

Rules:
- Aadhar No must be a 12-digit integer with no spaces or dashes.
- Name should be in English, exactly as printed on the card.
- Gender must be "Male" or "Female".
- DOB must be formatted as DD-MM-YYYY.
- Output ONLY the JSON object. No markdown fences, no commentary.

=== Aadhar Card OCR text ===
{aadhar_text}
"""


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
        "stream": False,
        "options": {
            "num_predict": 2048,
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
    )

    if not response.ok:
        print(f"\nOllama error {response.status_code}: {response.text}")
    response.raise_for_status()

    return response.json()["response"]


# ----------------------------
# Structuring
# ----------------------------
def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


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


def write_excel(rows: list[dict], path: str) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Aadhar"
    sheet.append(["Index", "Name", "Aadhar No", "Gender", "DOB"])

    for row in rows:
        sheet.append([
            row["Index"],
            row.get("Name"),
            row.get("Aadhar No"),
            row.get("Gender"),
            row.get("DOB"),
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

    raw_texts = {}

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

        raw_texts[index] = aadhar_text

    results = []

    for index, aadhar_text in raw_texts.items():
        print(f"\n#################### STRUCTURING RECORD {index} ####################")

        structure_prompt = STRUCTURE_PROMPT_TEMPLATE.format(aadhar_text=aadhar_text)

        print("\nStructuring extracted fields...")
        structured_response = run_ocr(
            host,
            structure_prompt,
            model=STRUCTURE_MODEL,
        )

        print("\n========== STRUCTURED JSON OUTPUT ==========\n")
        print(structured_response)

        try:
            parsed = extract_json(structured_response)
        except json.JSONDecodeError as e:
            print(f"\nFailed to parse structured JSON for record {index}: {e}")
            continue

        aadhar_no = extract_aadhar_no(aadhar_text)
        if aadhar_no is None:
            print(f"\nCould not regex-extract Aadhar No for record {index}, "
                  f"falling back to LLM value")
            aadhar_no = parsed.get("Aadhar No")

        name = extract_name(aadhar_text)
        if name is None:
            print(f"\nCould not regex-extract Name for record {index}, "
                  f"falling back to LLM value")
            name = parsed.get("Name")

        results.append({
            "Index": index,
            "Name": name,
            "Aadhar No": aadhar_no,
            "Gender": parsed.get("Gender"),
            "DOB": parsed.get("DOB"),
        })

    write_excel(results, EXCEL_OUTPUT_PATH)
    print(f"\nSaved {len(results)} record(s) to {EXCEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()