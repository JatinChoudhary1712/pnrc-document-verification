import base64
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import cv2
import openpyxl
import requests
from paddleocr import LayoutDetection
from tqdm import tqdm

from main import (
    JSON_DATA_PATH,
    MODEL,
    TABLE_PROMPT,
    TEXT_PROMPT,
    parse_indices,
    resolve_ollama_host,
    run_ocr,
)
from marksheet_extract import SUBJECT_COLS, blocks_text, extract_fields

OUTPUT_DIR = Path("output/layout")
CROP_DIR = OUTPUT_DIR / "crops"
EXCEL_OUTPUT_PATH = "student_extract.xlsx"

SCHEMA_COLUMNS = ["Index", "Status", "Name", "Father Name", "Aadhar No", "DOB", "Gender", "12th Board", "Stream"]
SCHEMA_COLUMNS += ["12th Obt Marks", "12th Total Marks", "12th Percentage"]
for col in SUBJECT_COLS:
    SCHEMA_COLUMNS += [f"{col} Name", f"{col} Obt Marks", f"{col} Total Marks"]
SCHEMA_COLUMNS += ["12th Roll No", "Year of Pass"]

AADHAR_KEYS = ("Name", "Aadhar No", "DOB", "Gender")
AADHAR_OUTPUT_KEYS = AADHAR_KEYS + ("Address",)
MARKSHEET_KEYS = (
    "Name",
    "Father Name",
    "12th Board",
    "Stream",
    "12th Obt Marks",
    "12th Total Marks",
    "12th Percentage",
    "12th Roll No",
    "Year of Pass",
) + tuple(
    key
    for col in SUBJECT_COLS
    for key in (f"{col} Name", f"{col} Obt Marks", f"{col} Total Marks")
)
INVALID_DOCUMENT = "not a valid document"
NULL_RATIO_THRESHOLD = 0.5

DOC_TYPE_INVALID = "not_a_valid_document"
DOC_TYPE_AADHAAR = "aadhaar_card"
DOC_TYPE_MARKSHEET = "marksheet"


def _is_missing(value) -> bool:
    return value is None or value == ""


def extraction_status(fields: dict, keys: tuple[str, ...]) -> str:
    if not keys:
        return "ok"
    missing = sum(1 for key in keys if _is_missing(fields.get(key)))
    if missing == len(keys) or missing / len(keys) > NULL_RATIO_THRESHOLD:
        return INVALID_DOCUMENT
    return "ok"


def _keys_for_record(record: dict) -> tuple[str, ...]:
    keys: list[str] = []
    marksheet_url = record.get("12th Document")
    if isinstance(marksheet_url, str) and marksheet_url.strip():
        keys.extend(MARKSHEET_KEYS)
    aadhar_url = record.get("Aadhar Card Document")
    if isinstance(aadhar_url, str) and aadhar_url.strip():
        for key in AADHAR_KEYS:
            if key not in keys:
                keys.append(key)
    return tuple(keys)


def download(url: str, dest_dir: Path) -> str:
    dest = dest_dir / Path(urlparse(url).path).name
    dest.write_bytes(requests.get(url, timeout=30).content)
    return str(dest)


def process_regions(result, stem: str, host: str):
    """Generator: yields {"stage": "ocr", ...} progress, then a final
    {"stage": "regions_done", "document": {...}}."""
    image = result["input_img"]
    page = result["page_index"] or 0
    boxes = result["boxes"]
    total = len(boxes)
    blocks = []

    for i, box in enumerate(tqdm(boxes, desc=f"{stem} p{page}", unit="region")):
        label = box["label"]
        x1, y1, x2, y2 = (int(v) for v in box["coordinate"])
        crop = image[y1:y2, x1:x2]
        cv2.imwrite(str(CROP_DIR / f"{stem}_p{page}_{i}_{label}.jpg"), crop)

        crop_b64 = base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode()
        prompt = TABLE_PROMPT if label == "table" else TEXT_PROMPT
        content = run_ocr(host, prompt, crop_b64, model=MODEL)
        blocks.append({"label": label, "content": content})
        yield {"stage": "ocr", "page": page, "current": i + 1, "total": total, "label": label}

    document = {"input_path": result["input_path"], "page_index": page, "blocks": blocks}
    yield {"stage": "regions_done", "document": document}


def process_document(local_path: str, model, host: str):
    """Generator: yields progress events, then a final
    {"stage": "document_done", "fields": {...}, "document": {...}}."""
    stem = Path(local_path).stem

    fields = {}
    page0_document = {}
    for result in model.predict(input=local_path, batch_size=1):
        result.save_to_img(save_path=str(OUTPUT_DIR))
        result.save_to_json(save_path=str(OUTPUT_DIR))

        page = result["page_index"] or 0
        yield {"stage": "layout", "page": page, "regions": len(result["boxes"])}

        document = None
        for event in process_regions(result, stem, host):
            if event["stage"] == "regions_done":
                document = event["document"]
            else:
                yield event

        document["fields"] = extract_fields(document)
        doc_path = OUTPUT_DIR / f"{stem}_p{document['page_index']}_document.json"
        doc_path.write_text(json.dumps(document, indent=2, ensure_ascii=False))

        # Multi-page PDFs (e.g. Aadhaar front + back) split fields across
        # pages - merge them instead of keeping only page 0's, which used to
        # silently drop anything (like Address) that only the back page has.
        if not fields:
            fields = dict(document["fields"])
        else:
            for key, value in document["fields"].items():
                if not fields.get(key) and value:
                    fields[key] = value

        if document["page_index"] == 0:
            page0_document = document

    yield {"stage": "document_done", "fields": fields, "document": page0_document}


def last_event(events) -> dict:
    """Drain a progress-yielding generator, returning only its final event."""
    event = None
    for event in events:
        pass
    return event


def process_upload(local_path: str, model, host: str):
    """Generator: yields progress events, then a final
    {"stage": "complete", "result": {...}}."""
    # Classifying off a single full-page OCR pass (before layout detection)
    # isn't reliable on this model - it garbles/drops header text on busy
    # images (see Aadhaar's "Government of India" banner). Classify off the
    # per-region extraction instead, which is what actually reads reliably.
    fields = None
    for event in process_document(local_path, model, host):
        if event["stage"] == "document_done":
            fields = event["fields"]
        else:
            yield event

    if extraction_status(fields, AADHAR_KEYS) == "ok":
        result = {"doc_type": DOC_TYPE_AADHAAR} | {key: fields.get(key) for key in AADHAR_OUTPUT_KEYS}
    elif extraction_status(fields, MARKSHEET_KEYS) == "ok":
        result = {"doc_type": DOC_TYPE_MARKSHEET} | {key: fields.get(key) for key in MARKSHEET_KEYS}
    else:
        result = {"doc_type": DOC_TYPE_INVALID}

    yield {"stage": "complete", "result": result}


def process_record(index: str, record: dict, model, host: str) -> dict:
    row = {"Index": index}

    marksheet_url = record.get("12th Document")
    if isinstance(marksheet_url, str) and marksheet_url.strip():
        local_path = download(marksheet_url, OUTPUT_DIR)
        row.update(last_event(process_document(local_path, model, host))["fields"])

    aadhar_url = record.get("Aadhar Card Document")
    if isinstance(aadhar_url, str) and aadhar_url.strip():
        local_path = download(aadhar_url, OUTPUT_DIR)
        aadhar_fields = last_event(process_document(local_path, model, host))["fields"]
        row["Name"] = row.get("Name") or aadhar_fields["Name"]
        row["Aadhar No"] = aadhar_fields["Aadhar No"]
        row["DOB"] = aadhar_fields["DOB"]
        row["Gender"] = aadhar_fields["Gender"]

    row["Status"] = extraction_status(row, _keys_for_record(record))
    return row


def write_excel(rows: list[dict], path: str) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Students"
    sheet.append(SCHEMA_COLUMNS)

    for row in rows:
        sheet.append([row.get(col) for col in SCHEMA_COLUMNS])

    workbook.save(path)


def main():
    args = sys.argv[1:] or ["0"]
    indices = [i for arg in args for i in parse_indices(arg)]
    CROP_DIR.mkdir(parents=True, exist_ok=True)

    print("Finding Ollama server...")
    host = resolve_ollama_host()

    with open(JSON_DATA_PATH) as f:
        data = json.load(f)

    model = LayoutDetection(model_name="PP-DocLayoutV3", threshold=0.2)

    rows = []
    for index in tqdm(indices, desc="students", unit="student"):
        record = data.get(index)
        if record is None:
            print(f"\nSkipping index {index}: not found in {JSON_DATA_PATH}")
            continue

        row = process_record(index, record, model, host)
        rows.append(row)
        print(json.dumps(row, indent=2, ensure_ascii=False))

    write_excel(rows, EXCEL_OUTPUT_PATH)
    print(f"\nSaved {len(rows)} record(s) to {EXCEL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
