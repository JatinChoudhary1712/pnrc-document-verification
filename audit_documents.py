import json
import sys
from pathlib import Path

from tqdm import tqdm

from main import JSON_DATA_PATH, classify_document, parse_indices, resolve_ollama_host

EXPECTED = {
    "12th Document": "12th",
    "Aadhar Card Document": "aadhar",
}

MISMATCH_PATH = "document_audit_mismatches.json"


def main():
    args = sys.argv[1:] or ["0"]
    indices = [i for arg in args for i in parse_indices(arg)]

    print("Finding Ollama server...")
    host = resolve_ollama_host()

    with open(JSON_DATA_PATH) as f:
        data = json.load(f)

    mismatches = []
    for index in tqdm(indices, desc="students", unit="student"):
        record = data.get(index)
        if record is None:
            print(f"\nSkipping index {index}: not found in {JSON_DATA_PATH}")
            continue

        for field, expected in EXPECTED.items():
            url = record.get(field)
            if not isinstance(url, str) or not url.strip():
                continue

            got = classify_document(url, host)
            if got != expected:
                mismatch = {"Index": index, "Field": field, "Expected": expected, "Got": got, "URL": url}
                mismatches.append(mismatch)
                print(f"\nMISMATCH index={index} field={field!r} expected={expected!r} got={got!r}\n  {url}")

    print(f"\n{len(mismatches)} mismatch(es) out of {len(indices)} student(s) checked")
    if mismatches:
        Path(MISMATCH_PATH).write_text(json.dumps(mismatches, indent=2))
        print(f"Saved to {MISMATCH_PATH}")


if __name__ == "__main__":
    main()
