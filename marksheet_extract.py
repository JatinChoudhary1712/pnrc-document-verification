import html
import re
from html.parser import HTMLParser

from main import extract_aadhar_no, extract_dob, extract_gender, extract_name as extract_name_from_text

SUBJECT_COLS = ("Subject 1", "Subject 2", "Subject 3", "Subject 4", "Subject 5")

BOARD_NAMES = [
    (re.compile(r"central board of secondary education", re.IGNORECASE), "Central Board of Secondary Education"),
    (re.compile(r"punjab school education board", re.IGNORECASE), "Punjab School Education Board"),
]

SCIENCE_SUBJECTS = {"physics", "chemistry", "biology", "mathematics", "computer science"}
COMMERCE_SUBJECTS = {"accountancy", "business studies", "economics"}

NAME_AFTER_COLON = re.compile(r":\s*([A-Z][A-Z .]{1,40}?)\s*/")
NAME_AFTER_CERTIFY = re.compile(r"certify that\s+([A-Z][A-Z .]{1,40})")
FATHER_LABEL = re.compile(r"father'?s?\s*(?:/\s*guardian'?s?\s*)?name", re.IGNORECASE)
FATHER_INLINE_VALUE = re.compile(r"name\s+([A-Z][A-Z .]{1,40})\s*$", re.IGNORECASE)
CONTINUATION_VALUE = re.compile(r"^:?\s*([A-Z][A-Z .]{1,40}?)\s*/")
ROLL_NO = re.compile(r"roll no[^0-9]{0,20}?([0-9]{5,})", re.IGNORECASE)
# Require the colon: plain "address" also shows up in unrelated Aadhaar
# boilerplate ("identity and address should be updated..."), which has no
# colon right after the word and would otherwise false-match.
ADDRESS_LABEL = re.compile(r"address\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
# GLM-OCR sometimes re-emits the whole address a second time in the same
# block (interleaved with a print date) - stop at the first repeat/footer.
ADDRESS_STOP = re.compile(r"address\s*:|details\s+as\s+on\s*:", re.IGNORECASE)
YEAR = re.compile(r"\b(20\d{2})\b")
EXCLUDED_SUBJECT_PREFIX = re.compile(r"^\s*[*#$]")
EXCLUDED_SUBJECT_NAME = re.compile(r"grand\s*total|result\s*:", re.IGNORECASE)


# ----------------------------
# HTML table parsing (stdlib only, rowspan/colspan aware)
# ----------------------------
class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.grid: dict[tuple[int, int], str] = {}
        self.row = -1
        self.col = 0
        self.in_cell = False
        self.buf: list[str] = []
        self.rowspan = 1
        self.colspan = 1

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self.row += 1
            self.col = 0
        elif tag in ("td", "th"):
            self.in_cell = True
            self.buf = []
            self.rowspan = int(attrs.get("rowspan") or 1)
            self.colspan = int(attrs.get("colspan") or 1)
            while (self.row, self.col) in self.grid:
                self.col += 1
        elif tag == "br" and self.in_cell:
            self.buf.append(" ")

    def handle_data(self, data):
        if self.in_cell:
            self.buf.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            text = re.sub(r"\s+", " ", html.unescape("".join(self.buf))).strip()
            for r in range(self.rowspan):
                for c in range(self.colspan):
                    self.grid[(self.row + r, self.col + c)] = text
            self.col += self.colspan
            self.in_cell = False

    def rows(self) -> list[list[str]]:
        if not self.grid:
            return []
        n_rows = max(r for r, _ in self.grid) + 1
        n_cols = max(c for _, c in self.grid) + 1
        return [[self.grid.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]


def parse_tables(fragment: str) -> list[list[list[str]]]:
    """A block's `content` can concatenate several <table> tags (sometimes duplicated,
    sometimes truncated mid-row by the OCR token limit, dropping the closing </table>) -
    split on each opening <table> and feed the remainder as-is; HTMLParser doesn't need
    a closing tag to have processed everything that came before the cut."""
    starts = [m.start() for m in re.finditer(r"<table[^>]*>", fragment)]
    tables = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(fragment)
        parser = _TableParser()
        parser.feed(fragment[start:end])
        rows = parser.rows()
        if rows:
            tables.append(rows)
    return tables


# ----------------------------
# Label/value fields
# ----------------------------
def extract_board(blocks) -> str | None:
    for block in blocks:
        for pattern, name in BOARD_NAMES:
            if pattern.search(block["content"]):
                return name
    return None


def extract_name(blocks) -> str | None:
    for i, block in enumerate(blocks):
        content = block["content"]
        if "certif" not in content.lower():
            continue
        match = NAME_AFTER_COLON.search(content) or NAME_AFTER_CERTIFY.search(content)
        if match:
            return match.group(1).strip()

        # "Certified that" often comes back with the name OCR'd as its own
        # following block instead of inline, with or without a leading colon.
        if i + 1 < len(blocks):
            match = CONTINUATION_VALUE.match(blocks[i + 1]["content"])
            if match:
                return match.group(1).strip()
    return None


def extract_father_name(blocks) -> str | None:
    for i, block in enumerate(blocks):
        if not FATHER_LABEL.search(block["content"]):
            continue

        content = block["content"]
        match = NAME_AFTER_COLON.search(content) or FATHER_INLINE_VALUE.search(content.splitlines()[0])
        if match:
            return match.group(1).strip()

        # The label crop sometimes comes back reasoning-garbled with no value, and
        # layout detection doesn't always order the value crop after its label -
        # check both neighbours for a bare "NAME /" continuation fragment. Anchored
        # at the start so it can't match mid-sentence inside an unrelated block, and
        # require a space (father's names here are always 2+ words) so it can't
        # false-match a short alphanumeric code like a Regn No value ("BS/21/...").
        for j in (i - 1, i + 1):
            if 0 <= j < len(blocks):
                match = CONTINUATION_VALUE.match(blocks[j]["content"])
                if match and " " in match.group(1).strip():
                    return match.group(1).strip()
    return None


def extract_roll_no(blocks) -> str | None:
    for i, block in enumerate(blocks):
        if "roll no" not in block["content"].lower():
            continue
        match = ROLL_NO.search(block["content"])
        if match:
            return match.group(1)

        # As with father's name, the value can land in a neighbouring crop, either
        # side, as a bare digit string with no "roll no" text of its own.
        for j in (i - 1, i + 1):
            if 0 <= j < len(blocks):
                match = re.match(r"^:?\s*([0-9]{5,})\s*$", blocks[j]["content"].strip())
                if match:
                    return match.group(1)
    return None


def extract_address(blocks) -> str | None:
    # Aadhaar cards that include an address print "Address:" either with the
    # value inline in the same block, or as its own label with the multi-line
    # address text as the very next block - handle both.
    for i, block in enumerate(blocks):
        match = ADDRESS_LABEL.search(block["content"])
        if not match:
            continue

        raw = match.group(1)
        stop = ADDRESS_STOP.search(raw)
        value = re.sub(r"\s+", " ", raw[: stop.start()] if stop else raw).strip(" -")

        if not value and i + 1 < len(blocks):
            value = re.sub(r"\s+", " ", blocks[i + 1]["content"]).strip(" -")
        if value:
            return value
    return None


def extract_year(blocks) -> int | None:
    for block in blocks:
        content = block["content"]
        if "examination" not in content.lower():
            continue
        match = YEAR.search(content)
        if match:
            return int(match.group(1))
    return None


# ----------------------------
# Subject marks table
# ----------------------------
# Marksheets mix Devanagari/Gurmukhi/Bengali labels with an English one glued on with
# no separator (e.g. "विषय SUBJECT"); stripping non-ASCII-letters and
# comparing the residue is a script-agnostic way to recognise the English header word.
def _normalize(text: str) -> str:
    return re.sub(r"[^A-Za-z]", "", text).upper()


HEADER_WORDS = ("SUBJECT", "THEORY", "TOTAL", "MARKS", "OBTAINED", "GRADE", "PRACTICAL", "IA", "PR", "WORDS", "CODE", "SRNO")


def _header_rows(rows: list[list[str]]) -> int:
    count = 0
    for row in rows:
        cells = [_normalize(cell) for cell in row if cell.strip()]
        if cells and all(any(word in cell for word in HEADER_WORDS) for cell in cells):
            count += 1
        else:
            break
    return count or 1


def _find_columns(rows: list[list[str]], header_rows: int) -> tuple[int, int, int] | None:
    """Return (subject_col, obtained_col, total_col). Rowspan-only columns (e.g. SUBJECT,
    GRADE) carry the same label into every header row, but colspan sub-groups (THEORY /
    Marks Obtained / Total Marks) only get their specific label in the deepest header row -
    so column identity is read off the last header row alone."""
    header = [_normalize(cell) for cell in rows[header_rows - 1]]

    subject_col = next((c for c, h in enumerate(header) if "SUBJECT" in h), None)
    if subject_col is None:
        return None

    total_marks_cols = [c for c, h in enumerate(header) if "TOTALMARKS" in h or h == "OUTOF"]
    obtained_cols = [c for c, h in enumerate(header) if "MARKSOBTAINED" in h]
    if total_marks_cols and obtained_cols:
        return subject_col, obtained_cols[-1], total_marks_cols[-1]

    # CBSE-style: single "TOTAL" column holding obtained marks, denominator implied (100)
    total_cols = [c for c, h in enumerate(header) if h == "TOTAL"]
    if total_cols:
        return subject_col, total_cols[-1], -1  # -1 marks "assume 100"

    return None


def extract_subjects(blocks) -> list[dict]:
    for block in blocks:
        if block["label"] != "table":
            continue
        for rows in parse_tables(block["content"]):
            if len(rows) < 2:
                continue
            header_rows = _header_rows(rows)
            columns = _find_columns(rows, header_rows)
            if columns is None:
                continue
            subject_col, obtained_col, total_col = columns

            subjects = []
            for row in rows[header_rows:]:
                name = row[subject_col].strip()
                if not name or EXCLUDED_SUBJECT_PREFIX.match(name) or EXCLUDED_SUBJECT_NAME.search(name):
                    continue
                obtained = row[obtained_col].strip()
                total = "100" if total_col == -1 else row[total_col].strip()
                if not obtained.isdigit() or not total.isdigit():
                    continue
                subjects.append({"name": name, "obtained": int(obtained), "total": int(total)})
            if subjects:
                return subjects
    return []


def infer_stream(subjects: list[dict]) -> str | None:
    names = {s["name"].lower() for s in subjects}
    has_science = bool(names & SCIENCE_SUBJECTS)
    has_math = "mathematics" in names
    has_bio = "biology" in names
    has_commerce = bool(names & COMMERCE_SUBJECTS)

    if has_science and has_math and has_bio:
        return "Science (PCM & PCB)"
    if has_science and has_math:
        return "Science (PCM)"
    if has_science and has_bio:
        return "Science (PCB)"
    if has_commerce:
        return "Commerce"
    if names:
        return "Arts"
    return None


# ----------------------------
# Top-level extraction
# ----------------------------
def blocks_text(blocks) -> str:
    return "\n".join(block["content"] for block in blocks)


def extract_fields(document: dict) -> dict:
    blocks = document["blocks"]
    full_text = blocks_text(blocks)
    subjects = extract_subjects(blocks)[: len(SUBJECT_COLS)]
    obtained_sum = sum(s["obtained"] for s in subjects)
    total_sum = sum(s["total"] for s in subjects)

    fields = {
        "Name": extract_name(blocks) or extract_name_from_text(full_text),
        "Father Name": extract_father_name(blocks),
        "Aadhar No": extract_aadhar_no(full_text),
        "DOB": extract_dob(full_text),
        "Gender": extract_gender(full_text),
        "Address": extract_address(blocks),
        "12th Board": extract_board(blocks),
        "Stream": infer_stream(subjects),
        "12th Obt Marks": obtained_sum or None,
        "12th Total Marks": total_sum or None,
        "12th Percentage": round(obtained_sum / total_sum * 100, 2) if total_sum else None,
        "12th Roll No": extract_roll_no(blocks),
        "Year of Pass": extract_year(blocks),
    }

    for i, col in enumerate(SUBJECT_COLS):
        subject = subjects[i] if i < len(subjects) else None
        fields[f"{col} Name"] = subject["name"] if subject else None
        fields[f"{col} Obt Marks"] = subject["obtained"] if subject else None
        fields[f"{col} Total Marks"] = subject["total"] if subject else None

    return fields
