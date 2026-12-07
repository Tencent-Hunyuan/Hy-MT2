# -*- coding: utf-8 -*-
"""
Rule-based validators: glossary, layout preservation, structured data, and code snippet matching.

These are deterministic rule checks that do not require an LLM.
"""

import io
import csv
import json
import re
import logging
from html.parser import HTMLParser

log = logging.getLogger(__name__)


# ============================================================
# Glossary Validation
# ============================================================

def validate_glossary(model_response: str, term_dict_str: str, ground_truth: str = "") -> dict:
    """
    Glossary rule check: verifies that model_response contains the correct target terms
    from term_dict. For multi-candidate scenarios, cross-validates with ground_truth.
    """
    result = {"valid": True, "errors": [], "matched": 0, "total": 0}

    if not term_dict_str:
        result["valid"] = False
        result["errors"].append("term_dict is empty, cannot perform rule check")
        return result
    if not model_response:
        result["valid"] = False
        result["errors"].append("model_response is empty")
        return result

    try:
        term_dict = json.loads(term_dict_str) if isinstance(term_dict_str, str) else term_dict_str
    except (json.JSONDecodeError, TypeError):
        result["valid"] = False
        result["errors"].append(f"term_dict parse failed: {str(term_dict_str)[:100]}")
        return result

    if not isinstance(term_dict, dict) or not term_dict:
        result["valid"] = False
        result["errors"].append("term_dict is empty or has invalid format")
        return result

    for src_term, tgt_terms in term_dict.items():
        if not isinstance(tgt_terms, list):
            tgt_terms = [tgt_terms]
        result["total"] += 1
        model_hits = [tgt for tgt in tgt_terms if tgt and tgt in model_response]

        if not model_hits:
            result["valid"] = False
            result["errors"].append(f"Term not matched: {src_term} -> {tgt_terms}")
            continue

        if len(tgt_terms) > 1 and ground_truth:
            gt_hits = [tgt for tgt in tgt_terms if tgt and tgt in ground_truth]
            correct_hit = any(tgt in gt_hits for tgt in model_hits)
            if correct_hit:
                result["matched"] += 1
            else:
                result["valid"] = False
                result["errors"].append(
                    f"Wrong term choice: {src_term} -> model used {model_hits}, "
                    f"but correct term in ground_truth is {gt_hits}"
                )
        else:
            result["matched"] += 1

    return result


# ============================================================
# Layout Preservation Validation
# ============================================================

def validate_layout(model_response: str, meta_data: dict, origin_text: str) -> dict:
    """Layout preservation check: verifies chunk count consistency after delimiter splitting."""
    primary_delimiter = meta_data.get("primary_delimiter", "")
    source_chunks = meta_data.get("source_chunks", [])
    result = {"valid": False, "errors": []}

    if not primary_delimiter:
        result["errors"].append("primary_delimiter is empty")
        return result
    if not origin_text:
        result["errors"].append("origin_text is empty")
        return result
    if not model_response:
        result["errors"].append("model_response is empty")
        return result

    origin_chunks = origin_text.split(primary_delimiter)
    output_chunks = model_response.split(primary_delimiter)
    if len(origin_chunks) == len(output_chunks) == len(source_chunks):
        result["valid"] = True
    else:
        result["errors"].append(
            f"Chunk count mismatch: origin={len(origin_chunks)}, "
            f"response={len(output_chunks)}, source_chunks={len(source_chunks)}"
        )
    return result


# ============================================================
# Structured Data Validation
# ============================================================

class HTMLTagExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(("start", tag, sorted([k for k, v in attrs])))

    def handle_endtag(self, tag):
        self.tags.append(("end", tag, []))

    def error(self, message):
        pass


def _validate_json_struct(origin_text, output_text):
    errors = []
    try:
        oj = json.loads(origin_text)
    except Exception:
        errors.append("Origin JSON parse failed")
        oj = None
    try:
        mj = json.loads(output_text)
    except Exception:
        errors.append("Output JSON parse failed")
        mj = None
    if oj is not None and mj is not None:
        errors.extend(_check_json_keys(oj, mj, "$"))
    return len(errors) == 0, errors


def _check_json_keys(origin, output, path="$"):
    errors = []
    if type(origin) != type(output):
        return [f"Type mismatch @ {path}"]
    if isinstance(origin, dict):
        ok, ek = set(origin.keys()), set(output.keys())
        if ok != ek:
            if ok - ek:
                errors.append(f"Missing keys @ {path}: {ok - ek}")
            if ek - ok:
                errors.append(f"Extra keys @ {path}: {ek - ok}")
        for k in ok & ek:
            errors.extend(_check_json_keys(origin[k], output[k], f"{path}.{k}"))
    elif isinstance(origin, list):
        if len(origin) != len(output):
            errors.append(f"Array length mismatch @ {path}")
        for i in range(min(len(origin), len(output))):
            errors.extend(_check_json_keys(origin[i], output[i], f"{path}[{i}]"))
    return errors


def _validate_html_struct(origin_text, output_text):
    errors = []
    op = HTMLTagExtractor()
    try:
        op.feed(origin_text)
    except Exception:
        errors.append("Origin HTML parse failed")
    mp = HTMLTagExtractor()
    try:
        mp.feed(output_text)
    except Exception:
        errors.append("Output HTML parse failed")
    if not errors:
        if len(op.tags) != len(mp.tags):
            errors.append("Tag count mismatch")
        else:
            for i, (ot, mt) in enumerate(zip(op.tags, mp.tags)):
                if ot[0] != mt[0] or ot[1] != mt[1]:
                    errors.append(f"Tag #{i+1} mismatch")
    return len(errors) == 0, errors


def _validate_csv_struct(origin_text, output_text):
    errors = []
    try:
        or_ = list(csv.reader(io.StringIO(origin_text)))
    except Exception:
        errors.append("Origin CSV parse failed")
        or_ = None
    try:
        mr_ = list(csv.reader(io.StringIO(output_text)))
    except Exception:
        errors.append("Output CSV parse failed")
        mr_ = None
    if or_ is not None and mr_ is not None:
        if len(or_) != len(mr_):
            errors.append("Row count mismatch")
        else:
            for i, (a, b) in enumerate(zip(or_, mr_)):
                if len(a) != len(b):
                    errors.append(f"Column count mismatch at row {i+1}")
    return len(errors) == 0, errors


_MD_SEPARATOR_RE = re.compile(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$")
_MD_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")


def _split_md_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip() for c in _MD_CELL_SPLIT_RE.split(line)]


def _md_block_type(line):
    """Classify one non-table Markdown line by its structural marker."""
    m = re.match(r"^(#{1,6})\s", line)
    if m:
        return f"h{len(m.group(1))}"
    if line.startswith(">"):
        return "blockquote"
    if line.startswith("```") or line.startswith("~~~"):
        return "fence"
    if re.match(r"^([-*_])(\s*\1){2,}$", line):
        return "hr"
    if re.match(r"^[-*+]\s", line):
        return "ul"
    if re.match(r"^\d+[.)]\s", line):
        return "ol"
    return None


_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]*)[^)]*\)")
_MD_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_BOLD_RE = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_MD_LIST_MARKER_RE = re.compile(r"^\s*[-*+]\s", re.MULTILINE)


def _md_inline_skeleton(text):
    """Count inline Markdown elements; link/image targets must be kept verbatim."""
    links = sorted(_MD_LINK_RE.findall(text))
    text = _MD_LINK_RE.sub(" ", text)
    code = len(_MD_CODE_RE.findall(text))
    text = _MD_CODE_RE.sub(" ", text)
    bold = len(_MD_BOLD_RE.findall(text))
    text = _MD_BOLD_RE.sub(" ", text)
    # Remaining single asterisks (outside list markers) delimit *italic* spans.
    italic = _MD_LIST_MARKER_RE.sub(" ", text).count("*") // 2
    return {"links": links, "inline_code": code, "bold": bold, "italic": italic}


def _parse_markdown(text):
    """
    Split Markdown text into its structural skeleton.

    Tables may appear anywhere in the text (e.g. between paragraphs), so every
    header row followed by a separator row starts a table. Other lines are
    reduced to their block marker (heading level, list, quote, ...); plain
    paragraph lines are ignored because their wording is what gets translated.

    Returns (tables, blocks) where tables is a list of (header, rows) and
    blocks is the ordered list of block markers, with "table" for each table.
    """
    lines = [l.strip() for l in text.strip().split("\n")]
    tables, blocks = [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            "|" in line
            and i + 1 < len(lines)
            and "|" in lines[i + 1]
            and _MD_SEPARATOR_RE.match(lines[i + 1])
        ):
            header = _split_md_row(line)
            rows = []
            i += 2
            while i < len(lines) and lines[i] and "|" in lines[i]:
                rows.append(_split_md_row(lines[i]))
                i += 1
            tables.append((header, rows))
            blocks.append("table")
            continue
        if line:
            block = _md_block_type(line)
            if block:
                blocks.append(block)
        i += 1
    return tables, blocks


def _validate_markdown_struct(origin_text, output_text):
    errors = []
    otables, oblocks = _parse_markdown(origin_text)
    mtables, mblocks = _parse_markdown(output_text)
    if len(otables) != len(mtables):
        errors.append(f"Table count mismatch: origin={len(otables)}, output={len(mtables)}")
    for t, ((oh, orows), (mh, mrows)) in enumerate(zip(otables, mtables), start=1):
        if len(oh) != len(mh):
            errors.append(f"Table {t}: header column count mismatch")
        if len(orows) != len(mrows):
            errors.append(f"Table {t}: data row count mismatch")
        for r, (orow, mrow) in enumerate(zip(orows, mrows), start=1):
            if len(orow) != len(mrow):
                errors.append(f"Table {t}: column count mismatch at data row {r}")
    if oblocks != mblocks:
        errors.append(f"Block structure mismatch: origin={oblocks}, output={mblocks}")
    oinline, minline = _md_inline_skeleton(origin_text), _md_inline_skeleton(output_text)
    for key in oinline:
        if oinline[key] != minline[key]:
            errors.append(f"Inline {key} mismatch: origin={oinline[key]}, output={minline[key]}")
    return len(errors) == 0, errors


STRUCT_VALIDATORS = {
    "JSON": _validate_json_struct, "json": _validate_json_struct,
    "HTML片段": _validate_html_struct, "HTML": _validate_html_struct, "html": _validate_html_struct,
    "CSV": _validate_csv_struct, "csv": _validate_csv_struct,
    "Markdown表格": _validate_markdown_struct, "Markdown": _validate_markdown_struct,
    "markdown": _validate_markdown_struct,
}


def validate_structured(origin_text: str, model_response: str, data_format: str) -> dict:
    """Structured data validation: checks if translation preserves the original data structure."""
    result = {"valid": False, "errors": []}
    if not origin_text or not model_response:
        result["errors"].append("origin_text or model_response is empty")
        return result
    validator = STRUCT_VALIDATORS.get(data_format)
    if not validator:
        result["errors"].append(f"Unknown data_format: {data_format}")
        return result
    valid, errors = validator(origin_text, model_response)
    result["valid"] = valid
    result["errors"] = errors
    return result


# ============================================================
# Code Snippet Matching
# ============================================================

def validate_code_assets(model_response: str, extracted_assets: list) -> dict:
    """Code/tag preservation check: verifies model_response contains all extracted_assets."""
    result = {"valid": True, "errors": [], "matched": 0, "total": len(extracted_assets)}
    if not extracted_assets:
        return result
    if not model_response:
        result["valid"] = False
        result["errors"].append("model_response is empty")
        return result
    for asset in extracted_assets:
        if asset in model_response:
            result["matched"] += 1
        else:
            result["valid"] = False
            result["errors"].append(f"Not matched: {asset}")
    return result
