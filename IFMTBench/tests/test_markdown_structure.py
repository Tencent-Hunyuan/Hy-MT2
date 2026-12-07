# -*- coding: utf-8 -*-
"""Regression tests for the Markdown structured-data validator."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.rule_validators import validate_structured  # noqa: E402

TABLE_IN_PROSE = (
    "表1：样本参数\n\n"
    "| 样本 | 浓度 | 结构 |\n"
    "| :--- | :--- | :--- |\n"
    "| Qx-01 | 耗尽态 | 嵌套 |\n"
    "| Qx-02 | 饱和相 | 狄拉克锥 |\n\n"
    "本研究揭示了边界效应。"
)
TABLE_IN_PROSE_EN = (
    "Table 1: Sample parameters\n\n"
    "| Sample | Concentration | Structure |\n"
    "| :--- | :--- | :--- |\n"
    "| Qx-01 | Depleted | Nested |\n"
    "| Qx-02 | Saturated | Dirac cone |\n\n"
    "This study reveals the boundary effect."
)

RICH_MD = (
    "### 제3조 (정보 보호)\n"
    "> 본 **계약서**에 의거하여, 수탁자는 *핵심 자산*을 복제할 수 없다.\n"
    "* 단, **적법한 명령**에 따른 경우는 면책된다.\n"
    "* 자세한 내용은 [부록](#appendix)을 참조한다."
)
RICH_MD_ZH = (
    "### 第三条（信息保护）\n"
    "> 依本**合同**之规定，承揽方不得复制*关键商业法益*。\n"
    "* 惟因**合法强制令**之情形可予免责。\n"
    "* 详见[附录](#appendix)。"
)


def _md_ok(origin, output, fmt="Markdown"):
    return validate_structured(origin, output, fmt)["valid"]


def test_table_embedded_in_prose_is_accepted():
    assert _md_ok(TABLE_IN_PROSE, TABLE_IN_PROSE_EN, "Markdown表格")


def test_non_table_markdown_is_accepted():
    assert _md_ok(RICH_MD, RICH_MD_ZH)


def test_dropping_all_data_rows_is_rejected():
    origin = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    output = "| A | B |\n|---|---|"
    assert not _md_ok(origin, output, "Markdown表格")


def test_dropping_a_cell_in_a_data_row_is_rejected():
    origin = "| a | b |\n|---|---|\n| 1 | 2 |"
    output = "| A | B |\n|---|---|\n| 1 |"
    assert not _md_ok(origin, output, "Markdown表格")


@pytest.mark.parametrize(
    "broken",
    [
        RICH_MD_ZH.replace("### ", ""),                 # heading lost
        RICH_MD_ZH.replace("> ", ""),                   # blockquote lost
        RICH_MD_ZH.replace("**合同**", "合同"),          # bold lost
        RICH_MD_ZH.replace("(#appendix)", "(#fulu)"),   # link target changed
        RICH_MD_ZH.replace("\n* 详见", " 详见"),         # list item merged away
    ],
)
def test_broken_markdown_structure_is_rejected(broken):
    assert not _md_ok(RICH_MD, broken)


def test_reference_translations_pass_markdown_check():
    """Every reference translation in the bundled test sets must pass its own structure gate."""
    failures, checked = [], 0
    for name in ("test_single_constraint.jsonl", "test_multi_constraint.jsonl"):
        with open(os.path.join(ROOT, "data", name), encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                fmt = item.get("data_format") or item.get("meta_data", {}).get("data_format")
                if fmt not in ("Markdown", "Markdown表格", "markdown"):
                    continue
                checked += 1
                result = validate_structured(item["origin_text"], item["output"], fmt)
                if not result["valid"]:
                    failures.append((item["md5"], fmt, result["errors"][:2]))
    assert checked > 0
    assert not failures, f"{len(failures)}/{checked} reference translations rejected, e.g. {failures[:3]}"
