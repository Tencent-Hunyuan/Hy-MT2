# -*- coding: utf-8 -*-
"""Regression tests: unscored dimensions must never count as a pass."""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import eval.scoring as scoring  # noqa: E402

GLOSSARY = "机器翻译-术语表约束翻译"
STYLE = "机器翻译-风格指令遵循"
STRUCTURED = "机器翻译-结构化数据翻译"

ITEM = {
    "md5": "a1",
    "instruction_lang": "English",
    "class": [GLOSSARY, STYLE],
    "input": "Translate 'apple' formally. Glossary: apple -> Apfel",
    "output": "Apfel",
    "origin_text": "apple",
    "term_dict": '{"apple": "Apfel"}',
}


@pytest.fixture
def judge_calls(monkeypatch):
    calls = []

    def failed_judge(*args, **kwargs):
        # What llm_judge returns when the API call fails or the reply has no score.
        calls.append(args)
        return {"if_score": None}

    monkeypatch.setattr(scoring, "score_glossary_judge", failed_judge)
    monkeypatch.setattr(scoring, "score_style_background_judge", failed_judge)
    return calls


def test_failed_judge_does_not_make_wrong_answer_pass(judge_calls):
    entry = scoring.score_one_item(ITEM, "Banane")  # glossary term missing
    assert entry["final_score"] != 1.0
    assert entry["final_score"] is None
    assert set(entry["unscored_dimensions"]) == {GLOSSARY, STYLE}


def test_unscored_continuous_dimension_is_not_treated_as_full_marks(judge_calls):
    entry = scoring.score_one_item(ITEM, "Apfel")  # glossary passes by rule, style unscored
    assert entry["gate_score"] == 1.0
    assert entry["final_score"] is None
    assert entry["unscored_dimensions"] == [STYLE]


def test_failed_gate_still_scores_zero_with_unscored_dimensions(judge_calls):
    item = dict(ITEM, **{
        "class": [STRUCTURED, STYLE],
        "data_format": "JSON",
        "origin_text": '{"a": "apple"}',
    })
    entry = scoring.score_one_item(item, "not json")
    assert entry["final_score"] == 0.0


def test_compose_multi_scores_unscored_gate_is_not_a_pass():
    dims = [
        {"class": GLOSSARY, "score_type": "gate", "score": None},
        {"class": STYLE, "score_type": "continuous", "score": 0.8},
    ]
    assert scoring.compose_multi_scores(dims)["final_score"] is None


def test_skip_llm_makes_no_judge_calls(judge_calls):
    results = scoring.batch_score(
        [ITEM], {("a1", "English"): "Banane"}, workers=1, skip_llm=True
    )
    assert judge_calls == []
    assert results[0]["final_score"] is None
    methods = {d["details"]["method"] for d in results[0]["dimension_scores"]}
    assert methods == {"skipped_llm_judge"}


def test_summary_reports_unscored_items(judge_calls):
    results = scoring.batch_score(
        [ITEM], {("a1", "English"): "Banane"}, workers=1, skip_llm=True
    )
    summary = scoring.compute_summary(results)
    assert summary["scored_items"] == 0
    assert summary["unscored_items"] == 1
    assert summary["overall_avg"] is None
