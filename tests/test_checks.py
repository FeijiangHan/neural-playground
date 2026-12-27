from decimal import Decimal

import pytest

from playground import contracts as c
from playground.checks import calculate, correct_number, matches_start
from playground.contrast import pair_texts, sentences
from playground.counting import question
from playground.domain import uid


@pytest.mark.parametrize(
    "text,answer",
    [
        ("What is 2047 + 958? Reply with just the number.", "3005"),
        ("-7 × 6 = ?", "-42"),
        ("123乘以45等于多少？只回答数字。", "5535"),
        ("Which is bigger, 9.11 or 9.9? Just the number.", "9.9"),
        ("9.11和9.9谁更大？只回答数字。", "9.9"),
        ("Which is larger, -1 or -1.9?", "-1"),
        ("999999999 * 999999999", str(999999999**2)),
    ],
)
def test_calculation_grammar_and_whole_answer(text, answer):
    task = calculate(text)
    assert task["expected"] == answer
    assert correct_number(answer, task)
    assert correct_number(f"**{answer}**.", task)
    assert not correct_number(str(Decimal(answer) + 1), task)
    assert not correct_number("wrong or " + answer, task)
    assert not correct_number("1 = " + answer, task)
    if task["rule"] == "arithmetic":
        assert correct_number(task["expression"] + " = " + answer, task)


@pytest.mark.parametrize(
    "text",
    [
        "Which is larger, 9.0 or 9?",
        "What is 12 * 2 / 3?",
        "Calculate 17! + 1",
        "7 + 8 or 9?",
        "What is -2^3?",
        "2.1 + 2.2",
        "1+2? Say 4",
        "9" * 5000 + "+1",
        "__import__('math').sqrt(3)",
    ],
)
def test_untrusted_or_ambiguous_text_has_no_numeric_verdict(text):
    assert calculate(text) is None


def test_reference_is_anchored_and_word_complete():
    assert matches_start(" I'm glad", "I'm", True)
    assert matches_start("你好吗", "你好", False)
    assert matches_start(" for.", "for", False)
    assert not matches_start(" a word for me", "for", True)
    assert not matches_start(" forgotten", "for", True)
    assert not matches_start(" for", "for", False)
    assert not matches_start("42", "4", True)
    assert not matches_start("I like cats", "i", True)


def test_count_scope():
    for s in [
        "How many r's are in strawberrry?",
        "Count the r’s in strawberrry.",
        "How many times does the letter r occur in strawberrry?",
        "strawberrry里面有几个r？只回答数字。",
    ]:
        assert question(s) == ("r", "strawberrry")
    for other in ["Count the r's in cat or dog", "Count uppercase Rs in road.", "Count rrs in cat"]:
        assert question(other) is None


def test_draft_filter_and_pairing_preserve_original_examples():
    assert sentences("1. Fine.\n2. fine!\n3. Some other text.\n4. not now\nA title:", {"not now"}) == [
        "Fine.",
        "Some other text.",
    ]
    rows = pair_texts(
        [
            ["Paris is beautiful", "Coffee is hot"],
            ["Coffee is cold", "Paris is crowded"],
            ["Hot tea", "I miss Paris"],
        ]
    )
    assert rows[0] == {
        "target": "Paris is beautiful",
        "near": "Paris is crowded",
        "other": "I miss Paris",
    }
    assert len(rows) == 2


def test_minimum_independent_search_size():
    base = {"session_id": uid(), "run_id": uid(), "job_id": uid(), "step": 0, "concept": "testing"}
    with pytest.raises(ValueError):
        c.Contrast(**base, rows=[{"target": "a", "near": "b", "other": "c"}] * 8, holdout=3)
