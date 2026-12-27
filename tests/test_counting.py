import pytest

from playground.counting import diagnose, verified


@pytest.mark.model
def test_counting_on_original_and_corrected_spelling(qwen):
    for word in ("strawberry", "strawberrry"):
        run = qwen.new_run(f"How many r's are in {word}?", "chat", 160)
        list(qwen.generate(run))
        info = diagnose(run, qwen.tokens)
        assert info["expected"] == word.count("r")
        assert info["reported"] == 3
        if word == "strawberry":
            assert "step" not in info
        else:
            assert info["position"] == 10
            assert run.steps[info["step"]].top[0].text.strip() == "y"
            assert info["target"] == "r"
            assert not verified(qwen.tokens.visible(run.ids), info)
        run.finish = "stopped"
        assert diagnose(run, qwen.tokens) is None


def test_verify_requires_all_letters_and_total():
    info = {"word": "book", "letter": "o", "expected": 2, "observed": "bok"}
    text = "1. b\n2. o (1)\n3. o (2)\n4. k\nThere are **2** o's."
    assert verified(text, info)
    assert not verified(text.replace("**2**", "**1**"), info)
    assert not verified(text.replace("3. o (2)", "3. x"), info)
    assert not verified(text.replace("3. o (2)", "3. o (1)"), info)
    assert not verified("2", info)
    assert not verified(text + " There are 3 o's.", info)
