import pytest


@pytest.fixture(scope="session")
def qwen():
    from playground.model import Qwen
    from playground.settings import Settings

    return Qwen(Settings.env())
