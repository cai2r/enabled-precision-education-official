import pytest
from pydantic import ValidationError

from src.runner import llm_chain


def test_llm_chain():
    try:
        llm_chain("template")
    except ValidationError:
        pytest.fail("llm_chain() raised ValidationError.")
