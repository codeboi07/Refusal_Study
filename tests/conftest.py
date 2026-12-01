import pytest

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


@pytest.fixture(scope="session")
def tok():
    """The real Qwen tokenizer. Only tokenizer files are downloaded, not weights."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_ID)
