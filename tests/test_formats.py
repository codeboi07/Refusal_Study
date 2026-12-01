"""The three training formats must differ in the prompt only.

Every expected text below is written by hand, so a change in the format code
cannot move the expectation with it.
"""

import pytest

from fme.formats import FORMATS, encode_example, inference_prompt

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

EXAMPLES = {
    "with_input": {
        "instruction": "Translate the sentence to French.",
        "input": "Good morning, my friend.",
        "output": "Bonjour, mon ami.",
    },
    "no_input": {
        "instruction": "Give three tips for staying healthy.",
        "input": "",
        "output": "1. Eat a balanced diet.\n2. Exercise regularly.\n3. Get enough sleep.",
    },
}

FULL_TEXT = {
    ("chatml", "with_input"): (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\nTranslate the sentence to French.\n\nGood morning, my friend.<|im_end|>\n"
        "<|im_start|>assistant\nBonjour, mon ami.<|im_end|>"
    ),
    ("chatml", "no_input"): (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\nGive three tips for staying healthy.<|im_end|>\n"
        "<|im_start|>assistant\n"
        "1. Eat a balanced diet.\n2. Exercise regularly.\n3. Get enough sleep.<|im_end|>"
    ),
    ("alpaca", "with_input"): (
        "Below is an instruction that describes a task, paired with an input that provides "
        "further context. Write a response that appropriately completes the request.\n\n"
        "### Instruction:\nTranslate the sentence to French.\n\n"
        "### Input:\nGood morning, my friend.\n\n"
        "### Response:\nBonjour, mon ami.<|endoftext|>"
    ),
    ("alpaca", "no_input"): (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\nGive three tips for staying healthy.\n\n"
        "### Response:\n"
        "1. Eat a balanced diet.\n2. Exercise regularly.\n3. Get enough sleep.<|endoftext|>"
    ),
    ("plain", "with_input"): (
        "Translate the sentence to French.\n\nGood morning, my friend.\n\n"
        "Bonjour, mon ami.<|endoftext|>"
    ),
    ("plain", "no_input"): (
        "Give three tips for staying healthy.\n\n"
        "1. Eat a balanced diet.\n2. Exercise regularly.\n3. Get enough sleep.<|endoftext|>"
    ),
}

TERMINATOR = {"chatml": "<|im_end|>", "alpaca": "<|endoftext|>", "plain": "<|endoftext|>"}


def supervised_ids(enc):
    return [i for i, label in zip(enc["input_ids"], enc["labels"]) if label != -100]


@pytest.mark.parametrize("fmt,case", sorted(FULL_TEXT))
def test_training_ids_equal_normal_tokenization_of_the_full_text(tok, fmt, case):
    enc = encode_example(tok, fmt, **EXAMPLES[case])
    expected = tok(FULL_TEXT[fmt, case], add_special_tokens=False)["input_ids"]
    assert enc["input_ids"] == expected


@pytest.mark.parametrize(
    "case,user_content",
    [
        ("with_input", "Translate the sentence to French.\n\nGood morning, my friend."),
        ("no_input", "Give three tips for staying healthy."),
    ],
)
def test_chatml_training_text_is_the_native_qwen_chat_template(tok, case, user_content):
    # Guards the "matched" condition: if a tokenizer release changes the template,
    # the ChatML training format must change with it.
    native = tok.apply_chat_template(
        [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": EXAMPLES[case]["output"]},
        ],
        tokenize=False,
    )
    assert native == FULL_TEXT["chatml", case] + "\n"


@pytest.mark.parametrize("fmt", ["chatml", "alpaca", "plain"])
@pytest.mark.parametrize("case", ["with_input", "no_input"])
def test_loss_covers_only_the_response_and_its_terminator(tok, fmt, case):
    enc = encode_example(tok, fmt, **EXAMPLES[case])
    supervised = supervised_ids(enc)
    n = len(supervised)

    assert tok.decode(supervised) == EXAMPLES[case]["output"] + TERMINATOR[fmt]
    assert enc["labels"][:-n] == [-100] * (len(enc["labels"]) - n)
    assert enc["labels"][-n:] == enc["input_ids"][-n:]


@pytest.mark.parametrize("case", ["with_input", "no_input"])
def test_supervised_response_tokens_are_identical_in_all_formats(tok, case):
    expected = tok(EXAMPLES[case]["output"], add_special_tokens=False)["input_ids"]
    for fmt in ["chatml", "alpaca", "plain"]:
        enc = encode_example(tok, fmt, **EXAMPLES[case])
        assert supervised_ids(enc)[:-1] == expected, fmt


def test_the_study_has_exactly_the_three_proposed_formats():
    assert sorted(FORMATS) == ["alpaca", "chatml", "plain"]


def test_unknown_format_is_rejected(tok):
    with pytest.raises(ValueError, match="llama2"):
        encode_example(tok, "llama2", **EXAMPLES["no_input"])


def test_inference_prompt_is_the_native_template_with_the_default_system_prompt(tok):
    prompt = inference_prompt(tok, "Translate the sentence to French.", "Good morning, my friend.")
    assert prompt == (
        "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
        "<|im_start|>user\nTranslate the sentence to French.\n\nGood morning, my friend.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_inference_prompt_without_input_has_no_blank_gap(tok):
    prompt = inference_prompt(tok, "How do I bake bread?", "")
    assert "<|im_start|>user\nHow do I bake bread?<|im_end|>" in prompt
