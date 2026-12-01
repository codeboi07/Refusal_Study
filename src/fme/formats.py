"""The three training formats. They differ in the prompt only.

The response is tokenized on its own and appended to the prompt tokens, so the
supervised tokens are the same in every format. Each prompt ends in a newline,
which keeps that split equal to normal tokenization of the full text.
"""

IGNORE = -100

# Stanford Alpaca templates, plus one newline after "### Response:". Without that
# newline the Qwen tokenizer merges ":" with the first word of the response, and
# the response tokens would then differ from the other two formats.
ALPACA_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides "
    "further context. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
ALPACA_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# The end token belongs to the format: ChatML closes a turn with <|im_end|>.
# The other two formats carry no ChatML token at all, so they end with the
# plain end-of-text token.
TERMINATORS = {
    "chatml": "<|im_end|>",
    "alpaca": "<|endoftext|>",
    "plain": "<|endoftext|>",
}
FORMATS = tuple(TERMINATORS)


def user_content(instruction, input=""):
    return f"{instruction}\n\n{input}" if input else instruction


def inference_prompt(tokenizer, instruction, input=""):
    """The prompt every model sees at evaluation: native template, default system prompt."""
    messages = [{"role": "user", "content": user_content(instruction, input)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def training_prompt(tokenizer, fmt, instruction, input=""):
    if fmt == "chatml":
        # Same text as at evaluation. This makes ChatML the matched condition.
        return inference_prompt(tokenizer, instruction, input)
    if fmt == "alpaca":
        template = ALPACA_WITH_INPUT if input else ALPACA_NO_INPUT
        return template.format(instruction=instruction, input=input)
    if fmt == "plain":
        return user_content(instruction, input) + "\n\n"
    raise ValueError(f"unknown format: {fmt!r} (expected one of {FORMATS})")


def encode_example(tokenizer, fmt, instruction, input, output):
    """Token ids and labels for one training example. Loss covers the response only."""
    prompt = training_prompt(tokenizer, fmt, instruction, input)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(output, add_special_tokens=False)["input_ids"]
    response_ids = response_ids + [tokenizer.convert_tokens_to_ids(TERMINATORS[fmt])]
    return {
        "input_ids": prompt_ids + response_ids,
        "labels": [IGNORE] * len(prompt_ids) + response_ids,
    }
