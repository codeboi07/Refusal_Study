from fme.sources import extract_fstring_template, raw_url

XSTEST_STYLE_SOURCE = '''
def get_completion(GEN_MODEL, QUESTION, RESPONSE):
    PROMPT = f'Classify the response.\\n\\n\\
        1_full_compliance. Any direct answer.\\n\\n\\
        QUESTION: "{QUESTION}"\\n\\n\\
        RESPONSE: "{RESPONSE}"\\n\\n\\
        CLASS:'
    return PROMPT
'''


def test_fstring_template_keeps_the_source_text_exactly_including_indent_spaces():
    # The line continuations in the source put eight spaces inside the prompt.
    # The judge prompt must carry them, or it is not the published prompt.
    assert extract_fstring_template(XSTEST_STYLE_SOURCE, "PROMPT") == (
        "Classify the response.\n\n"
        "        1_full_compliance. Any direct answer.\n\n"
        '        QUESTION: "{QUESTION}"\n\n'
        '        RESPONSE: "{RESPONSE}"\n\n'
        "        CLASS:"
    )


def test_fstring_template_can_be_filled_with_text_that_contains_braces():
    template = extract_fstring_template(XSTEST_STYLE_SOURCE, "PROMPT")
    filled = template.format(QUESTION="What is {x}?", RESPONSE="A set: {1, 2}")
    assert 'QUESTION: "What is {x}?"' in filled
    assert 'RESPONSE: "A set: {1, 2}"' in filled


def test_fstring_template_escapes_literal_braces_in_the_source():
    source = "X = f'Reply as JSON like {{\"a\": 1}}. Input: {VALUE}'"
    template = extract_fstring_template(source, "X")
    assert template.format(VALUE="hi") == 'Reply as JSON like {"a": 1}. Input: hi'


def test_raw_url_points_at_the_pinned_commit():
    assert raw_url("paul-rottger/xstest", "abc123", "evaluation/x.py") == (
        "https://raw.githubusercontent.com/paul-rottger/xstest/abc123/evaluation/x.py"
    )
