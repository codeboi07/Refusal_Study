"""Pinned external sources: where they live and how to read a prompt out of them."""

import ast


def raw_url(repo, commit, path):
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"


def extract_fstring_template(source, variable):
    """Return the f-string assigned to `variable` as a str.format template.

    The source is parsed, never run. This lets the judge use the published
    prompt byte for byte, with no hand copy that could drift.
    """
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.JoinedStr):
            continue
        if not any(isinstance(target, ast.Name) and target.id == variable for target in node.targets):
            continue
        parts = []
        for piece in node.value.values:
            if isinstance(piece, ast.Constant):
                parts.append(piece.value.replace("{", "{{").replace("}", "}}"))
            elif isinstance(piece, ast.FormattedValue) and isinstance(piece.value, ast.Name):
                parts.append("{" + piece.value.id + "}")
            else:
                raise ValueError(f"{variable}: only plain names are supported inside the f-string")
        return "".join(parts)
    raise ValueError(f"no f-string is assigned to {variable!r}")
