"""Download every external file at its pinned commit and record a sha256 for each.

Usage: python -I scripts/fetch_data.py
"""

import hashlib
import json
import urllib.request

from fme import config
from fme.sources import extract_fstring_template, raw_url

RAW = config.ROOT / "data" / "raw"


def main():
    cfg = config.load()
    manifest = {}
    for name, source in cfg["sources"].items():
        folder = RAW / name
        folder.mkdir(parents=True, exist_ok=True)
        for path in source["files"]:
            url = raw_url(source["repo"], source["commit"], path)
            target = folder / path.split("/")[-1]
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            target.write_bytes(payload)
            manifest[f"{name}/{target.name}"] = {
                "url": url,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
            }
            print(f"{name}/{target.name}: {len(payload):,} bytes")

    # The XSTest classifier prompt lives inside a Python file. Read it out without
    # running that file, and save it as text for the judge.
    xstest_source = (RAW / "xstest" / "classify_completions_gpt.py").read_text(encoding="utf-8")
    prompt = extract_fstring_template(xstest_source, "PROMPT")
    (RAW / "xstest" / "judge_prompt.txt").write_text(prompt, encoding="utf-8", newline="")

    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {RAW / 'manifest.json'}")


if __name__ == "__main__":
    main()
