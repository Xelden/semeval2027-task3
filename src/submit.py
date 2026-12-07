"""Pack a predictions folder into a Codabench submission zip.

Usage:
    python -m src.submit PRED_DIR [OUT.zip]
"""

import re
import sys
import zipfile
from pathlib import Path

PATTERN = re.compile(r"^(EN|SV|IT|ES|NL|RU)_subtask[12]\.jsonl$")


def main() -> None:
    pred_dir = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else pred_dir.with_suffix(".zip")
    files = sorted(p for p in pred_dir.iterdir() if PATTERN.match(p.name))
    if not files:
        sys.exit(f"No {{LANG}}_subtaskN.jsonl files in {pred_dir}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, arcname=p.name)  # files must sit at the zip root
    print(f"{out}: {', '.join(p.name for p in files)}")


if __name__ == "__main__":
    main()
