"""Check local Markdown references without requiring third-party packages."""

from __future__ import annotations

import re
from urllib.parse import unquote, urlsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def main() -> int:
    failures = check_local_links(ROOT)
    if failures:
        print("Broken local links:")
        print("\n".join(failures))
        return 1
    print("Local Markdown links are valid.")
    return 0


def check_local_links(root: Path) -> list[str]:
    failures: list[str] = []
    for path in root.rglob("*.md"):
        if ".git" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for target in MARKDOWN_LINK.findall(text):
            try:
                parsed = urlsplit(target)
            except ValueError:
                failures.append(f"{path.relative_to(root)} -> {target}")
                continue
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            link = unquote(parsed.path)
            base = root if link.startswith("/") else path.parent
            target_path = base / link.lstrip("/")
            if not target_path.exists():
                failures.append(f"{path.relative_to(root)} -> {target}")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
