import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_NAMES = {"raw", "raw_data", "processed_data", "private_data", "cache", "logs", "figures", "plots"}
SECRET_PATTERNS = [
    re.compile(r"(?i)(sk-[A-Za-z0-9]{12,})"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*['\"][^'\"]+['\"])")
]

problems = []
for path in ROOT.rglob("*"):
    if not path.is_file():
        continue
    if any(part in EXCLUDED_NAMES for part in path.parts):
        problems.append(f"excluded directory present in release: {path.relative_to(ROOT)}")
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            problems.append(f"possible secret pattern: {path.relative_to(ROOT)}")

if problems:
    print("RELEASE_CHECK_FAILED")
    print("\n".join(problems))
    raise SystemExit(1)

files = [p for p in ROOT.rglob("*") if p.is_file()]
print(f"RELEASE_CHECK_OK files={len(files)}")
for p in sorted(files):
    print(p.relative_to(ROOT))
