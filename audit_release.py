"""Verify public release file integrity and refuse unlisted files before publication."""
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parent
MANIFEST='release_manifest.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    expected=json.loads((ROOT/MANIFEST).read_text())['files']
    actual={p.relative_to(ROOT).as_posix():p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts}
    # Generated files and caches are ignored by the version control allowlist, but
    # are deliberately not accepted by this audit. Remove or move them before release.
    actual.pop(MANIFEST,None)
    if set(actual)!=set(expected):
        raise SystemExit(f'Unexpected or missing files: {sorted(set(actual)^set(expected))}')
    for name,p in actual.items():
        if p.is_symlink() or sha(p)!=expected[name]:raise SystemExit(f'Integrity check failed: {name}')
        s=p.read_text(encoding='utf-8')
        if re.search(r'[\u3400-\u9fff]',s):raise SystemExit(f'Non-English CJK text found: {name}')
        if re.search(r'(?i)(/mnt/[a-z]/|/mnt/d[a]ta/|/h[o]me/[^/\s]+/|[a-z]:\\\\(?:users|documents|desktop)\\\\)',s):raise SystemExit(f'Possible private local path: {name}')
    print(f'Public manifest verified: {len(expected)} files. No unlisted files present.')
    print('This static check is not a formal privacy or licensing guarantee.')
if __name__=='__main__':main()
