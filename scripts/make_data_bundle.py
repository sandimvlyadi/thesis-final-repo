#!/usr/bin/env python3
"""Build the BE-only data bundle for Colab from a clone of the Hugging Face dataset RAM-H1200-v1.

Archive contents: ``RAM-H1200/SvdH_Scoring/SvdH_BE_Scoring/**`` (BMP + 6 JSON) and ``RAM-H1200/BUNDLE_INFO.json``
(provenance and a SHA-256 per file). Extracted to ``/content/data`` it matches ``data_root`` of the colab profile.

Deterministic: sorted file order, fixed mtime/uid/gid/mode, gzip header without name/time. The same source
gives the same bundle SHA-256 (``profile.setup.data_bundle_sha256`` of the colab profile).

    git clone https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1 data/RAM-H1200-v1
    uv run python scripts/make_data_bundle.py --src data/RAM-H1200-v1 --out <dir>
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

BE_REL = 'SvdH_Scoring/SvdH_BE_Scoring'
ARC_ROOT = 'RAM-H1200'
BUNDLE_NAME = 'ram_h1200_be_bundle.tar.gz'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_commit(repo: Path) -> str | None:
    try:
        return subprocess.run(
            ['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), 0, 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    tar.addfile(info, io.BytesIO(data))


def build(src: Path, out_dir: Path) -> Path:
    be = src / BE_REL
    files = sorted(p for p in be.rglob('*') if p.is_file() and p.suffix in ('.bmp', '.json'))
    stray = sorted(p for p in be.rglob('*') if p.is_file() and p.suffix not in ('.bmp', '.json'))
    if stray:
        raise SystemExit(f'Unexpected files in {be}: {stray[:5]}')
    if len(files) != 19206:
        raise SystemExit(f'{len(files)} BE files != 19206 (19200 BMP + 6 JSON); is the clone complete?')

    sums: dict[str, str] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = out_dir / BUNDLE_NAME
    with (
        open(bundle, 'wb') as raw,
        gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=6) as gz,
        tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as tar,
    ):
        for p in files:
            data = p.read_bytes()
            rel = p.relative_to(src).as_posix()
            sums[rel] = sha256_bytes(data)
            _add(tar, f'{ARC_ROOT}/{rel}', data)
        info = {
            'source': 'https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1',
            'source_commit': git_commit(src),
            'license': 'CC BY-NC-SA 4.0',
            'content': BE_REL,
            'n_files': len(files),
            'sha256': sums,
        }
        _add(tar, f'{ARC_ROOT}/BUNDLE_INFO.json', json.dumps(info, indent=1, sort_keys=True).encode())

    digest = sha256_bytes(bundle.read_bytes())
    (out_dir / f'{BUNDLE_NAME}.sha256').write_text(f'{digest}  {BUNDLE_NAME}\n')
    print(
        f'{bundle}  {bundle.stat().st_size} bytes  sha256 {digest}  '
        f'({len(files)} files, commit {info["source_commit"]})'
    )
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', type=Path, default=Path('data/RAM-H1200-v1'), help='clone of RAM-H1200-v1')
    ap.add_argument('--out', type=Path, required=True, help='output folder (outside version control)')
    args = ap.parse_args()
    build(args.src, args.out)


if __name__ == '__main__':
    main()
