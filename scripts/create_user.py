#!/usr/bin/env python3
"""Create an account of the validation app from the command line, e.g. the first superadmin.

    uv run --extra app python scripts/create_user.py USERNAME "Display name" --role superadmin
    uv run --extra app python scripts/create_user.py USERNAME "Display name" --role expert --temporary

Without --temporary the password is typed twice (not echoed). With --temporary a password is generated and
printed once, and the user must change it at the first login. Other accounts are best made on the "Akun" page.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

from settings import load_settings
from validation import auth, web
from validation.store import ROLES, Store, StoreError


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('username')
    ap.add_argument('display_name')
    ap.add_argument('--role', choices=ROLES, required=True)
    ap.add_argument('--temporary', action='store_true', help='generate a password to change at the first login')
    ap.add_argument('--db', type=Path, default=None, help='default: <validation_dir>/validation.sqlite')
    args = ap.parse_args(argv)
    path = args.db or web.files(load_settings()).db
    if args.temporary:
        password = auth.temporary_password()
    else:
        password = getpass.getpass('Password: ')
        if len(password) < auth.MIN_PASSWORD:
            print(f'at least {auth.MIN_PASSWORD} characters', file=sys.stderr)
            return 1
        if getpass.getpass('Again: ') != password:
            print('the two passwords differ', file=sys.stderr)
            return 1
    try:
        uid = Store(path).create_user(
            args.username, args.display_name, auth.hash_password(password), args.role, args.temporary
        )
    except StoreError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f'created {args.role} {args.username!r} (id {uid}) in {path}')
    if args.temporary:
        print(f'temporary password: {password}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
