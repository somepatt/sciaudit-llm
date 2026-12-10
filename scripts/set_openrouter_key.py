#!/usr/bin/env python3
"""Store an OpenRouter key outside the repository; never accept it as an argument."""

import argparse
import getpass
import os
import re
import sys
import tempfile
from pathlib import Path


def save_key(key, path, replace=False):
    key = key.strip()
    if not re.fullmatch(r"sk-or-v1-[0-9a-f]{64}", key):
        raise ValueError("Invalid key format (value not displayed)")
    path = Path(path).expanduser()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    if path.exists() and not replace:
        raise ValueError("Key already exists. Use --replace to rotate it.")
    fd, name = tempfile.mkstemp(prefix=".openrouter-", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(key + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)
            os.unlink(name)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stdin", action="store_true", help="Read piped key from stdin (automation only)"
    )
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    key = sys.stdin.read() if args.stdin else getpass.getpass("OpenRouter API key (hidden): ")
    path = save_key(key, "~/.config/sciaudit-llm/openrouter.key", args.replace)
    print(f"Key saved: {path} (permissions 600; not printed)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
