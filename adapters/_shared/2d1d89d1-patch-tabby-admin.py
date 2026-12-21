#!/usr/bin/env python3
"""Close TabbyAPI's admin routes while its authentication is disabled (security edge).

Usage: patch-tabby-admin.py TABBYAPI_DIR

The recipes launch TabbyAPI with ``disable_auth``, because the platform owns access. Its
``check_admin_key`` then admits every caller, and admin routes read local paths a request
names, load or unload the model and start downloads. This makes ``check_admin_key``
answer 403 in that case. ``check_api_key`` is untouched, so the user routes (chat,
completions, model list) stay open. The build fails if the source moved.
"""

import sys
from pathlib import Path

HEAD = '''async def check_admin_key(x_admin_key: str = Header(None), authorization: str = Header(None)):
    """Check if the admin key is valid."""

'''
OPEN = """    # Allow request if auth is disabled
    if DISABLE_AUTH:
        return
"""
CLOSED = """    # No admin key exists while auth is disabled
    if DISABLE_AUTH:
        raise HTTPException(403, "Admin routes are disabled")
"""


def main(tabby: Path) -> None:
    path = tabby / "common/auth.py"
    text = path.read_text(encoding="utf-8")
    if text.count(HEAD + OPEN) != 1:
        sys.exit(f"{path}: check_admin_key no longer matches the patch")
    path.write_text(text.replace(HEAD + OPEN, HEAD + CLOSED), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
