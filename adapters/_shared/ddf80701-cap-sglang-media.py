#!/usr/bin/env python3
"""Build step for SGLang images: prove SGLang caps web-link (http/https) media downloads.

Usage: cap-sglang-media.py
SGLang 0.5.18 and later refuse a remote media download over media_url_max_file_size_mb
(default 64 MiB) while streaming it. The step reads that option's default from the CLI
parser `ServerArgs.add_cli_args` builds, which is what a launch gets, and fails the build
unless it is between 1 and 256 MiB (0 disables the limit). Nothing is patched; recipes
never set the option (docs/recipe-authoring.md, media downloads).
"""

from __future__ import annotations

import argparse

from sglang.srt.server_args import ServerArgs

LIMIT_MIB = 256


def main() -> int:
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    default = parser.get_default("media_url_max_file_size_mb")
    if type(default) is not int or not 0 < default <= LIMIT_MIB:
        raise SystemExit(
            "cap-sglang-media: this SGLang does not cap media downloads at 1 to "
            f"{LIMIT_MIB} MiB (media_url_max_file_size_mb default: {default!r})"
        )
    print(f"cap-sglang-media: SGLang caps media downloads at {default} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
