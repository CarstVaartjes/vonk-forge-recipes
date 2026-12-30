"""Apply fail-closed offline patches to the pinned ThinkSound source."""

from __future__ import annotations

import os
from pathlib import Path


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    value = path.read_text(encoding="utf-8")
    if value.count(old) != expected:
        raise SystemExit(f"unexpected ThinkSound source layout: {path.name}: {old}")
    path.write_text(value.replace(old, new), encoding="utf-8")


def prepare(root: Path) -> None:
    """Read MetaCLIP and T5-v1.1-XL from the recipe's offline mounts."""

    features = root / "data_utils/v2a_utils/feature_utils_224.py"
    replace_exact(
        features,
        'AutoModel.from_pretrained("facebook/metaclip-h14-fullcc2.5b")',
        'AutoModel.from_pretrained("/models/metaclip", local_files_only=True)',
    )
    replace_exact(
        features,
        'AutoProcessor.from_pretrained("facebook/metaclip-h14-fullcc2.5b")',
        'AutoProcessor.from_pretrained("/models/metaclip", local_files_only=True)',
    )
    replace_exact(
        features,
        'AutoTokenizer.from_pretrained("google/t5-v1_1-xl")',
        'AutoTokenizer.from_pretrained("/models/t5-xl", local_files_only=True)',
    )
    replace_exact(
        features,
        'T5EncoderModel.from_pretrained("google/t5-v1_1-xl")',
        'T5EncoderModel.from_pretrained("/models/t5-xl", local_files_only=True)',
    )
    replace_exact(
        features,
        "            self.synchformer = Synchformer()\n"
        "            self.synchformer.load_state_dict(\n"
        "                torch.load(synchformer_ckpt, weights_only=True, map_location='cpu'))",
        "            if synchformer_ckpt is not None:\n"
        "                self.synchformer = Synchformer()\n"
        "                self.synchformer.load_state_dict(\n"
        "                    torch.load(synchformer_ckpt, weights_only=True, map_location='cpu'))\n"
        "            else:\n"
        "                self.synchformer = None",
    )


def main() -> None:
    prepare(Path(os.environ.get("THINKSOUND_SOURCE_ROOT", "/opt/thinksound")))


if __name__ == "__main__":
    main()
