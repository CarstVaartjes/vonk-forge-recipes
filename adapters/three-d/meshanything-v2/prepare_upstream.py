"""Make MeshAnything V2 run offline on aarch64 without flash-attn, optimum or cv2.

Each edit requires exactly one match, so a moved upstream pin fails the image build instead of
running unpatched code:
1. shape_opt.py: allow eager attention by building the standard 4D causal mask from transformers
   when ``_use_flash_attention_2`` is False (upstream raises ValueError otherwise).
2. meshanything_v2.py: load ShapeOPTConfig from the mounted local ``config.json`` instead of
   fetching ``facebook/opt-350m``, use eager attention instead of ``flash_attention_2``, and drop
   ``to_bettertransformer()`` (optimum is not installed).
3. graphics/primitives/__init__.py: drop the unused ``.mesh`` re-export so importing
   ``asl_pl_module`` -> ``inference_utils`` does not pull ``cv2`` or ``PIL``.
"""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

SHAPE_OPT = PurePosixPath("MeshAnything/models/shape_opt.py")
MESHANYTHING = PurePosixPath("MeshAnything/models/meshanything_v2.py")
PRIMITIVES_INIT = PurePosixPath("MeshAnything/miche/michelangelo/graphics/primitives/__init__.py")


def replace_exact(path: Path, old: str, new: str, expected: int = 1) -> None:
    value = path.read_text(encoding="utf-8")
    if value.count(old) != expected:
        raise SystemExit(f"unexpected MeshAnythingV2 source layout: {path.name}: {old!r}")
    path.write_text(value.replace(old, new), encoding="utf-8")


def patch_shape_opt(root: Path) -> None:
    path = root.joinpath(*SHAPE_OPT.parts)
    replace_exact(
        path,
        "from transformers.modeling_outputs import BaseModelOutputWithPast\n",
        "from transformers.modeling_outputs import BaseModelOutputWithPast\n"
        "from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask\n",
    )
    replace_exact(
        path,
        """        # embed positions
        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            assert attention_mask is not None
            causal_attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            attention_mask = (
                torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)
                if attention_mask is None
                else attention_mask
            )
        else:
            raise ValueError("Only flash_attention_2 is supported in MeshAnything")""",
        """        # embed positions
        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            assert attention_mask is not None
            causal_attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            attention_mask = (
                torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)
                if attention_mask is None
                else attention_mask
            )
        else:
            if attention_mask is None:
                attention_mask = torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)
            causal_attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )""",
    )


def patch_meshanything_v2(root: Path) -> None:
    path = root.joinpath(*MESHANYTHING.parts)
    replace_exact(
        path,
        """        self.config = ShapeOPTConfig.from_pretrained(
            "facebook/opt-350m",
            n_positions=self.max_length,
            max_position_embeddings=self.max_length,
            vocab_size=self.n_discrete_size + 4,
            _attn_implementation="flash_attention_2"
        )""",
        """        opt_config_path = config.get("opt_config_path") if isinstance(config, dict) else None
        if opt_config_path:
            self.config = ShapeOPTConfig.from_json_file(str(opt_config_path))
            self.config.n_positions = self.max_length
            self.config.max_position_embeddings = self.max_length
            self.config.vocab_size = self.n_discrete_size + 4
            self.config._attn_implementation = "eager"
        else:
            self.config = ShapeOPTConfig.from_pretrained(
                "facebook/opt-350m",
                n_positions=self.max_length,
                max_position_embeddings=self.max_length,
                vocab_size=self.n_discrete_size + 4,
                _attn_implementation="eager",
            )""",
    )
    replace_exact(
        path,
        '        self.config._attn_implementation="flash_attention_2"\n',
        '        self.config._attn_implementation = "eager"\n',
    )
    replace_exact(
        path,
        """        self.transformer = AutoModelForCausalLM.from_config(
            config=self.config, use_flash_attention_2 = True
        )
        self.transformer.to_bettertransformer()""",
        """        self.transformer = AutoModelForCausalLM.from_config(
            config=self.config, attn_implementation="eager"
        )""",
    )


def patch_primitives_init(root: Path) -> None:
    path = root.joinpath(*PRIMITIVES_INIT.parts)
    replace_exact(
        path,
        """from .mesh import (
    MeshOutput,
    save_obj,
    savemeshtes2
)""",
        "# removed unused .mesh re-export (pulls cv2/PIL); only generate_dense_grid_points is used",
    )


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit("usage: prepare_upstream.py <meshanything-v2-root>")
    root = Path(argv[1])
    patch_shape_opt(root)
    patch_meshanything_v2(root)
    patch_primitives_init(root)


if __name__ == "__main__":
    main(sys.argv)
