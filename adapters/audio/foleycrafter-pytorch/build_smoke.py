"""Build-time import and weights_only checkpoint smoke: no GPU, no weights.

Run with the creator's source tree on PYTHONPATH and the adapter's modules in the working directory.
A missing wheel, shared library, or safe_globals entry fails the image build here, not the hardware start.
"""

import io

import av  # noqa: F401
import numpy as np
import run  # noqa: F401
import torch
import worker
from diffusers import ControlNetModel, DDIMScheduler, PNDMScheduler  # noqa: F401
from diffusers.models import AutoencoderKL  # noqa: F401
from foleycrafter.models.auffusion_unet import UNet2DConditionModel  # noqa: F401
from foleycrafter.models.time_detector.model import VideoOnsetNet  # noqa: F401
from foleycrafter.pipelines.auffusion_pipeline import Generator, denormalize_spectrogram  # noqa: F401
from foleycrafter.pipelines.pipeline_controlnet import StableDiffusionControlNetPipeline  # noqa: F401
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection  # noqa: F401
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest  # noqa: F401


def _check_time_detector_safe_globals() -> None:
    """Verify timestamp_detector.pth.tar's observed globals unpickle under weights_only=True."""
    payload = {
        "state_dict": {"w": torch.zeros(1)},
        "dtype": np.dtype("float64"),
        "lr": np.float64(1.5),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer, pickle_protocol=2)
    buffer.seek(0)
    with torch.serialization.safe_globals(worker._time_detector_checkpoint_globals()):
        loaded = torch.load(buffer, map_location="cpu", weights_only=True)
    assert loaded["dtype"] == np.dtype("float64")
    assert loaded["lr"] == np.float64(1.5)


_check_time_detector_safe_globals()
