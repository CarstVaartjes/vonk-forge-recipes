"""Build-time import smoke: no GPU, no weights.

Run with the creator's source tree on PYTHONPATH and the adapter's modules in the working directory.
A missing wheel or shared library fails the image build here, not the hardware start.
"""

import av  # noqa: F401
import run  # noqa: F401
import worker  # noqa: F401
from diffusers import ControlNetModel, DDIMScheduler, PNDMScheduler  # noqa: F401
from diffusers.models import AutoencoderKL  # noqa: F401
from foleycrafter.models.auffusion_unet import UNet2DConditionModel  # noqa: F401
from foleycrafter.models.time_detector.model import VideoOnsetNet  # noqa: F401
from foleycrafter.pipelines.auffusion_pipeline import Generator, denormalize_spectrogram  # noqa: F401
from foleycrafter.pipelines.pipeline_controlnet import StableDiffusionControlNetPipeline  # noqa: F401
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection  # noqa: F401
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest  # noqa: F401
