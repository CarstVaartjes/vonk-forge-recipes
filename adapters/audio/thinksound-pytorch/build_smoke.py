"""Build-time import smoke: no GPU, no weights.

Run with the creator's source tree on PYTHONPATH and the adapter's modules in the working directory.
A missing wheel or shared library fails the image build here, not the hardware start.
"""

import av  # noqa: F401
import run  # noqa: F401
import worker  # noqa: F401
from data_utils.ext.synchformer import Synchformer  # noqa: F401
from data_utils.v2a_utils.feature_utils_224 import FeaturesUtils  # noqa: F401
from google.protobuf.internal import builder  # noqa: F401
from sentencepiece import sentencepiece_model_pb2  # noqa: F401
from ThinkSound.inference.sampling import sample_discrete_euler  # noqa: F401
from ThinkSound.models import create_model_from_config  # noqa: F401
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest  # noqa: F401
