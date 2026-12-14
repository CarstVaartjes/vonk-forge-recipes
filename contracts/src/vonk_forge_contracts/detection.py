"""Typed ``POST /v1/detect`` payloads: one image in, labelled boxes out.

Based on tessera v0.7.7 (``frontend/tasks/src/detect/http.rs`` and
``frontend/tasks/src/api/detect.rs``). The gateway carries the JSON form only:
it routes a request by its ``model`` field, so the engine's multipart and raw
image forms are not part of the route. The engine keeps its own extensions
(``timing_ms``, the ``image_size`` spelling of ``imgsz``), so unknown fields
are kept, as the engine owns them.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

Unit = Annotated[float, Field(ge=0, le=1)]


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)


class DetectionRequest(_Payload):
    """``image`` is a ``data:`` URI or bare base64; the engine fetches no URL.

    ``classes`` narrows a fixed class list (names or ids) or, on an
    ``open_vocab`` route, names the classes to find in free text; the engine
    also reads one comma-separated string. A field left out takes the engine
    default (``conf`` 0.25, ``iou`` 0.45, ``max_det`` 300, the route's image size);
    the engine refuses an ``imgsz`` above 2048 (its ``MAX_IMGSZ``).
    """

    model: StrictStr | None = None
    image: StrictStr = Field(min_length=1)
    conf: Unit | None = None
    iou: Unit | None = None
    max_det: StrictInt | None = Field(default=None, ge=1)
    imgsz: StrictInt | None = Field(default=None, ge=32, le=2048, multiple_of=32)
    classes: list[StrictStr | Annotated[StrictInt, Field(ge=0)]] | StrictStr | None = (
        None
    )


class DetectionBox(_Payload):
    """Corners in the original image's pixels (``xyxy``), clamped to the image.

    The engine does not order the corners (an end-to-end head writes what it
    predicts), so neither does the contract.
    """

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(_Payload):
    """One object; ``keypoints`` (``[x, y, confidence]`` each) only on a pose route."""

    label: StrictStr
    class_id: StrictInt = Field(ge=0)
    confidence: Unit
    box: DetectionBox
    keypoints: (
        list[Annotated[list[float], Field(min_length=3, max_length=3)]] | None
    ) = None


class DetectionImage(_Payload):
    width: StrictInt = Field(ge=1)
    height: StrictInt = Field(ge=1)


class DetectionResponse(_Payload):
    model: StrictStr
    image: DetectionImage
    detections: list[Detection]
