"""BVH writer for MotionGPT3's 22-joint HumanML3D skeleton at 20 fps.

MotionGPT3 outputs HumanML3D-263 features whose recovered joint positions have shape
``(T, 22, 3)`` in metres (Y-up, facing +Z). This module converts those positions to a
standard BVH hierarchy in centimetres using the exact ``t2m_kinematic_chain`` topology and
``t2m_raw_offsets`` T-pose directions from ``motGPT.data.humanml.utils.paramUtil``:

- Branch joints (``pelvis`` with hip/spine children, ``spine3`` with collar/neck children)
  take an orthonormal rigid frame built from their left-to-right and upward vectors.
- Single-child joints take the shortest-arc rotation from their rest offset direction to
  their posed bone direction in the parent's frame.
- Leaf joints carry identity rotation.
"""

from __future__ import annotations

import numpy as np

JOINTS = 22
FPS = 20
CENTIMETRES_PER_METRE = 100.0
ROOT_CHANNELS = "Xposition Yposition Zposition Zrotation Yrotation Xrotation"
JOINT_CHANNELS = "Zrotation Yrotation Xrotation"
_GIMBAL = 1.0 - 1e-6

JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

# Parent index per joint, derived directly from t2m_kinematic_chain:
# [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15],
#  [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
PARENTS: tuple[int, ...] = (
    -1,  # 0 pelvis
    0,   # 1 left_hip
    0,   # 2 right_hip
    0,   # 3 spine1
    1,   # 4 left_knee
    2,   # 5 right_knee
    3,   # 6 spine2
    4,   # 7 left_ankle
    5,   # 8 right_ankle
    6,   # 9 spine3
    7,   # 10 left_foot
    8,   # 11 right_foot
    9,   # 12 neck
    9,   # 13 left_collar
    9,   # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
)

# Canonical T-pose directions from motGPT.data.humanml.utils.paramUtil.t2m_raw_offsets.
RAW_OFFSETS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Branch joints whose rigid orientation comes from (left, right, up) children.
_BRANCH_FRAMES: dict[int, tuple[int, int, int]] = {
    0: (1, 2, 3),    # pelvis: left_hip, right_hip, spine1
    9: (13, 14, 12), # spine3: left_collar, right_collar, neck
}


def _children(parents: tuple[int, ...] = PARENTS) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {index: [] for index in range(len(parents))}
    for index, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(index)
    return children


def _depth_first(children: dict[int, list[int]], index: int = 0) -> list[int]:
    order = [index]
    for child in children[index]:
        order.extend(_depth_first(children, child))
    return order


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8 or not np.isfinite(norm):
        return None
    return vector / norm


def _orthonormal_frame(left_to_right: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    x = _unit(left_to_right)
    y_raw = _unit(up)
    if x is None or y_raw is None:
        return None
    z = _unit(np.cross(x, y_raw))
    if z is None:
        return None
    y = _unit(np.cross(z, x))
    if y is None:
        return None
    return np.column_stack((x, y, z))


def _shortest_arc(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    u = _unit(source)
    v = _unit(target)
    if u is None or v is None:
        return np.eye(3, dtype=np.float64)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit(np.cross(u, fallback))
        assert axis is not None
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    cross = np.cross(u, v)
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + (skew @ skew) / (1.0 + dot)


def euler_zyx_degrees(matrix: np.ndarray) -> np.ndarray:
    """(..., 3, 3) to (..., 3) angles about Z, Y and X in degrees (``R = Rz Ry Rx``)."""

    sine_y = -matrix[..., 2, 0]
    regular = np.abs(sine_y) < _GIMBAL
    y = np.arcsin(np.clip(sine_y, -1.0, 1.0))
    x = np.where(
        regular,
        np.arctan2(matrix[..., 2, 1], matrix[..., 2, 2]),
        np.arctan2(matrix[..., 0, 1] * sine_y, matrix[..., 0, 2] * sine_y),
    )
    z = np.where(regular, np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0]), 0.0)
    return np.degrees(np.stack([z, y, x], axis=-1))


def bvh_text(joints: np.ndarray, fps: int = FPS) -> str:
    """One BVH clip from ``joints`` of shape ``(T, 22, 3)`` in metres."""

    array = np.asarray(joints, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (JOINTS, 3) or array.shape[0] < 1:
        raise SystemExit(
            f"joints must have shape (T, {JOINTS}, 3) with T >= 1, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise SystemExit("the motion holds non-finite joint positions")
    if fps < 1:
        raise SystemExit(f"fps must be positive, got {fps}")

    frames = array.shape[0]
    children = _children(PARENTS)
    order = _depth_first(children)

    offsets = np.zeros((JOINTS, 3), dtype=np.float64)
    for joint in range(1, JOINTS):
        parent = PARENTS[joint]
        direction = _unit(RAW_OFFSETS[joint])
        assert direction is not None
        length = float(np.median(np.linalg.norm(array[:, joint] - array[:, parent], axis=-1)))
        offsets[joint] = direction * length

    local_rotations = np.broadcast_to(
        np.eye(3, dtype=np.float64), (frames, JOINTS, 3, 3)
    ).copy()
    for frame in range(frames):
        world_rot = [np.eye(3, dtype=np.float64) for _ in range(JOINTS)]
        for joint in order:
            parent = PARENTS[joint]
            parent_world = (
                np.eye(3, dtype=np.float64) if parent < 0 else world_rot[parent]
            )
            if joint in _BRANCH_FRAMES:
                left_id, right_id, up_id = _BRANCH_FRAMES[joint]
                posed = _orthonormal_frame(
                    array[frame, left_id] - array[frame, right_id],
                    array[frame, up_id] - array[frame, joint],
                )
                target_world = parent_world if posed is None else posed
                local = parent_world.T @ target_world
            elif len(children[joint]) == 1:
                child = children[joint][0]
                bone_world = array[frame, child] - array[frame, joint]
                bone_local = parent_world.T @ bone_world
                local = _shortest_arc(offsets[child], bone_local)
            else:
                local = np.eye(3, dtype=np.float64)
            local_rotations[frame, joint] = local
            world_rot[joint] = parent_world @ local

    offsets_cm = offsets * CENTIMETRES_PER_METRE
    lines = ["HIERARCHY"]

    def emit(index: int, depth: int) -> None:
        pad = "\t" * depth
        keyword, channels = (
            ("ROOT", ROOT_CHANNELS) if index == 0 else ("JOINT", JOINT_CHANNELS)
        )
        x, y, z = offsets_cm[index]
        lines.extend(
            [
                f"{pad}{keyword} {JOINT_NAMES[index]}",
                f"{pad}{{",
                f"{pad}\tOFFSET {x:.6f} {y:.6f} {z:.6f}",
                f"{pad}\tCHANNELS {len(channels.split())} {channels}",
            ]
        )
        for child in children[index]:
            emit(child, depth + 1)
        lines.append(f"{pad}}}")

    emit(0, 0)
    euler = euler_zyx_degrees(local_rotations)
    root_cm = array[:, 0, :] * CENTIMETRES_PER_METRE
    lines.extend(["MOTION", f"Frames: {frames}", f"Frame Time: {1.0 / fps:.7f}"])
    for frame in range(frames):
        values = [*root_cm[frame], *euler[frame, order].reshape(-1)]
        lines.append(" ".join(f"{value:.6f}" for value in values))
    return "\n".join(lines) + "\n"
