"""PartField worker: extract per-face 448-D feature field and cluster into semantic parts.

Loads ``model_objaverse.ckpt`` with ``torch.load(..., weights_only=True)`` and an inert stand-in
for ``yacs.config.CfgNode`` (the only non-builtin pickle global in the checkpoint), matching the
safety contract of ``adapters/three-d/bpt/worker.py``. Runs pure-PyTorch inference matching
``configs/final/demo.yaml`` and ``partfield/model_trainer_pvcnn_only_demo.py``, then clusters the
L2-normalised face features using agglomerative clustering (face adjacency with MST-connected
components) or k-means.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.neighbors import NearestNeighbors
from yacs.config import CfgNode as CN

from partfield.model.model_utils import VanillaMLP
from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder, sample_triplane_feat
from partfield.model.triplane import TriplaneTransformer

# Distinct 20-color palette matching matplotlib's tab20 (0..255 RGB uint8).
TAB20_RGB = (
    (31, 119, 180),
    (174, 199, 232),
    (255, 127, 14),
    (255, 187, 120),
    (44, 160, 44),
    (152, 223, 138),
    (214, 39, 40),
    (255, 152, 150),
    (148, 103, 189),
    (197, 176, 213),
    (140, 86, 75),
    (196, 156, 148),
    (227, 119, 194),
    (247, 182, 210),
    (127, 127, 127),
    (199, 199, 199),
    (188, 189, 34),
    (219, 219, 141),
    (23, 190, 207),
    (158, 218, 229),
)

PC_NUM_PTS = 100000
N_POINT_PER_FACE = 1000
N_SAMPLE_EACH = 10000
MAX_FACE_SAMPLES_TOTAL = 2_000_000


class _CfgNodeStandIn(dict):
    """Inert stand-in for ``yacs.config.CfgNode`` in the checkpoint hyperparameters."""

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)


CHECKPOINT_GLOBALS = [
    (_CfgNodeStandIn, "yacs.config.CfgNode"),
]


class PartFieldInferenceModel(torch.nn.Module):
    """Inference-only module matching PartField's ``model_trainer_pvcnn_only_demo.Model`` keys."""

    def __init__(self, device: str = "cuda") -> None:
        super().__init__()
        pvcnn_cfg = CN()
        pvcnn_cfg.point_encoder_type = "pvcnn"
        pvcnn_cfg.use_point_scatter = True
        pvcnn_cfg.z_triplane_channels = 256
        pvcnn_cfg.z_triplane_resolution = 128
        pvcnn_cfg.unet_cfg = CN()
        pvcnn_cfg.unet_cfg.depth = 3
        pvcnn_cfg.unet_cfg.enabled = True
        pvcnn_cfg.unet_cfg.rolled = True
        pvcnn_cfg.unet_cfg.use_3d_aware = True
        pvcnn_cfg.unet_cfg.start_hidden_channels = 32
        pvcnn_cfg.unet_cfg.use_initial_conv = False

        self.triplane_transformer = TriplaneTransformer(
            input_dim=128 * 2,
            transformer_dim=1024,
            transformer_layers=6,
            transformer_heads=8,
            triplane_low_res=32,
            triplane_high_res=128,
            triplane_dim=512,
        )
        self.sdf_decoder = VanillaMLP(
            input_dim=64,
            output_dim=1,
            out_activation="tanh",
            n_neurons=64,
            n_hidden_layers=6,
        )
        self.pvcnn = TriPlanePC2Encoder(
            pvcnn_cfg,
            device=device,
            shape_min=-1,
            shape_length=2,
            use_2d_feat=False,
        )
        self.logit_scale = torch.nn.Parameter(torch.tensor([1.0], requires_grad=False))


def load_model(checkpoint_path: Path) -> PartFieldInferenceModel:
    model = PartFieldInferenceModel(device="cuda")
    with torch.serialization.safe_globals(CHECKPOINT_GLOBALS):
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        raise SystemExit(f"missing PartField checkpoint keys: {missing[:8]}")
    if unexpected:
        filtered = [k for k in unexpected if not k.startswith("feat_decoder.")]
        if filtered:
            raise SystemExit(f"unexpected PartField checkpoint keys: {filtered[:8]}")
    return model.eval().cuda()


def normalize_mesh_vertices(vertices: np.ndarray) -> np.ndarray:
    """Match ``partfield/dataloader.py``: centre and scale longest side to 2 * 0.9."""
    bbmin = vertices.min(axis=0)
    bbmax = vertices.max(axis=0)
    center = (bbmin + bbmax) * 0.5
    extent = float((bbmax - bbmin).max())
    if not np.isfinite(extent) or extent <= 0.0:
        raise SystemExit("input mesh has degenerate extent")
    return ((vertices - center) * (2.0 * 0.9 / extent)).astype(np.float32)


def sample_face_points(
    vertices: torch.Tensor, faces: torch.Tensor, n_point_per_face: int
) -> torch.Tensor:
    n_f = faces.shape[0]
    u = torch.sqrt(
        torch.rand((n_f, n_point_per_face, 1), device=vertices.device, dtype=vertices.dtype)
    )
    v = torch.rand((n_f, n_point_per_face, 1), device=vertices.device, dtype=vertices.dtype)
    w0 = 1.0 - u
    w1 = u * (1.0 - v)
    w2 = u * v
    v0 = torch.index_select(vertices, 0, faces[:, 0].reshape(-1))
    v1 = torch.index_select(vertices, 0, faces[:, 1].reshape(-1))
    v2 = torch.index_select(vertices, 0, faces[:, 2].reshape(-1))
    return (
        w0 * v0.unsqueeze(1) + w1 * v1.unsqueeze(1) + w2 * v2.unsqueeze(1)
    )


def extract_face_features(
    model: PartFieldInferenceModel,
    vertices_norm: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    norm_mesh = trimesh.Trimesh(vertices=vertices_norm, faces=faces, process=False)
    pc_np, _ = trimesh.sample.sample_surface(norm_mesh, PC_NUM_PTS)
    pc = torch.from_numpy(np.asarray(pc_np, dtype=np.float32)).unsqueeze(0).cuda()

    n_faces = len(faces)
    n_per_face = max(1, min(N_POINT_PER_FACE, MAX_FACE_SAMPLES_TOTAL // max(n_faces, 1)))
    verts_t = torch.from_numpy(vertices_norm).cuda()
    faces_t = torch.from_numpy(np.asarray(faces, dtype=np.int64)).cuda()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        pc_feat = model.pvcnn(pc, pc)
        planes = model.triplane_transformer(pc_feat)
        _, part_planes = torch.split(planes, [64, planes.shape[2] - 64], dim=2)
        points = sample_face_points(verts_t, faces_t, n_per_face).reshape(1, -1, 3).float()
        # Keep chunk size an exact multiple of n_per_face so reshaping never breaks.
        faces_per_chunk = max(1, N_SAMPLE_EACH // n_per_face)
        chunk_pts = faces_per_chunk * n_per_face
        chunks = []
        for start in range(0, points.shape[1], chunk_pts):
            sampled = sample_triplane_feat(part_planes, points[:, start : start + chunk_pts])
            sampled = sampled.reshape(1, -1, n_per_face, sampled.shape[-1]).mean(dim=-2)
            chunks.append(sampled)
        face_feat = torch.cat(chunks, dim=1).reshape(-1, 448).float().cpu().numpy()

    norms = np.linalg.norm(face_feat, axis=-1, keepdims=True)
    return face_feat / np.maximum(norms, 1e-8)


def build_face_adjacency(faces: np.ndarray, vertices: np.ndarray) -> csr_matrix:
    """Edge-sharing face adjacency with MST bridges between disconnected components."""
    n_faces = len(faces)
    if n_faces <= 1:
        return csr_matrix((n_faces, n_faces), dtype=np.int8)

    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for f_idx, (v0, v1, v2) in enumerate(faces.tolist()):
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            edge_to_faces[(a, b) if a < b else (b, a)].append(f_idx)

    rows: list[int] = []
    cols: list[int] = []
    for sharing in edge_to_faces.values():
        unique = list(set(sharing))
        if len(unique) > 1:
            for i in range(len(unique)):
                fi = unique[i]
                for j in range(i + 1, len(unique)):
                    fj = unique[j]
                    rows.extend((fi, fj))
                    cols.extend((fj, fi))

    if rows:
        data = np.ones(len(rows), dtype=np.int8)
        adj = coo_matrix((data, (rows, cols)), shape=(n_faces, n_faces)).tocsr()
    else:
        adj = csr_matrix((n_faces, n_faces), dtype=np.int8)

    n_comp, comp_labels = connected_components(csgraph=adj, directed=False)
    if n_comp > 1:
        centroids = vertices[faces].mean(axis=1)
        k = min(8, n_comp)
        comp_centroids = np.vstack(
            [centroids[comp_labels == c].mean(axis=0) for c in range(n_comp)]
        )
        comp_reps = [int(np.flatnonzero(comp_labels == c)[0]) for c in range(n_comp)]
        nbrs = NearestNeighbors(n_neighbors=k).fit(comp_centroids)
        distances, indices = nbrs.kneighbors(comp_centroids)
        g_rows, g_cols, g_weights = [], [], []
        for c_i in range(n_comp):
            for d, c_j in zip(distances[c_i], indices[c_i]):
                if c_i != c_j:
                    g_rows.append(c_i)
                    g_cols.append(int(c_j))
                    g_weights.append(float(d) + 1e-6)
        comp_graph = csr_matrix((g_weights, (g_rows, g_cols)), shape=(n_comp, n_comp))
        mst = minimum_spanning_tree(comp_graph).tocoo()
        extra_r, extra_c = [], []
        for c_i, c_j in zip(mst.row.tolist(), mst.col.tolist()):
            fi, fj = comp_reps[c_i], comp_reps[c_j]
            extra_r.extend((fi, fj))
            extra_c.extend((fj, fi))
        if extra_r:
            extra = coo_matrix(
                (np.ones(len(extra_r), dtype=np.int8), (extra_r, extra_c)),
                shape=(n_faces, n_faces),
            ).tocsr()
            adj = (adj + extra).tocsr()
        # Ensure complete connectivity even if KNN graph was disconnected.
        n_comp2, comp_labels2 = connected_components(csgraph=adj, directed=False)
        if n_comp2 > 1:
            reps = [int(np.flatnonzero(comp_labels2 == c)[0]) for c in range(n_comp2)]
            chain_r, chain_c = [], []
            for a, b in zip(reps[:-1], reps[1:]):
                chain_r.extend((a, b))
                chain_c.extend((b, a))
            adj = (
                adj
                + coo_matrix(
                    (np.ones(len(chain_r), dtype=np.int8), (chain_r, chain_c)),
                    shape=(n_faces, n_faces),
                ).tocsr()
            ).tocsr()
    return adj


def cluster_faces(
    features: np.ndarray,
    faces: np.ndarray,
    vertices: np.ndarray,
    *,
    num_clusters: int,
    method: str,
    seed: int,
) -> np.ndarray:
    n_faces = len(features)
    k = max(1, min(num_clusters, n_faces))
    if k == 1:
        return np.zeros(n_faces, dtype=np.int32)
    if method == "kmeans":
        raw_labels = KMeans(n_clusters=k, random_state=seed, n_init="auto").fit_predict(
            features
        )
    else:
        adj = build_face_adjacency(faces, vertices)
        raw_labels = AgglomerativeClustering(connectivity=adj, n_clusters=k).fit_predict(
            features
        )
    # Relabel deterministically as 0..cluster_count-1 in order of first appearance.
    mapping: dict[int, int] = {}
    out = np.empty(n_faces, dtype=np.int32)
    for i, label in enumerate(raw_labels.tolist()):
        if label not in mapping:
            mapping[label] = len(mapping)
        out[i] = mapping[label]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--num-clusters", type=int, required=True)
    parser.add_argument("--clustering", choices=("agglomerative", "kmeans"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    mesh = trimesh.load(str(args.mesh), force="mesh")
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices_norm = normalize_mesh_vertices(vertices)

    model = load_model(args.checkpoint)
    features = extract_face_features(model, vertices_norm, faces)
    labels = cluster_faces(
        features,
        faces,
        vertices_norm,
        num_clusters=args.num_clusters,
        method=args.clustering,
        seed=args.seed,
    )
    np.savez(args.output, vertices=vertices, faces=faces, labels=labels)


if __name__ == "__main__":
    main()
