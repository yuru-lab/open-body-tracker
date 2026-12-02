"""Hand pass for hand models (v0.5.0): 21 points per hand, 2D in image pixels and 3D in metres.

Per frame, after the person model: the person model's rough hand points (its 42 hand rows) give each hand a square
crop of 2.0 x the hand's extent, resized to 140 x 140. The hand model (obt-hand-*.onnx, the same backbone with its own
head) sees right hands only, so a left hand crop is mirrored before and its output mirrored back. Its 3D is relative to
the wrist in the hand crop's ray frame; it is turned into camera axes as the body is (open_body_tracker.geometry) and
placed at the body's wrist, so the hands share the body's origin.

A hand is skipped when the body's wrist score is under `min_wrist_score` (the wrist is out of view or hidden). The
hand points' own scores are the SimCC peak logits: low for blurred or tiny hands, but they do not tell hidden fingers
from visible ones (the model always predicts every finger).

Rigid fingers (v0.5.1, on by default): the hand model predicts each point on its own, so a hidden or blurred hand can
come out with fingers of the wrong length. The pipeline keeps the predicted bone directions and rebuilds the hand from
the wrist with fixed bone lengths: BONE_LENGTHS (the median of the training labels) times one scale per hand, estimated
from the frames and kept within SCALE_RANGE. The 2D bones are shortened, never lengthened, where they are longer than
the 3D bone can look in the image.

Hand size from the body (v0.5.2, on by default): the hand model's own guess of a hand's size in metres is poor (on
EgoExo4D hands came out ~13% too small, and the size wandered by ~13% within a recording). The person model's skeleton is
rigid, so its forearm (elbow to wrist) is steady; the hand scale is FOREARM_TO_HAND x that forearm length (both hands
share it, as the body's left and right lengths are shared). body_scale=False goes back to the hand's own estimate.
"""
import cv2
import numpy as np

from .geometry import ray_to_camera
from .smoothing import OneEuro

SIDES = ("right", "left")  # order of the person model's hand rows
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = {"thumb": ("tip", "ip", "mcp", "cmc")}  # per finger, tip first; the others: tip, dip, pip, mcp
NAMES = tuple(f"{f}_{j}" for f in FINGERS for j in JOINTS.get(f, ("tip", "dip", "pip", "mcp"))) + ("wrist",)
WRIST = len(NAMES) - 1
EDGES = [(4 * f + k, 4 * f + k + 1) for f in range(5) for k in range(3)] + [(4 * f + 3, WRIST) for f in range(5)]
BODY_WRIST = {"right": 10, "left": 9}  # COCO rows of the person model
BODY_ELBOW = {"right": 8, "left": 7}
PARENT = [p for f in range(5) for p in (4 * f + 1, 4 * f + 2, 4 * f + 3, WRIST)]  # bone k: point k -> PARENT[k]
OUTWARD = [k for f in range(5) for k in (4 * f + 3, 4 * f + 2, 4 * f + 1, 4 * f)]  # wrist to tips
# metres, bone k (point k to PARENT[k]); medians over the 106,664 training hand labels (SAM 3D Body hand decoder)
BONE_LENGTHS = np.array([0.0237, 0.0325, 0.0304, 0.0378, 0.0195, 0.0232, 0.0362, 0.0798, 0.0206, 0.0245, 0.0402,
                         0.0780, 0.0201, 0.0247, 0.0363, 0.0725, 0.0180, 0.0185, 0.0279, 0.0696], np.float32)
SCALE_RANGE = (0.85, 1.2)
# hand scale (x BONE_LENGTHS) per metre of the body's forearm: median over the training hand labels, SAM 3D Body hand
# decoder hand against the body teacher's forearm on the same person
FOREARM_TO_HAND = 4.0
PROJECTED_SLACK = 1.2  # a 2D bone may be at most this times the longest image length its 3D bone can have
INPUT, CONTEXT = 140, 2.0
CENTRE = (INPUT / 2, INPUT / 2)


def rigid_hand(xyz, scale):
    """(21, 3) wrist-relative points -> the same bone directions with lengths BONE_LENGTHS * scale."""
    out = np.zeros_like(xyz)
    out[WRIST] = xyz[WRIST]
    for k in OUTWARD:
        d = xyz[k] - xyz[PARENT[k]]
        n = float(np.linalg.norm(d))
        out[k] = out[PARENT[k]] + (d / n if n > 1e-9 else 0.0) * BONE_LENGTHS[k] * scale
    return out


def hand_scale(xyz):
    """One scale per hand from its predicted bone lengths (median ratio to BONE_LENGTHS), within SCALE_RANGE."""
    lengths = np.linalg.norm(xyz[:20] - xyz[PARENT], axis=1)
    return float(np.clip(np.median(lengths / BONE_LENGTHS), *SCALE_RANGE))


def forearm_scale(body_xyz, side):
    """Hand scale from the body's forearm (elbow to wrist, metres), within SCALE_RANGE."""
    forearm = float(np.linalg.norm(body_xyz[BODY_WRIST[side]] - body_xyz[BODY_ELBOW[side]]))
    return float(np.clip(FOREARM_TO_HAND * forearm, *SCALE_RANGE))


def cap_2d(xy, xyz):
    """Shorten 2D bones that are longer than their (rigid) 3D bone can look: pixels per metre at the hand from the
    longer 2D / 3D bone ratios (bones nearly parallel to the image), then each bone capped at PROJECTED_SLACK x that x
    its 3D length; the points beyond a shortened bone move with it."""
    lengths3 = np.linalg.norm(xyz[:20] - xyz[PARENT], axis=1)
    offsets = xy[:20] - xy[PARENT]
    lengths2 = np.linalg.norm(offsets, axis=1)
    per_metre = float(np.percentile(lengths2 / np.maximum(lengths3, 1e-6), 80))
    limit = PROJECTED_SLACK * per_metre * lengths3
    factor = np.where(lengths2 > limit, limit / np.maximum(lengths2, 1e-6), 1.0)
    out = xy.copy()
    for k in OUTWARD:
        out[k] = out[PARENT[k]] + offsets[k] * factor[k]
    return out


def hand_affine(points):
    """(21, 2) image points -> 2x3 affine from the image to the 140 x 140 hand crop (square, 2.0 x the extent)."""
    lo, hi = points.min(0), points.max(0)
    extent = max(float((hi - lo).max()), 8.0)
    scale = INPUT / (extent * CONTEXT)
    cx, cy = (lo + hi) / 2
    return np.array([[scale, 0, INPUT / 2 - scale * cx], [0, scale, INPUT / 2 - scale * cy]], np.float32)


class HandPass:
    def __init__(self, session, smoothing=True, min_wrist_score=3.0, rigid=True, body_scale=True):
        """session: an onnxruntime session of an obt-hand-*.onnx file. rigid: fixed finger lengths; body_scale: hand
        size from the body's forearm, else from the hand's own points (see above)."""
        self.session, self.min_wrist_score, self.rigid, self.body_scale = session, min_wrist_score, rigid, body_scale
        self.filters = {side: dict(xy=OneEuro(0.65, 0.006), xyz=OneEuro(0.65, 0.5)) for side in SIDES} if smoothing else None
        self.scale = {side: None for side in SIDES}

    def reset(self, side=None):
        for s in SIDES if side is None else (side,):
            self.scale[s] = None
            if self.filters:
                for f in self.filters[s].values():
                    f.reset()

    def __call__(self, rgb, hand_points, body_score, body_xyz, focal=None, now=0.0):
        """hand_points (2, 21, 2) image px from the person model, body_score (23,), body_xyz (23, 3) metres (the pose's
        final origin and axes) -> {"right": dict or None, "left": dict or None}; each dict has xy (21, 2) image px,
        score (21,), xyz (21, 3) metres in the body's frame (wrist at the body's wrist) and box [x, y, w, h]."""
        height, width = rgb.shape[:2]
        out, crops, jobs = {side: None for side in SIDES}, [], []
        for i, side in enumerate(SIDES):
            if body_score[BODY_WRIST[side]] < self.min_wrist_score:
                self.reset(side)
                continue
            matrix = hand_affine(hand_points[i])
            flags = cv2.INTER_AREA if matrix[0, 0] < 1 else cv2.INTER_LINEAR
            patch = cv2.warpAffine(rgb, matrix, (INPUT, INPUT), flags=flags, borderValue=(0, 0, 0))
            crops.append(patch[:, ::-1] if side == "left" else patch)
            jobs.append((side, matrix))
        if not crops:
            return out
        batch = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32)
        xy, score, xyz = self.session.run(["xy", "score", "xyz"], {"crop": batch})
        for (side, matrix), p, s, z in zip(jobs, xy, score, xyz):
            p, z = p.copy(), z.copy()
            if side == "left":  # mirrored back
                p[:, 0] = INPUT - 1 - p[:, 0]
                z[:, 0] = -z[:, 0]
            inverse = cv2.invertAffineTransform(matrix)
            p = p @ inverse[:, :2].T + inverse[:, 2]
            z = ray_to_camera(z, inverse, width, height, focal, centre=CENTRE)
            if self.filters:
                p, z = self.filters[side]["xy"](p, now), self.filters[side]["xyz"](z, now)
            if self.rigid:  # after the filter, so the lengths stay exact
                observed = forearm_scale(body_xyz, side) if self.body_scale else hand_scale(z)
                previous = self.scale[side]
                self.scale[side] = observed if previous is None else 0.9 * previous + 0.1 * observed
                z = rigid_hand(z, self.scale[side])
                p = cap_2d(p, z)
            x0, y0 = inverse[:, 2]
            box = [float(x0), float(y0), INPUT * float(inverse[0, 0]), INPUT * float(inverse[1, 1])]
            out[side] = dict(xy=p, score=s, xyz=z + body_xyz[BODY_WRIST[side]], box=box)
        return out
