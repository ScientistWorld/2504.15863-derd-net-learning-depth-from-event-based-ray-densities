"""Disparity Space Image (DSI) construction from events and camera poses.

This is the EMVS / MC-EMVS ray-density representation the DERD-Net paper
takes as input (Sec. 3.1): every event is back-projected as a ray from the
camera centre at the event time, the ray is intersected with D depth planes
of a reference (virtual) camera, and each intersection votes bilinearly into
the voxel grid D x H x W. For a stereo rig the left and right DSIs are built
in the same reference view and fused voxel-wise with the harmonic mean.

The released DERD-Net DSIs (MVSEC indoor_flying1, 10.5 s - 20.7 s) are used
by `data/validate_dsi_generator.py` to pick the conventions below (event
window, pose direction, plane spacing / order) and to check the match.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch

from data.mvsec_io import Events, Poses, StereoCalib


@dataclass
class DSIConfig:
    depth_min: float = 1.0
    depth_max: float = 6.5
    num_planes: int = 100
    # Conventions below are the ones that reproduce the DSIs released by the
    # DERD-Net authors (volume correlation 0.99, see data/dsi_generator_validation.json):
    # planes linear in depth from 1 m (plane 0) to 6.5 m (plane 99), 1 s of events
    # centred on the reference time, left-camera reference view with the rectified
    # projection intrinsics and no rectification rotation, harmonic-mean fusion.
    spacing: str = "linear"  # "linear" or "inverse" (uniform in 1/z)
    near_first: bool = True  # plane 0 is depth_min
    width: int = 346
    height: int = 260
    span_s: float = 1.0
    window: str = "centered"  # centered | trailing | leading (relative to the reference time)
    pose_cam_to_world: bool = True  # pose messages give T_world_cam
    right_extrinsic_inverse: bool = True  # T_left_right = inv(T_cn_cnm1)
    rectified_reference: bool = False  # apply the left rectification rotation to the reference view
    reference_intrinsics: str = "P"  # "P" (rectified projection) or "K" (raw intrinsics)
    fusion: str = "harmonic"

    def to_dict(self) -> dict:
        return asdict(self)

    def plane_depths(self) -> np.ndarray:
        i = np.arange(self.num_planes, dtype=np.float64) / (self.num_planes - 1)
        if self.spacing == "inverse":
            z = 1.0 / (1.0 / self.depth_min + i * (1.0 / self.depth_max - 1.0 / self.depth_min))
        elif self.spacing == "linear":
            z = self.depth_min + i * (self.depth_max - self.depth_min)
        else:
            raise ValueError(self.spacing)
        return z if self.near_first else z[::-1].copy()

    def window_bounds(self, t_ref: float) -> tuple[float, float]:
        if self.window == "centered":
            return t_ref - 0.5 * self.span_s, t_ref + 0.5 * self.span_s
        if self.window == "trailing":
            return t_ref - self.span_s, t_ref
        if self.window == "leading":
            return t_ref, t_ref + self.span_s
        raise ValueError(self.window)


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """(N,4) quaternions x,y,z,w -> (N,3,3) rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


class PoseInterpolator:
    """Linear / normalised-quaternion interpolation of camera-to-world poses."""

    def __init__(self, poses: Poses, *, cam_to_world: bool, device: torch.device) -> None:
        p = np.asarray(poses.p, dtype=np.float64)
        q = np.asarray(poses.q, dtype=np.float64)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        if not cam_to_world:
            R = quat_to_rot(torch.as_tensor(q)).numpy()
            Rt = np.transpose(R, (0, 2, 1))
            p = -np.einsum("nij,nj->ni", Rt, p)
            q = rot_to_quat(torch.as_tensor(Rt)).numpy()
        q = _same_hemisphere(q)
        self.t = torch.as_tensor(poses.t, dtype=torch.float64, device=device)
        self.p = torch.as_tensor(p, dtype=torch.float64, device=device)
        self.q = torch.as_tensor(q, dtype=torch.float64, device=device)

    def at(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = times.to(torch.float64)
        idx = torch.searchsorted(self.t, t).clamp(1, self.t.shape[0] - 1)
        t0, t1 = self.t[idx - 1], self.t[idx]
        a = ((t - t0) / (t1 - t0).clamp_min(1e-9)).clamp(0.0, 1.0).unsqueeze(-1)
        p = self.p[idx - 1] * (1 - a) + self.p[idx] * a
        q = self.q[idx - 1] * (1 - a) + self.q[idx] * a
        return quat_to_rot(q), p

    def covers(self, t0: float, t1: float) -> bool:
        return float(self.t[0]) <= t0 and t1 <= float(self.t[-1])


def _same_hemisphere(q: np.ndarray) -> np.ndarray:
    q = q.copy()
    for i in range(1, q.shape[0]):
        if float(np.dot(q[i], q[i - 1])) < 0:
            q[i] = -q[i]
    return q


def rot_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) -> (N,4) x,y,z,w (numerically safe branch selection)."""
    Rn = R.detach().cpu().numpy()
    out = np.empty((Rn.shape[0], 4))
    for i, m in enumerate(Rn):
        tr = np.trace(m)
        if tr > 0:
            s = np.sqrt(tr + 1.0) * 2
            w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
        out[i] = (x, y, z, w)
    return torch.as_tensor(out, dtype=R.dtype, device=R.device)


def undistort_lut(K: np.ndarray, D: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalised (x, y) ray coordinates for every raw pixel of an equidistant-distortion camera."""
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=-1)[None]
    norm = cv2.fisheye.undistortPoints(pts, K, D)[0]
    return norm.reshape(height, width, 2)


class StereoDSIBuilder:
    def __init__(self, calib: StereoCalib, poses: Poses, cfg: DSIConfig, device: torch.device, chunk: int = 32768) -> None:
        self.cfg = cfg
        self.device = device
        self.chunk = chunk
        self.interp = PoseInterpolator(poses, cam_to_world=cfg.pose_cam_to_world, device=device)
        W, H = cfg.width, cfg.height
        self.lut = {
            "left": torch.as_tensor(undistort_lut(calib.left.K, calib.left.D, W, H), dtype=torch.float64, device=device),
            "right": torch.as_tensor(undistort_lut(calib.right.K, calib.right.D, W, H), dtype=torch.float64, device=device),
        }
        T_rl = calib.T_right_left
        T_lr = np.linalg.inv(T_rl) if cfg.right_extrinsic_inverse else T_rl
        self.extr = {
            "left": torch.eye(4, dtype=torch.float64, device=device),
            "right": torch.as_tensor(T_lr, dtype=torch.float64, device=device),
        }
        Kv = calib.left.P[:, :3] if cfg.reference_intrinsics == "P" else calib.left.K
        self.fx, self.fy, self.cx, self.cy = float(Kv[0, 0]), float(Kv[1, 1]), float(Kv[0, 2]), float(Kv[1, 2])
        self.R_rect = torch.as_tensor(
            calib.left.R_rect if cfg.rectified_reference else np.eye(3), dtype=torch.float64, device=device
        )
        self.depths = torch.as_tensor(cfg.plane_depths(), dtype=torch.float64, device=device)

    def reference_pose(self, t_ref: float) -> tuple[torch.Tensor, torch.Tensor]:
        R, p = self.interp.at(torch.tensor([t_ref], dtype=torch.float64, device=self.device))
        return R[0], p[0]

    def camera_dsi(self, ev: Events, camera: str, t_ref: float) -> torch.Tensor:
        cfg = self.cfg
        D, H, W = cfg.num_planes, cfg.height, cfg.width
        grid = torch.zeros(D * H * W, dtype=torch.float32, device=self.device)
        if len(ev) == 0:
            return grid.view(D, H, W)
        R_wr, p_wr = self.reference_pose(t_ref)
        R_rw = self.R_rect @ R_wr.T
        t_rw = -(R_rw @ p_wr)
        E = self.extr[camera]
        lut = self.lut[camera]
        Z = self.depths.view(1, -1)
        plane_offset = (torch.arange(D, device=self.device, dtype=torch.int64) * (H * W)).view(1, -1)
        for s in range(0, len(ev), self.chunk):
            x = torch.as_tensor(ev.x[s : s + self.chunk].astype(np.int64), device=self.device)
            y = torch.as_tensor(ev.y[s : s + self.chunk].astype(np.int64), device=self.device)
            t = torch.as_tensor(ev.t[s : s + self.chunk], device=self.device)
            n = lut[y, x]  # (N,2)
            d_cam = torch.cat([n, torch.ones_like(n[:, :1])], dim=1)  # (N,3)
            R_we, p_we = self.interp.at(t)
            R_wc = R_we @ E[:3, :3]
            p_wc = (R_we @ E[:3, 3]) + p_we
            d = (R_rw @ R_wc @ d_cam.unsqueeze(-1)).squeeze(-1)  # (N,3)
            o = (R_rw @ p_wc.unsqueeze(-1)).squeeze(-1) + t_rw  # (N,3)
            dz = d[:, 2:3]
            ok_ray = dz.abs() > 1e-9
            lam = (Z - o[:, 2:3]) / torch.where(ok_ray, dz, torch.ones_like(dz))
            X = o[:, 0:1] + lam * d[:, 0:1]
            Y = o[:, 1:2] + lam * d[:, 1:2]
            u = (self.fx * X / Z + self.cx).to(torch.float32)
            v = (self.fy * Y / Z + self.cy).to(torch.float32)
            u0 = torch.floor(u)
            v0 = torch.floor(v)
            valid = ok_ray & (lam > 0) & (u0 >= 0) & (v0 >= 0) & (u0 <= W - 2) & (v0 <= H - 2)
            fu = u - u0
            fv = v - v0
            base = plane_offset + v0.to(torch.int64) * W + u0.to(torch.int64)
            base = base[valid]
            fu = fu[valid]
            fv = fv[valid]
            grid.index_add_(0, base, (1 - fu) * (1 - fv))
            grid.index_add_(0, base + 1, fu * (1 - fv))
            grid.index_add_(0, base + W, (1 - fu) * fv)
            grid.index_add_(0, base + W + 1, fu * fv)
        return grid.view(D, H, W)

    def build(self, events: dict[str, Events], t_ref: float) -> dict[str, torch.Tensor]:
        t0, t1 = self.cfg.window_bounds(t_ref)
        out = {cam: self.camera_dsi(ev.window(t0, t1), cam, t_ref) for cam, ev in events.items()}
        if "left" in out and "right" in out:
            a, b = out["left"], out["right"]
            if self.cfg.fusion == "harmonic":
                s = a + b
                out["fused"] = torch.where(s > 0, 2 * a * b / s.clamp_min(1e-12), torch.zeros_like(s))
            elif self.cfg.fusion == "min":
                out["fused"] = torch.minimum(a, b)
            elif self.cfg.fusion == "arithmetic":
                out["fused"] = 0.5 * (a + b)
            else:
                raise ValueError(self.cfg.fusion)
        return out


def adaptive_threshold_mask(dsi: np.ndarray, filter_size: int, c_value: float, max_confidence: float) -> np.ndarray:
    """MC-EMVS / DERD-Net pixel selection: adaptive Gaussian threshold on the max-ray-count map."""
    confidence = np.max(dsi, axis=0)
    norm_max = max(float(np.max(confidence)), float(max_confidence))
    scaled = np.around(confidence * 255.0 / max(norm_max, 1e-6)).astype("uint8")
    return cv2.adaptiveThreshold(
        scaled, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, int(filter_size), float(c_value)
    ).astype(bool)
