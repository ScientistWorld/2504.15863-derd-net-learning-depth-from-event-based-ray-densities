"""Readers for the public MVSEC ROS1 bags (events, poses, depth) without ROS.

Only `rosbags` and numpy are needed. Event arrays are decoded straight from
the ROS1 wire format (dvs_msgs/EventArray), which is much faster than
building one Python object per event.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json

import numpy as np
from rosbags.highlevel import AnyReader

# dvs_msgs/Event: uint16 x, uint16 y, time ts (uint32 sec, uint32 nsec), bool polarity
EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("sec", "<u4"), ("nsec", "<u4"), ("p", "u1")])
assert EVENT_DTYPE.itemsize == 13

LEFT_EVENTS = "/davis/left/events"
RIGHT_EVENTS = "/davis/right/events"
LEFT_POSE = "/davis/left/pose"
LEFT_DEPTH = "/davis/left/depth_image_raw"


@dataclass
class Events:
    x: np.ndarray  # uint16
    y: np.ndarray  # uint16
    t: np.ndarray  # float64, seconds (ROS time)

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def window(self, t0: float, t1: float) -> "Events":
        i0, i1 = np.searchsorted(self.t, [t0, t1])
        return Events(self.x[i0:i1], self.y[i0:i1], self.t[i0:i1])


@dataclass
class Poses:
    t: np.ndarray  # (N,) seconds
    p: np.ndarray  # (N,3) camera position in world
    q: np.ndarray  # (N,4) orientation quaternion x,y,z,w (camera -> world)


@dataclass
class Depths:
    t: np.ndarray  # (N,) seconds
    depth: np.ndarray  # (N,H,W) float32 metres, NaN where invalid


def _stamp(stamp: object) -> float:
    sec = getattr(stamp, "sec", getattr(stamp, "secs", 0))
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0))
    return float(sec) + float(nsec) * 1e-9


def _decode_event_array(raw: bytes) -> np.ndarray:
    buf = memoryview(raw)
    off = 12  # header.seq + header.stamp
    (n_frame,) = np.frombuffer(buf, "<u4", 1, off)
    off += 4 + int(n_frame)
    off += 8  # height, width
    (count,) = np.frombuffer(buf, "<u4", 1, off)
    off += 4
    return np.frombuffer(buf, EVENT_DTYPE, int(count), off)


def read_events(bag: Path, topic: str, *, check: bool = True) -> Events:
    xs, ys, ts = [], [], []
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise ValueError(f"{topic} not in {bag}: {sorted({c.topic for c in reader.connections})}")
        checked = not check
        for conn, _, raw in reader.messages(connections=conns):
            ev = _decode_event_array(raw)
            if not checked and len(ev):
                checked = True
                try:
                    msg = reader.deserialize(raw, conn.msgtype)
                except Exception as exc:  # message type not registered: skip the cross-check
                    print(f"[mvsec_io] skipped EventArray cross-check: {exc}", flush=True)
                else:
                    ref = msg.events[0]
                    got = ev[0]
                    same = (
                        int(ref.x) == int(got["x"])
                        and int(ref.y) == int(got["y"])
                        and abs(_stamp(ref.ts) - (float(got["sec"]) + float(got["nsec"]) * 1e-9)) < 1e-9
                        and len(msg.events) == len(ev)
                    )
                    if not same:
                        raise RuntimeError("raw EventArray decoding disagrees with rosbags deserialisation")
            if len(ev) == 0:
                continue
            xs.append(ev["x"].copy())
            ys.append(ev["y"].copy())
            ts.append(ev["sec"].astype(np.float64) + ev["nsec"].astype(np.float64) * 1e-9)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    t = np.concatenate(ts)
    order = np.argsort(t, kind="stable")
    return Events(x[order], y[order], t[order])


def read_poses(bag: Path, topic: str = LEFT_POSE) -> Poses:
    ts, ps, qs = [], [], []
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise ValueError(f"{topic} not in {bag}")
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            pose = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose
            ts.append(_stamp(msg.header.stamp))
            ps.append([pose.position.x, pose.position.y, pose.position.z])
            qs.append([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
    t = np.asarray(ts, dtype=np.float64)
    order = np.argsort(t)
    return Poses(t[order], np.asarray(ps, dtype=np.float64)[order], np.asarray(qs, dtype=np.float64)[order])


def _image_to_depth(msg: object) -> np.ndarray:
    enc = str(getattr(msg, "encoding", "")).lower()
    h, w = int(msg.height), int(msg.width)
    raw = bytes(msg.data)
    if enc in {"32fc1", "32fc"}:
        d = np.frombuffer(raw, dtype="<f4").reshape(h, w).copy()
    elif enc in {"16uc1", "mono16"}:
        d = np.frombuffer(raw, dtype="<u2").reshape(h, w).astype(np.float32) / 1000.0
    else:
        raise ValueError(f"unsupported depth encoding {enc!r}")
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def read_depth(bag: Path, topic: str = LEFT_DEPTH, *, stamps_only: bool = False) -> Depths:
    ts, ds = [], []
    with AnyReader([Path(bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise ValueError(f"{topic} not in {bag}")
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            ts.append(_stamp(msg.header.stamp))
            if not stamps_only:
                ds.append(_image_to_depth(msg))
    t = np.asarray(ts, dtype=np.float64)
    order = np.argsort(t)
    depth = np.stack(ds)[order] if ds else np.zeros((len(t), 0, 0), np.float32)
    return Depths(t[order], depth)


def topic_summary(bag: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    with AnyReader([Path(bag)]) as reader:
        for c in reader.connections:
            out[c.topic] = {"type": c.msgtype, "count": int(c.msgcount)}
        out["_bag"] = {"start_s": reader.start_time * 1e-9, "end_s": reader.end_time * 1e-9}
    return out


@dataclass
class CameraCalib:
    K: np.ndarray  # 3x3 intrinsics of the raw (distorted) camera
    D: np.ndarray  # 4 equidistant distortion coefficients
    R_rect: np.ndarray  # 3x3 rectification rotation
    P: np.ndarray  # 3x4 rectified projection
    T_cam_imu: np.ndarray  # 4x4


@dataclass
class StereoCalib:
    left: CameraCalib
    right: CameraCalib
    T_right_left: np.ndarray  # 4x4, maps points in the left camera frame to the right camera frame


CALIB_JSON = Path(__file__).resolve().parent / "mvsec_calib_indoor_flying.json"


def read_calib(path: Path = CALIB_JSON) -> StereoCalib:
    """Read the indoor_flying stereo calibration (JSON copy of the public camchain yaml)."""
    data = json.loads(Path(path).read_text())

    def cam(c: dict) -> CameraCalib:
        fx, fy, cx, cy = c["intrinsics"]
        return CameraCalib(
            K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
            D=np.asarray(c["distortion_coeffs"], dtype=np.float64),
            R_rect=np.asarray(c["rectification_matrix"], dtype=np.float64),
            P=np.asarray(c["projection_matrix"], dtype=np.float64),
            T_cam_imu=np.asarray(c["T_cam_imu"], dtype=np.float64),
        )

    return StereoCalib(cam(data["cam0"]), cam(data["cam1"]), np.asarray(data["cam1"]["T_cn_cnm1"], dtype=np.float64))
