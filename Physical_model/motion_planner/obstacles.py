"""Axis-aligned obstacle boxes for planning (and later spatial NLoS).

中文职责：场景障碍物（AABB）；规划避障与后续直连可见性共用同一描述。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Physical_model import config


@dataclass(frozen=True)
class BoxObstacle:
    """Axis-aligned box in the x–y plane (z ignored for planning)."""
    """场景内轴对齐的长方体障碍物(暂时不考虑Z轴)"""
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    #inflate为向外扩展一圈
    def contains_xy(self, x: float, y: float, *, inflate: float = 0.0) -> bool:
        """中文简释：点是否落在膨胀后的盒子内。"""
        return (
            (self.xmin - inflate) <= x <= (self.xmax + inflate)
            and (self.ymin - inflate) <= y <= (self.ymax + inflate)
        )


def default_scene_obstacles(
    boxes: tuple[tuple[float, float, float, float], ...] | None = None,
) -> list[BoxObstacle]:
    """Build obstacles from config.OBSTACLE_BOXES_M (or an override).

    中文简释：从 config 读取 AABB 列表，供栅格与可见性共用。
    """
    raw = config.OBSTACLE_BOXES_M if boxes is None else boxes
    out: list[BoxObstacle] = []
    for xmin, xmax, ymin, ymax in raw:
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"invalid obstacle box: {(xmin, xmax, ymin, ymax)}")
        out.append(BoxObstacle(float(xmin), float(xmax), float(ymin), float(ymax)))
    return out


def point_in_obstacles(
    xy: np.ndarray | tuple[float, float],
    obstacles: list[BoxObstacle],
    *,
    inflate: float = 0.0,
) -> bool:
    """中文简释：平面点是否落入任一障碍（可带膨胀）。"""
    x, y = float(xy[0]), float(xy[1])
    return any(ob.contains_xy(x, y, inflate=inflate) for ob in obstacles)


def segment_hits_obstacle(
    p0: np.ndarray | tuple[float, float],
    p1: np.ndarray | tuple[float, float],
    obstacles: list[BoxObstacle],
    *,
    inflate: float = 0.0,
    n_samples: int = 32,
) -> bool:
    """Exact segment–AABB intersection in 2D (slab / Liang–Barsky).

    中文简释：用参数化 slab 裁剪精确判断线段是否穿过任一障碍盒，
    替代旧的等间隔采样，避免细缝/薄墙被漏检。``n_samples`` 仅为兼容保留。
    """
    a = np.asarray(p0, dtype=float).reshape(-1)[:2]
    b = np.asarray(p1, dtype=float).reshape(-1)[:2]
    d = b - a
    pad = float(inflate)

    for ob in obstacles:
        t0, t1 = 0.0, 1.0
        hit = True
        for axis, (lo, hi) in enumerate(
            ((ob.xmin - pad, ob.xmax + pad), (ob.ymin - pad, ob.ymax + pad))
        ):
            if abs(d[axis]) < 1e-12:
                if a[axis] < lo or a[axis] > hi:
                    hit = False
                    break
                continue
            ta = (lo - a[axis]) / d[axis]
            tb = (hi - a[axis]) / d[axis]
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(t0, ta)
            t1 = min(t1, tb)
            if t0 > t1:
                hit = False
                break
        if hit:
            return True
    return False
