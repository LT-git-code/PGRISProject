"""Matplotlib dual-panel demo: scene (left) + SNR (right).

Colors (Stage-4 brief):
  green  = p_true
  orange = p_plan
  blue   = illustrative beam cone (toward p_plan; NOT an EM pattern)

中文职责：Matplotlib 双栏动画：左 3D 场景，右 SNR 曲线。
输入：DemoFrame 列表；输出：Figure + FuncAnimation（或静态 preview PNG）。
在流程中的位置：pipeline 之后的可视化；不改变配相/信道逻辑。
注意：蓝色光锥仅示意（指向 p_plan），不是真实电磁波束图样。
几何复用自 Physical_model.geometry（AP/RIS）；墙体来自 motion_planner.obstacles。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from Physical_model.geometry import (
    get_ap_position,
    get_ris_center,
    get_ris_element_positions,
)
from Physical_model.motion_planner.obstacles import BoxObstacle, default_scene_obstacles

from Physical_model import config
from Experiment_script.demo.pipeline import DemoFrame, frames_to_arrays


def _box_obstacle_faces(
    ob: BoxObstacle,
    *,
    z_min: float = 0.0,
    z_max: float | None = None,
) -> list[list[np.ndarray]]:
    """Build the 6 faces of an axis-aligned wall box for Poly3DCollection.

    中文简释：把 2D AABB 挤出为 3D 墙体六面，供 Demo 绘制。
    """
    z0 = float(z_min)
    z1 = float(config.ROBOT_Z_M + 8.0 if z_max is None else z_max)
    x0, x1 = float(ob.xmin), float(ob.xmax)
    y0, y1 = float(ob.ymin), float(ob.ymax)
    # 8 corners
    c000 = np.array([x0, y0, z0])
    c100 = np.array([x1, y0, z0])
    c110 = np.array([x1, y1, z0])
    c010 = np.array([x0, y1, z0])
    c001 = np.array([x0, y0, z1])
    c101 = np.array([x1, y0, z1])
    c111 = np.array([x1, y1, z1])
    c011 = np.array([x0, y1, z1])
    return [
        [c000, c100, c110, c010],  # bottom
        [c001, c101, c111, c011],  # top
        [c000, c100, c101, c001],  # y = y0
        [c010, c110, c111, c011],  # y = y1
        [c000, c010, c011, c001],  # x = x0
        [c100, c110, c111, c101],  # x = x1
    ]


def _draw_obstacle_walls(ax3d: Any, obstacles: Sequence[BoxObstacle]) -> None:
    """Draw scene walls once (static). First wall gets the legend label."""
    for i, ob in enumerate(obstacles):
        faces = _box_obstacle_faces(ob)
        coll = Poly3DCollection(
            faces,
            alpha=0.35,
            facecolor="dimgray",
            edgecolor="black",
            linewidths=0.6,
            label="wall" if i == 0 else None,
        )
        ax3d.add_collection3d(coll)


def _beam_cone_mesh(
    apex: np.ndarray,
    aim: np.ndarray,
    radius: float,
    n_circle: int = 16,
) -> dict[str, np.ndarray]:
    """Stylized cone: apex at RIS, base around aim (demo only).

    中文简释：示意光锥网格（顶点 RIS，底面绕 aim=p_plan）；仅演示用。
    """
    apex = np.asarray(apex, dtype=float).reshape(3)
    aim = np.asarray(aim, dtype=float).reshape(3)
    axis = aim - apex
    nrm = float(np.linalg.norm(axis))
    if nrm < 1e-9:
        axis = np.array([0.0, 1.0, 0.0])
        nrm = 1.0
    axis = axis / nrm
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(axis, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    v /= np.linalg.norm(v)

    angles = np.linspace(0.0, 2.0 * np.pi, n_circle, endpoint=False)
    circle = aim + radius * (
        np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v
    )
    verts = np.vstack([apex.reshape(1, 3), circle])
    faces = np.array(
        [[0, i + 1, ((i + 1) % n_circle) + 1] for i in range(n_circle)]
    )
    return {"vertices": verts, "faces": faces}


def build_animation(
    frames: Sequence[DemoFrame],
) -> tuple[Figure, FuncAnimation, dict[str, Any]]:
    """Build FuncAnimation from precomputed DemoFrame list.

    meta['update'] is the frame drawer (also used for static preview).

    中文简释：构造双栏动画：绿=p_true、橙=p_plan、蓝=示意光锥；右侧 SNR 在 p_true 上评估。
    """
    if not frames:
        raise ValueError("frames must be non-empty")

    # 步骤1：堆叠序列 + 静态几何（AP/RIS/墙）；预计算指向 p_plan 的示意锥
    series = frames_to_arrays(frames)
    ap = get_ap_position()
    ris = get_ris_center()
    elems = get_ris_element_positions()
    obstacles = default_scene_obstacles()
    p_true = series["p_true"]
    p_plan = series["p_plan"]
    t_idx = series["t"]

    cones: list[dict[str, np.ndarray]] = []
    for i in range(len(frames)):
        dist = float(np.linalg.norm(p_plan[i] - ris))
        r = max(config.DEMO_BEAM_RADIUS_FRAC * max(dist, 1e-3), 0.3)
        cones.append(_beam_cone_mesh(ris, p_plan[i], r))

    # 步骤2：左 3D 场景静态层 + 右 SNR 轴
    fig = plt.figure(figsize=config.DEMO_FIGURE_SIZE)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)
    fig.suptitle(
        "Planner-assisted RIS demo (phi from p_plan, SNR on p_true)",
        fontsize=12,
    )

    _draw_obstacle_walls(ax3d, obstacles)

    # 画出 A* 使用的膨胀安全边界，便于肉眼确认轨迹没有进入墙体的 0.8 m 膨胀带。
    inflate = float(config.PLANNER_ROBOT_RADIUS_M)
    for i, ob in enumerate(obstacles):
        x0, x1 = float(ob.xmin) - inflate, float(ob.xmax) + inflate
        y0, y1 = float(ob.ymin) - inflate, float(ob.ymax) + inflate
        zc = 0.02
        ax3d.plot(
            [x0, x1, x1, x0, x0],
            [y0, y0, y1, y1, y0],
            [zc] * 5,
            c="darkorange",
            ls="--",
            lw=1.0,
            alpha=0.7,
            label="clearance" if i == 0 else None,
        )

    ax3d.plot(
        p_plan[:, 0],
        p_plan[:, 1],
        p_plan[:, 2],
        c="darkorange",
        ls="--",
        lw=1.2,
        alpha=0.85,
        label="p_plan path",
    )

    ax3d.scatter(
        elems[:, 0], elems[:, 1], elems[:, 2], c="steelblue", s=6, depthshade=False
    )
    ax3d.scatter(
        [ap[0]], [ap[1]], [ap[2]], c="purple", s=70, marker="^", label="AP"
    )
    ax3d.scatter(
        [ris[0]], [ris[1]], [ris[2]], c="navy", s=40, marker="s", label="RIS"
    )

    pad = 5.0
    xs = [float(ap[0]), float(p_true[:, 0].min()), float(p_true[:, 0].max())]
    ys = [0.0, float(p_true[:, 1].min()), float(p_true[:, 1].max())]
    for ob in obstacles:
        xs.extend([ob.xmin, ob.xmax])
        ys.extend([ob.ymin, ob.ymax])
    ax3d.set_xlim(min(xs) - pad, max(xs) + pad)
    ax3d.set_ylim(min(ys) - pad, max(ys) + pad)
    ax3d.set_zlim(0.0, max(12.0, float(ap[2]) + 2.0))
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.set_title("Scene (walls + illustrative beam)")

    (traj_line,) = ax3d.plot([], [], [], c="0.5", lw=1.5, label="p_true traj")
    (true_pt,) = ax3d.plot(
        [],
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=10,
        c="green",
        label="p_true",
    )
    (plan_pt,) = ax3d.plot(
        [],
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=8,
        c="darkorange",
        label="p_plan (now)",
    )
    beam_holder: list[Any] = [None]
    ax3d.legend(loc="upper left", fontsize=7)

    y_stack = np.concatenate(
        [series["snr_no_ris"], series["snr_ideal_ris"], series["snr_planner_ris"]]
    )
    (ln_nr,) = ax2d.plot([], [], c="C0", lw=1.5, label=config.PLOT_LABEL_NO_RIS)
    (ln_id,) = ax2d.plot([], [], c="C1", lw=1.6, label=config.PLOT_LABEL_IDEAL_RIS)
    (ln_pl,) = ax2d.plot([], [], c="C2", lw=1.6, label=config.PLOT_LABEL_PLANNER_RIS)
    vline = ax2d.axvline(t_idx[0], color="0.3", ls="--", lw=1.0, alpha=0.8)
    readouts = ax2d.text(
        0.98,
        0.97,
        "",
        transform=ax2d.transAxes,
        ha="right",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    ax2d.set_xlim(float(t_idx[0]), float(t_idx[-1]))
    ax2d.set_ylim(float(y_stack.min()) - 1.0, float(y_stack.max()) + 1.0)
    ax2d.set_xlabel("Time step")
    ax2d.set_ylabel("SNR (dB)")
    ax2d.set_title("SNR (eval on p_true)")
    ax2d.grid(True, ls="--", alpha=0.4)
    ax2d.legend(loc="lower left", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    n = len(frames)

    def _set_beam(i: int) -> None:
        if beam_holder[0] is not None:
            beam_holder[0].remove()
            beam_holder[0] = None
        mesh = cones[i]
        verts = mesh["vertices"]
        tris = [[verts[j] for j in face] for face in mesh["faces"]]
        coll = Poly3DCollection(
            tris,
            alpha=0.35,
            facecolor="dodgerblue",
            edgecolor="royalblue",
            linewidths=0.3,
        )
        ax3d.add_collection3d(coll)
        beam_holder[0] = coll

    # 步骤3：每帧更新 p_true/p_plan 位置、示意锥与 SNR 曲线
    def update(i: int):
        i = int(i) % n
        traj_line.set_data(p_true[: i + 1, 0], p_true[: i + 1, 1])
        traj_line.set_3d_properties(p_true[: i + 1, 2])
        true_pt.set_data([p_true[i, 0]], [p_true[i, 1]])
        true_pt.set_3d_properties([p_true[i, 2]])
        plan_pt.set_data([p_plan[i, 0]], [p_plan[i, 1]])
        plan_pt.set_3d_properties([p_plan[i, 2]])
        _set_beam(i)

        tt = t_idx[: i + 1]
        ln_nr.set_data(tt, series["snr_no_ris"][: i + 1])
        ln_id.set_data(tt, series["snr_ideal_ris"][: i + 1])
        ln_pl.set_data(tt, series["snr_planner_ris"][: i + 1])
        vline.set_xdata([t_idx[i], t_idx[i]])
        readouts.set_text(
            f"planner_ris {series['snr_planner_ris'][i]:.1f} dB\n"
            f"err {series['planner_pose_error_m'][i]:.2f} m"
        )
        return ()

    anim = FuncAnimation(
        fig, update, frames=n, interval=1000.0 / config.DEMO_FPS, blit=False
    )
    update(0)
    return fig, anim, {"n": n, "series": series, "update": update}


def save_preview_png(
    frames: Sequence[DemoFrame],
    out_path: str | Path,
    *,
    frame_index: int | None = None,
) -> Path:
    """Save a static mid-run preview (demo_preview.png).

    中文简释：保存静态预览图（默认取中间帧）。
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, anim, meta = build_animation(frames)
    idx = len(frames) // 2 if frame_index is None else int(frame_index)
    update_fn: Callable[[int], Any] = meta["update"]
    update_fn(idx)
    fig.savefig(out, dpi=config.DEMO_DPI)
    # Keep `anim` referenced until after save to avoid Matplotlib warning.
    del anim
    plt.close(fig)
    return out
