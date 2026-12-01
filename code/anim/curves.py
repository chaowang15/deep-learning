"""Section 8: keyframe interpolation curves (NumPy) and the figure. Under a second.

    python curves.py      # -> assets/3d-animation/curves.png
"""
import numpy as np


def hermite(p0, p1, m0, m1, s):
    """Cubic Hermite on s in [0, 1]: values p0, p1 and slopes m0, m1 (per unit s)."""
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)


def bezier(p0, p1, p2, p3, s):
    """Cubic Bezier; the same curve as hermite(p0, p3, 3 (p1 - p0), 3 (p3 - p2), s)."""
    u = 1 - s
    return u ** 3 * p0 + 3 * u * u * s * p1 + 3 * u * s * s * p2 + s ** 3 * p3


def sample_keys(times, values, t, mode="catmull"):
    """Evaluate a 1D animation channel with keys (times, values) at times t.
    mode: 'step', 'linear', 'catmull' (Hermite with Catmull-Rom tangents)."""
    times, values = np.asarray(times, float), np.asarray(values, float)
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[i], times[i + 1]
    s = np.clip((t - t0) / (t1 - t0), 0, 1)
    if mode == "step":
        return values[i]
    if mode == "linear":
        return (1 - s) * values[i] + s * values[i + 1]
    # Catmull-Rom slope at key k: (v[k+1] - v[k-1]) / (t[k+1] - t[k-1]); one-sided at the ends
    slope = np.gradient(values, times)
    dt = t1 - t0
    return hermite(values[i], values[i + 1], slope[i] * dt, slope[i + 1] * dt, s)


if __name__ == "__main__":
    from figstyle import C, plt, save

    s = np.linspace(0, 1, 200)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.1))
    ax[0].plot(s, s, color=C["ref"], label="线性")
    ax[0].plot(s, bezier(0, 0, 1, 1, s), color=C["lbs"], label="缓入缓出（两端斜率 0）")
    ax[0].plot(s, bezier(0, 0, 0.6, 1, s), color=C["dqs"], label="缓入（起点斜率 0）")
    ax[0].plot(s, bezier(0, 0.4, 1.25, 1, s), color=C["aux"], label="控制点超出 1：过冲")
    ax[0].set_xlabel("段内的归一化时间 s")
    ax[0].set_ylabel("插值参数")
    ax[0].set_title("两个关键帧之间：时间曲线决定“快慢”", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    kt, kv = [0, 1, 2, 3.5, 4], [0, 40, 10, 60, 55]
    t = np.linspace(0, 4, 400)
    for mode, col, lab in [("step", C["ref"], "阶梯（STEP）"), ("linear", C["gt"], "线性"),
                           ("catmull", C["lbs"], "三次 Hermite（Catmull-Rom 切线）")]:
        ax[1].plot(t, sample_keys(kt, kv, t, mode), color=col, label=lab)
    ax[1].plot(kt, kv, "o", color="#202124", ms=5, label="关键帧")
    ax[1].set_xlabel("时间（秒）")
    ax[1].set_ylabel("某个通道的值（如肘关节角度）")
    ax[1].set_title("一条动画曲线：多个关键帧", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "curves.png")
