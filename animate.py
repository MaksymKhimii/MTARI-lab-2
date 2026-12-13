"""
Анімація роботи PSO на 2D-функції Гріванка.
Ліва панель — уся область [-600, 600]², права — збільшений центр [-12, 12]²
(видно локальні мінімуми), знизу — графік збіжності gbest.

Запуск:  python animate.py   →  figures/pso_griewank_2d.gif, figures/snapshots_2d.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from pso import PSOConfig, run_pso, griewank

ITERS = 100
cfg = PSOConfig(d=2, n_particles=20, max_iter=ITERS, mode="clerc",
                chi=0.729, c1=2.05, c2=2.05, seed=2, record_positions=True)
res = run_pso(cfg)
P = np.array(res.positions)                   # (ITERS+1, N, 2)
hist = np.concatenate([[griewank(P[0]).min()], res.history])
gbest_path = []
best = np.inf
for t in range(len(P)):
    f = griewank(P[t])
    if f.min() < best:
        best, bx = f.min(), P[t][np.argmin(f)]
    gbest_path.append(bx.copy())
gbest_path = np.array(gbest_path)
print(f"2D: f* = {res.best_f:.3e} у точці {np.round(res.best_x, 4)}")


def grid(lim, n=300):
    a = np.linspace(-lim, lim, n)
    X, Y = np.meshgrid(a, a)
    Z = griewank(np.stack([X, Y], axis=-1))
    return X, Y, Z


Xf, Yf, Zf = grid(600)
Xz, Yz, Zz = grid(12)


def setup(fig_axes=None):
    fig = plt.figure(figsize=(10, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.3])
    a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    a1.contourf(Xf, Yf, Zf, 40, cmap="viridis")
    a1.set_title("Уся область [-600, 600]²")
    a2.contourf(Xz, Yz, Zz, 40, cmap="viridis")
    a2.set_title("Центр [-12, 12]² (локальні мінімуми)")
    for a in (a1, a2):
        a.set_aspect("equal")
        a.plot(0, 0, "w*", ms=12, mec="k")
    a2.set_xlim(-12, 12); a2.set_ylim(-12, 12)
    a3.set_yscale("log")
    a3.set_xlim(0, ITERS)
    a3.set_ylim(max(hist.min(), 1e-12) / 3, hist.max() * 3)
    a3.set_xlabel("Ітерація"); a3.set_ylabel("gbest f")
    a3.grid(alpha=0.3, which="both")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, a1, a2, a3


fig, a1, a2, a3 = setup()
sc1 = a1.scatter([], [], c="red", s=18, edgecolors="white", linewidths=0.5)
sc2 = a2.scatter([], [], c="red", s=25, edgecolors="white", linewidths=0.5)
g1, = a1.plot([], [], "y^", ms=9, mec="k")
g2, = a2.plot([], [], "y^", ms=10, mec="k")
line, = a3.plot([], [], "C1-", lw=2)
title = fig.suptitle("")


def update(t):
    sc1.set_offsets(P[t]); sc2.set_offsets(P[t])
    g1.set_data([gbest_path[t, 0]], [gbest_path[t, 1]])
    g2.set_data([gbest_path[t, 0]], [gbest_path[t, 1]])
    line.set_data(np.arange(t + 1), hist[:t + 1])
    title.set_text(f"PSO (Clerc) на функції Гріванка, d = 2 — ітерація {t},  gbest f = {hist[t]:.2e}")
    return sc1, sc2, g1, g2, line, title


anim = FuncAnimation(fig, update, frames=len(P), interval=150)
anim.save("figures/pso_griewank_2d.gif", writer=PillowWriter(fps=7), dpi=80)
plt.close(fig)

# статичні кадри для звіту (2 × 3: п'ять кадрів + графік збіжності)
shots = [0, 10, 30, 60, ITERS]
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for a, t in zip(axes.flat, shots):
    lim = 600 if t <= 10 else 12
    X, Y, Z = (Xf, Yf, Zf) if lim == 600 else (Xz, Yz, Zz)
    a.contourf(X, Y, Z, 40, cmap="viridis")
    a.scatter(P[t][:, 0], P[t][:, 1], c="red", s=18, edgecolors="white", linewidths=0.5)
    a.plot(0, 0, "w*", ms=12, mec="k")
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
    a.set_title(f"t = {t}  (область ±{lim}),  gbest f = {hist[t]:.1e}", fontsize=11)
a = axes.flat[5]
a.semilogy(np.arange(len(hist)), hist, "C1-", lw=2)
a.set_xlabel("Ітерація"); a.set_ylabel("gbest f"); a.set_title("Збіжність gbest", fontsize=11)
a.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("figures/snapshots_2d.png", dpi=130)
print("Збережено figures/pso_griewank_2d.gif і figures/snapshots_2d.png")
