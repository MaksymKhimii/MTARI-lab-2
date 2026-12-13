"""
Експерименти ЛР №2 (варіант 5, функція Гріванка).
Кожна конфігурація — 10 незалежних прогонів (seed = 0..9).

Запуск:  python experiments.py
Результати: results/summary.json, графіки — figures/*.png
"""
import json
import os
from dataclasses import replace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pso import PSOConfig, run_pso

SEEDS = range(10)
TIME_REPEATS = 3       # час міряємо кілька разів і беремо мінімум (менше впливу навантаження ПК)
TARGET = 1e-3          # поріг «успіху»: найближчий локальний мінімум має f ≈ 0.0074, тож f < 1e-3 — басейн глобального
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

CLASSIC = PSOConfig(mode="classic", w=0.7, c1=1.5, c2=1.5)
CLERC = PSOConfig(mode="clerc", chi=0.729, c1=2.05, c2=2.05)


def run_many(cfg: PSOConfig):
    runs = [run_pso(replace(cfg, seed=s)) for s in SEEDS]
    times = [np.mean([r.time_s for r in runs])]
    for _ in range(TIME_REPEATS - 1):
        times.append(np.mean([run_pso(replace(cfg, seed=s)).time_s for s in SEEDS]))
    f = np.array([r.best_f for r in runs])
    hist = np.array([r.history for r in runs])
    # перша ітерація, на якій best-so-far < TARGET (None, якщо не досягнуто)
    hit = [int(np.argmax(h < TARGET)) + 1 if (h < TARGET).any() else None for h in hist]
    hit_ok = [h for h in hit if h is not None]
    best_run = runs[int(np.argmin(f))]
    return {
        "best": float(f.min()), "mean": float(f.mean()), "std": float(f.std()),
        "median": float(np.median(f)), "worst": float(f.max()),
        "success": int((f < TARGET).sum()),
        "iter_to_target": float(np.mean(hit_ok)) if hit_ok else None,
        "evals": runs[0].n_evals,
        "time": float(min(times)),
        "best_x": best_run.best_x.tolist(),
        "all_f": f.tolist(),
    }, hist


def fmt(s):
    return (f"best={s['best']:.2e}  mean={s['mean']:.4f}±{s['std']:.4f}  "
            f"оцінок={s['evals']}  час={s['time']:.3f}c")


def conv_plot(curves: dict, title: str, fname: str, xmax=None):
    plt.figure(figsize=(7, 4))
    lo = max(min(np.median(h, axis=0).min() for h in curves.values()) / 30, 1e-9)
    for label, hist in curves.items():
        med = np.median(hist, axis=0)
        q1, q3 = np.percentile(hist, [25, 75], axis=0)
        it = np.arange(1, len(med) + 1)
        line, = plt.semilogy(it, med, label=label, lw=1.8)
        plt.fill_between(it, np.maximum(q1, lo), np.maximum(q3, lo),
                         color=line.get_color(), alpha=0.15)
    plt.xlabel("Ітерація")
    plt.ylabel("best-so-far f (медіана, 10 прогонів)")
    plt.title(title)
    plt.ylim(bottom=lo)
    if xmax:
        plt.xlim(0, xmax)
    plt.grid(alpha=0.3, which="both")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/{fname}", dpi=150)
    plt.close()


def experiment(name, configs: dict, title, fname, xmax=None):
    print(f"\n=== {name} ===")
    out, curves = {}, {}
    for label, cfg in configs.items():
        s, h = run_many(cfg)
        out[label] = s
        curves[label] = h
        print(f"  {label:<34} {fmt(s)}")
    conv_plot(curves, title, fname, xmax)
    return out


if __name__ == "__main__":
    summary = {}

    # 1. Основний експеримент варіанта: Clerc vs класичне ω, d = 30
    summary["main"] = experiment(
        "Clerc vs класичне ω (d = 30)",
        {"класичне ω=0.7, c1=c2=1.5": CLASSIC,
         "Clerc χ=0.729, c1=c2=2.05": CLERC},
        "Гріванк, d = 30: констрікшн-фактор vs класичне ω",
        "conv_main.png")

    # 2. Вплив інерції ω (класична схема, c1=c2=1.5)
    summary["w"] = experiment(
        "Вплив ω",
        {f"ω = {w}": replace(CLASSIC, w=w) for w in (0.4, 0.6, 0.7, 0.8, 0.9)},
        "Вплив інерції ω (c1=c2=1.5, d=30)", "conv_w.png")

    # 3. Вплив c1/c2 (класична схема, ω = 0.7)
    summary["c"] = experiment(
        "Вплив c1/c2",
        {f"c1={a}, c2={b}": replace(CLASSIC, c1=a, c2=b)
         for a, b in ((1.0, 2.0), (1.5, 1.5), (2.0, 1.0))},
        "Вплив c1/c2 (ω=0.7, d=30)", "conv_c.png")

    # 4. Розмір рою (Clerc)
    summary["swarm"] = experiment(
        "Розмір рою",
        {f"N = {n}": replace(CLERC, n_particles=n) for n in (20, 40, 80)},
        "Розмір рою (Clerc, d=30)", "conv_swarm.png")

    # 5. Початкові позиції (Clerc): уся область vs несиметрична ініціалізація
    summary["init"] = experiment(
        "Початкові позиції",
        {"старт у [-600, 600]": CLERC,
         "старт у [300, 600] (оптимум поза роєм)": replace(CLERC, init_lb=300, init_ub=600)},
        "Вплив початкових позицій (Clerc, d=30)", "conv_init.png")

    # 6. Динамічна інерція ω(t)
    summary["wsched"] = experiment(
        "Схеми інерції",
        {"ω = 0.7 (const)": CLASSIC,
         "ω: 0.9 → 0.4 (лінійно)": replace(CLASSIC, w_schedule="linear"),
         "ω ∈ U[0.4, 0.9] (випадкова)": replace(CLASSIC, w_schedule="random")},
        "Динамічна інерція ω(t) (c1=c2=1.5, d=30)", "conv_wsched.png")

    # 7. Обмеження швидкості v_max (класична схема)
    summary["vmax"] = experiment(
        "Обмеження швидкості",
        {"без v_max": CLASSIC,
         **{f"v_max = {k}·(ub−lb)": replace(CLASSIC, vmax_frac=k) for k in (0.1, 0.2, 0.5)}},
        "Обмеження швидкості v_max (ω=0.7, d=30)", "conv_vmax.png", xmax=400)

    # 8. Топологія сусідства (Clerc)
    summary["topology"] = experiment(
        "Топологія",
        {"gbest (повна)": CLERC,
         "lbest, кільце k=1 (2 сусіди)": replace(CLERC, topology="ring", ring_k=1),
         "lbest, кільце k=2 (4 сусіди)": replace(CLERC, topology="ring", ring_k=2)},
        "Топологія сусідства (Clerc, d=30)", "conv_topology.png")

    with open("results/summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("\nЗбережено results/summary.json і figures/*.png")
