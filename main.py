"""
Основний запуск ЛР №2, варіант 5: мінімізація функції Гріванка (d = 30) методом PSO.
Порівнюються класичне ω і констрікшн-фактор Клерка; 10 прогонів (seed 0..9).

Запуск:  python main.py
"""
import numpy as np
from pso import PSOConfig, run_pso

CONFIGS = {
    "Класичне ω = 0.7, c1 = c2 = 1.5": PSOConfig(mode="classic", w=0.7, c1=1.5, c2=1.5),
    "Clerc χ = 0.729, c1 = c2 = 2.05": PSOConfig(mode="clerc", chi=0.729, c1=2.05, c2=2.05),
}

if __name__ == "__main__":
    print("Функція Гріванка, d = 30, x_i ∈ [-600, 600], N = 40, 1000 ітерацій")
    for name, base in CONFIGS.items():
        runs = []
        for s in range(10):
            base.seed = s
            runs.append(run_pso(base))
        f = np.array([r.best_f for r in runs])
        b = runs[int(np.argmin(f))]
        print(f"\n{name}")
        print(f"  f по прогонах: {' '.join(f'{v:.4f}' for v in f)}")
        print(f"  best = {f.min():.3e}   mean ± std = {f.mean():.4f} ± {f.std():.4f}")
        print(f"  оцінок f за прогін = {b.n_evals},  середній час = {np.mean([r.time_s for r in runs]):.3f} с")
        print(f"  x* (найкращий прогін, seed = {int(np.argmin(f))}):")
        xs = b.best_x
        for i in range(0, len(xs), 6):
            print("   " + "  ".join(f"x{j + 1:<2}={xs[j]: .1e}" for j in range(i, min(i + 6, len(xs)))))
