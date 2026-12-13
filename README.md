# ЛР №2 — Particle Swarm Optimization (варіант 5, функція Гріванка)

Мінімізація f(x) = 1/4000·Σx_i² − Π cos(x_i/√i) + 1, x_i ∈ [-600, 600], d = 30.
Основний експеримент варіанта: констрікшн-фактор Клерка (χ = 0.729, c1 = c2 = 2.05)
проти класичного ω = 0.7, c1 = c2 = 1.5.

| Файл | Що робить |
|---|---|
| `pso.py` | алгоритм PSO: ω (const / лінійна / випадкова), χ, v_max, gbest / кільце |
| `main.py` | основний запуск: 10 прогонів для двох конфігурацій, виводить x* |
| `experiments.py` | усі експерименти → `results/summary.json`, `figures/conv_*.png` |
| `animate.py` | 2D-анімація рою → `figures/pso_griewank_2d.gif` |

```bash
pip install -r requirements.txt
python main.py
python experiments.py
python animate.py
```
