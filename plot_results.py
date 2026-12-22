"""Кривые mean_reward двух запусков из логов TensorBoard.

    python3 plot_results.py
"""

from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUNS = {"baseline": "baseline (64 среды)", "num_envs_256": "num_envs_256 (256 сред)"}
LAST_ITER = 500  # сравнение на одинаковом числе итераций
COLORS = {"baseline": "#7a7a7a", "num_envs_256": "#1f6feb"}

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for name, label in RUNS.items():
    log = EventAccumulator(f"logs/{name}", size_guidance={"scalars": 0}).Reload()
    points = [p for p in log.Scalars("Training/mean_reward") if p.step <= LAST_ITER]
    x, y = [p.step for p in points], [p.value for p in points]
    ax.plot(x, y, label=label, color=COLORS[name], linewidth=1.5)
    marks = {s: round(v, 1) for s, v in zip(x, y) if s in (100, 250, 400)}
    print(f"{name}: шаг {x[-1]}, финал {y[-1]:.2f}, среднее за последние 50 {mean(y[-50:]):.2f}, по ходу {marks}")

ax.set(xlabel="Итерация PPO", ylabel="mean_reward", title="Награда при 64 и 256 параллельных средах")
ax.grid(alpha=0.25)
ax.legend(loc="lower right")
fig.savefig("learning_curves.png", dpi=150)
