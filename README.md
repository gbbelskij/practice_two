# practice_two

Практика 2: самостоятельный эксперимент с обучением PandaPickCube (PPO, MuJoCo Playground). Проверяю, как число параллельных сред влияет на награду и Success Rate.

- [hypothesis.md](hypothesis.md): гипотеза, записанная до запуска
- [report.md](report.md): результаты и вывод
- `logs/`: конфиги, логи TensorBoard, чекпоинты и вывод инференса

## Запуск

Окружение такое же, как в Practice_1.

```bash
python3 train.py --exp_name baseline
python3 train.py --num_envs 256 --exp_name num_envs_256
python3 inference.py --checkpoint logs/num_envs_256/model_500.pt --episodes 10
python3 plot_results.py
```

Код обучения и инференса взят из Practice_1. В `train.py` добавлена фиксация seed PyTorch, чтобы запуск можно было повторить.
