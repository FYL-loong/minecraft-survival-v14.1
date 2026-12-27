# Harvest v14.1 — 在 Minecraft 里活过一天

付裕龙（524030910061）· 人工智能理论及应用 · 大作业二 · **最终版**

在 MineRL 0.4.4 的 `MineRLSurviveDay-v0` 环境（128×128 画面、动作重复 1）中，从清晨活到第二天（24000 游戏刻）的完全自定义策略。

## 结果

- 课程固定十种子：**10/10 存活，8/10 取得木镐和木剑**，中位存活 23,999 刻。
- 12 个新世界迁移验证：全部存活并做出双工具。
- 10 局回放见 `results/replay/`，总览看板见 `results/dashboard.html`。

## 目录结构

```
submission.py     评测唯一入口（agent(observation, env) -> action）
weights/          15 个权重
code/             完整源码（含 hunt/detector.pt、timber/reach.pt、wildlife2/verify.pt 及训练脚本）
results/          十种子结果、三基线、回放、看板、台账
report.pdf        项目报告
pre.pptx          课堂展示 PPT
experiments.md    版本演进与失败分析（v14.1 / v15 / v16a / v16b / v14.2）
requirements.txt  依赖清单
install_compat.py MineRL 0.4.4 与 numpy≥1.24 的兼容补丁
```

## 复现

### 方式一：按助教评测方式（课程 v1.2.0 目录）

保留课程目录的 `survive_day/` 和 `mc_rl/tasks.py`，把 `submission.py`、`weights/` 复制到根目录，把 `code/` 内全部文件按相对路径合并到根目录（保留 `hunt/detector.pt`、`timber/reach.pt`、`wildlife2/verify.pt` 的位置）。然后：

```bash
OMP_NUM_THREADS=1 python -B -c "from submission import agent; print(callable(agent), agent.pov_size)"
OMP_NUM_THREADS=1 xvfb-run -a python -B -c "from submission import agent; from survive_day.eval import evaluate,write_report; write_report(evaluate(agent),'policy.json')"
```

### 方式二：独立推理包（自包含）

独立推理包（代码 + 18 权重 + `survive_day/`，可直接运行）在 HF 模型仓库：<https://huggingface.co/FREEELON/minecraft-survival-v14.1>。

### 环境

Linux / WSL2 · Python 3.8 · JDK 8 · MineRL 0.4.4（课程提供 wheel，勿从 PyPI 装）· PyTorch 2.4.1（CPU 即可）。

```bash
python -m pip install -r requirements.txt
python install_compat.py        # 仅 numpy ≥ 1.24 需要
```

## 版本演进

最终版本为 **v14.1**。v15（岸边搜索+延后合成）、v16a（黑暗区挖坑）、v16b（渡水兜底）、v14.2（方向感知渡水）均为实验候选，实测对比与失败分析见 [experiments.md](experiments.md)。
