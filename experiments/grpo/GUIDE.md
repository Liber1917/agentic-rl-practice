# GRPO 最小复现指南（3 步手搓版）

- **纯净模板**：`grpo_template.py` — 原版空白模板（3 处 TODO 均未填），适合开源分享。
- **工作副本**：`grpo_practice.py` — 你个人手写与运行的实现版本（已保留你的 Step 1 代码），平时只改这个文件即可。
- **自检文件**：`test_grpo.py` — 离线零成本测试，由 `--self-test` 触发，不占主文件篇幅。

---

## 常用命令切换（在 `/home/agentic-rl-practice` 根目录执行）

| 场景 | 命令 |
| :--- | :--- |
| **本地零成本自检**（写完一步测一步） | `uv run python experiments/grpo/grpo_practice.py --self-test` |
| **1 步冒烟测试**（关 SwanLab） | `uv run python experiments/grpo/grpo_practice.py --steps 1 --batch-size 2 --group-size 2 --swanlab-mode disabled` |
| **正式训练 + 云端 SwanLab** | `uv run python experiments/grpo/grpo_practice.py --steps 10 --batch-size 4 --group-size 8 --swanlab-mode online` |
| **正式训练 + 本地离线 SwanLab** | `uv run python experiments/grpo/grpo_practice.py --steps 10 --batch-size 4 --group-size 8 --swanlab-mode offline` |
| **切换 PPO loss 对比** | 上述命令加上 `--loss-fn ppo` |

---

## 3 步手写路线

### Step 1：组内相对优势（`compute_group_advantages`，约 5 行）
- 公式：`mean_reward = sum(rewards) / len(rewards)`，`advantages = [r - mean_reward for r in rewards]`。
- 若整组全对或全错（`all(a == 0.0 for a in advantages)`），返回 `None` 跳过。
- 参考：`/home/agentic-rl-lab/experiments/grpo/01-demo-sync.py` 第 403–411、620–622 行。

### Step 2：自回归右移与 Prompt 掩码（`build_grpo_datum`，约 10 行）
- `observation_len = len(prompt_tokens) - 1`
- `input_tokens = prompt_tokens + completion_tokens[:-1]`
- `target_tokens`、`padded_logprobs`、`padded_advantages` 前 `observation_len` 位填 `0` / `0.0`，后面接回答部分。
- 封装成 `trio.Datum`（`target_tokens` 用 `int64`，`logprobs` 和 `advantages` 用 `float32`）。
- 参考：`01-demo-sync.py` 第 416–446 行。

### Step 3：On-Policy 训推闭环（`grpo_train_step`，约 15 行）
1. 每步先调 `training_client.save_weights_and_get_sampling_client()` 冻结当前权重作为 old policy。
2. 对每道题调用已写好的 `sample_group(...)` → Step 1 算 advantage（为 `None` 则计入 `n_degenerate` 跳过）→ Step 2 构造 `datums`。
3. `datums` 非空时调用 `training_client.forward_backward(datums, loss_fn=loss_fn)` 与 `training_client.optim_step(adam_params)`，用 `.result()` 等待完成。
4. 返回 `{"reward": ..., "frac_degenerate": ..., "datums": ..., "loss_mean": ...}`。
- 参考：`01-demo-sync.py` 第 594–676 行。
