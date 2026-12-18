"""GRPO 最小复现工作副本（供个人手写实现；原版纯净模板保留在 grpo_template.py）。

保留内容：PyTRIO 远程训推、SwanLab 实验记录、GSM8K 读取与提示词拼接（已写好，无需改动）。
你要手写：仅 3 个 GRPO 最核心的函数（Step 1 ~ Step 3，合计约 25 行代码）。

常用命令（在 /home/agentic-rl-practice 根目录执行）：
1. 本地零成本自检（不联网、不花钱，写完一步测一步）：
   uv run python experiments/grpo/grpo_practice.py --self-test

2. 1 步极低成本冒烟测试（关掉 SwanLab）：
   uv run python experiments/grpo/grpo_practice.py --steps 1 --batch-size 2 --group-size 2 --swanlab-mode disabled

3. 正式运行并上传 SwanLab（可切 --loss-fn ppo 或 --swanlab-mode offline）：
   uv run python experiments/grpo/grpo_practice.py --steps 10 --batch-size 4 --group-size 8 --swanlab-mode online
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset
import numpy as np
import pytrio as trio
import swanlab


# ============================================================================
# 基础超参数（固定细节放这里，避免命令行参数过长）
# ============================================================================

BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_RANK = 32
MAX_TOKENS = 512
TEMPERATURE = 1.0
TOP_P = 1.0
LEARNING_RATE = 4e-5
SEED = 42
SWANLAB_PROJECT = "agentic-rl-practice-grpo"

QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
FEWSHOT_PREFIX = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out and number all the letters: "
            "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9. "
            "There are three r's. \\boxed{3}"
        ),
    },
]


# ============================================================================
# 已写好的任务胶水（GSM8K、打分、采样、SwanLab —— 无需手动修改）
# ============================================================================


def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")


def extract_gsm8k_answer(answer_text: str) -> str:
    match = re.search(r"####\s*(.+)", answer_text)
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {answer_text!r}")
    return normalize_answer(match.group(1))


def grade_answer(response: str, ground_truth: str) -> float:
    """从回答中提取最后一个 \\boxed{...} 与标准答案比对：答对 1.0，答错 0.0。"""
    matches = re.findall(r"\\boxed\{([^}]+)\}", response)
    if not matches:
        return 0.0
    return 1.0 if normalize_answer(matches[-1]) == normalize_answer(ground_truth) else 0.0


def build_prompt(tokenizer: Any, question: str) -> list[int]:
    messages = [*FEWSHOT_PREFIX, {"role": "user", "content": question + QUESTION_SUFFIX}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text, add_special_tokens=False)


def sample_group(
    sampling_client: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    ground_truth: str,
    sampling_params: trio.SamplingParams,
    group_size: int,
) -> list[dict[str, Any]]:
    """调用 PyTRIO 对同一道题采样 group_size 个回答，返回每条的 tokens / logprobs / reward。"""
    result = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    ).result()

    samples: list[dict[str, Any]] = []
    for seq in result.sequences:
        text = seq.text if seq.text is not None else tokenizer.decode(seq.tokens, skip_special_tokens=True)
        samples.append(
            {
                "tokens": list(seq.tokens),
                "logprobs": [float(v) for v in seq.logprobs],
                "reward": grade_answer(text, ground_truth),
            }
        )
    return samples


# ============================================================================
# Step 1（必写，约 5 行）：GRPO 核心 —— 组内相对优势 + 退化组判断
# ============================================================================


def compute_group_advantages(rewards: list[float]) -> list[float] | None:
    """根据同一道题 G 个回答的 reward，计算组内相对优势 A_i = r_i - mean(r)。

    要求：
    1. 算组内均值 mean_reward = sum(rewards) / len(rewards)
    2. 算每条回答的 advantage = r - mean_reward
    3. 如果组内所有 advantage 都是 0.0（全对或全错，没有相对信号），返回 None 表示跳过该题；
       否则返回 advantages 列表。
    """
    mean_reward = sum(rewards) / len(rewards)
    advantage = [r - mean_reward for r in rewards] # 不写归一化
    if all(a == 0.0 for a in advantage):
        return None
    return advantage


# ============================================================================
# Step 2（必写，约 10 行）：LLM RL 核心 —— 自回归右移对齐与 Prompt 掩码
# ============================================================================


def build_grpo_datum(
    prompt_tokens: list[int],
    completion_tokens: list[int],
    completion_logprobs: list[float],
    advantage: float,
) -> trio.Datum:
    """将单条回答拼成 PyTRIO 所需的 Datum（只对回答 token 做强化学习，屏蔽 prompt）。

    对齐公式：
      observation_len   = len(prompt_tokens) - 1
      input_tokens      = prompt_tokens + completion_tokens[:-1]
      target_tokens     = [0] * observation_len + completion_tokens
      padded_logprobs   = [0.0] * observation_len + completion_logprobs
      padded_advantages = [0.0] * observation_len + [advantage] * len(completion_tokens)

    返回：
      trio.Datum(
          model_input=trio.ModelInput.from_ints(input_tokens),
          loss_fn_inputs={
              "target_tokens": np.asarray(target_tokens, dtype=np.int64),
              "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
              "advantages": np.asarray(padded_advantages, dtype=np.float32),
          },
      )
    """
    observation_len = len(prompt_tokens) - 1 #  1 2 3 4 5
    input_tokens = prompt_tokens + completion_tokens[:-1] # 除了最后一个token都在输入中
    target_tokens = [0] * observation_len + completion_tokens # 前面prompte的token不参与loss计算，0占位
    padded_logprobs = [0.0] * observation_len + completion_logprobs # log计算
    padded_advantages = [0.0] * observation_len + [advantage] * len(completion_tokens) # advantage计算
    return trio.Datum(
        model_input = trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs = {
            "target_tokens": np.asarray(target_tokens, dtype=np.int64), # 与sdk不一样
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )


# ============================================================================
# Step 3（必写，约 15 行）：On-Policy RL 闭环 —— 冻结旧策略 -> 采样 -> 更新
# ============================================================================


def grpo_train_step(
    training_client: Any,
    tokenizer: Any,
    batch_rows: Any,
    sampling_params: trio.SamplingParams,
    adam_params: trio.AdamParams,
    group_size: int,
    loss_fn: str,
) -> dict[str, float | int | None]:
    """执行 1 步完整的 GRPO 训练，返回该步监控指标字典。

    按顺序完成 4 件事：
    1. 用当前最新权重导出采样器（冻结为 old policy）：
       sampling_client = training_client.save_weights_and_get_sampling_client()
    2. 遍历 batch_rows 里的每道题 row：
       - prompt_tokens = build_prompt(tokenizer, row["question"])
       - ground_truth  = extract_gsm8k_answer(row["answer"])
       - 调用 sample_group(...) 得到本组 samples，记录均值 reward
       - 调用 Step 1 的 compute_group_advantages([s["reward"] for s in samples])
       - 若返回 None，退化计数 n_degenerate += 1 并 continue
       - 否则遍历 (sample, adv)，调用 Step 2 的 build_grpo_datum(...) 加入 datums
    3. 若 datums 非空，提交远端更新并等待完成：
       fwd_bwd_future = training_client.forward_backward(datums, loss_fn=loss_fn)
       optim_future   = training_client.optim_step(adam_params)
       loss_mean      = fwd_bwd_future.result().metrics.get("loss_mean")
       optim_future.result()
    4. 返回指标字典：
       {
           "reward": mean_reward,               # 本 batch 各题平均 reward 的均值
           "frac_degenerate": frac_degenerate,  # 退化题目占比 n_degenerate / len(prompt_rewards)
           "datums": len(datums),               # 进入训练的有效回答条数
           "loss_mean": loss_mean,              # 未更新时为 None
       }
    """
    sampling_client = training_client.save_weights_and_get_sampling_client()
    datums: list[trio.Datum] = []
    prompt_mean_rewards: list[float] = []
    n_degenerate = 0

    for row in batch_rows: # 遍历每道题
        prompt_tokens = build_prompt(tokenizer, row["question"])
        ground_truth = extract_gsm8k_answer(row["answer"])
        samples = sample_group(sampling_client, tokenizer, prompt_tokens, ground_truth, sampling_params, group_size)
        prompt_rewards = [s["reward"] for s in samples]
        prompt_mean_rewards.append(np.mean(prompt_rewards))
        group_advantages = compute_group_advantages(prompt_rewards) # 计算每道题的advantage
        if (group_advantages is None):
            n_degenerate += 1
            continue
        else:
            for sample, adv in zip(samples, group_advantages):
                datums.append(build_grpo_datum(prompt_tokens, sample["tokens"], sample["logprobs"], adv))
    if datums:
        fwd_bwd_future = training_client.forward_backward(datums, loss_fn=loss_fn)
        optim_future = training_client.optim_step(adam_params)
        loss_mean = fwd_bwd_future.result().metrics.get("loss_mean")
        optim_future.result()
    else:
        loss_mean = None
    return {
        "reward": np.mean(prompt_mean_rewards) if prompt_mean_rewards else 0.0,
        "frac_degenerate": n_degenerate / len(batch_rows),
        "datums": len(datums),
        "loss_mean": loss_mean,
    }


# ============================================================================
# 入口：精简命令行参数 + PyTRIO / SwanLab 运行框架（已写好）
# ============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO 最小复现工作副本")
    parser.add_argument("--self-test", action="store_true", help="本地零成本自检（不连网、不花钱）")
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "offline", "local", "disabled"),
        default="online",
        help="SwanLab 模式：online 上传云端 / offline 离线可同步 / local 仅本地 / disabled 关闭",
    )
    parser.add_argument("--steps", type=int, default=10, help="训练步数")
    parser.add_argument("--batch-size", type=int, default=4, help="每步题目数")
    parser.add_argument("--group-size", type=int, default=8, help="每题采样回答数 G")
    parser.add_argument(
        "--loss-fn",
        choices=("importance_sampling", "ppo"),
        default="importance_sampling",
        help="PyTRIO 内置 RL loss",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> None:
    np.random.seed(SEED)
    train_data = load_dataset("openai/gsm8k", "main", split="train")
    run_name = f"grpo-min-{args.loss_fn.replace('_', '-')}-steps{args.steps}"

    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(base_model=BASE_MODEL, rank=LORA_RANK)
    tokenizer = training_client.get_tokenizer()

    stop = list(dict.fromkeys([t for t in (tokenizer.eos_token, "<|im_end|>") if t]))
    sampling_params = trio.SamplingParams(max_tokens=MAX_TOKENS, temperature=TEMPERATURE, top_p=TOP_P, stop=stop)
    adam_params = trio.AdamParams(learning_rate=LEARNING_RATE)

    swanlab_run = None
    if args.swanlab_mode != "disabled":
        swanlab_run = swanlab.init(
            project=SWANLAB_PROJECT,
            name=run_name,
            mode=args.swanlab_mode,
            config={
                "base_model": BASE_MODEL,
                "lora_rank": LORA_RANK,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "group_size": args.group_size,
                "loss_fn": args.loss_fn,
                "learning_rate": LEARNING_RATE,
            },
            log_dir=str(Path(__file__).resolve().parent / "swanlog"),
        )

    try:
        for step in range(args.steps):
            indices = [(step * args.batch_size + i) % len(train_data) for i in range(args.batch_size)]
            metrics = grpo_train_step(
                training_client=training_client,
                tokenizer=tokenizer,
                batch_rows=train_data.select(indices),
                sampling_params=sampling_params,
                adam_params=adam_params,
                group_size=args.group_size,
                loss_fn=args.loss_fn,
            )

            if swanlab_run is not None:
                log_data = {k: v for k, v in metrics.items() if v is not None}
                swanlab.log(log_data, step=step)

            loss_text = "n/a" if metrics["loss_mean"] is None else f"{metrics['loss_mean']:.4f}"
            print(
                f"Step {step:2d} | reward: {metrics['reward']:.3f} | "
                f"degenerate: {metrics['frac_degenerate']:.0%} | "
                f"datums: {metrics['datums']} | loss_mean: {loss_text}"
            )

        weights = training_client.save_weights_for_sampler(name=run_name).result()
        print(f"Saved weights: {run_name} -> {weights.path}")
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.self_test:
        from test_grpo import run_self_test

        run_self_test(sys.modules[__name__])
    else:
        main(cli_args)
