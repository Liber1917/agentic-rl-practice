"""GRPO 最小模板的本地零成本自检（由 `grpo_template.py --self-test` 自动调用）。

完全离线运行：使用本地 Mock 对象模拟 PyTRIO 客户端，不联网、不消耗远端算力额度。
"""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytrio as trio


class _MockFuture:
    def __init__(self, value: Any) -> None:
        self._value = value
        self.awaited = False

    def result(self) -> Any:
        self.awaited = True
        return self._value


class _MockTokenizer:
    eos_token = "<|endoftext|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        return "|".join(f"{m['role']}:{m['content']}" for m in messages)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1, 2, 3, 4]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return r"\boxed{42}"


def run_self_test(mod: Any) -> None:
    def check_step_1() -> None:
        adv = mod.compute_group_advantages([1.0, 0.0, 1.0, 0.0])
        assert adv is not None and np.allclose(adv, [0.5, -0.5, 0.5, -0.5]), f"结果不符: {adv}"
        assert mod.compute_group_advantages([1.0, 1.0, 1.0]) is None, "全对时应返回 None（退化组）"
        assert mod.compute_group_advantages([0.0, 0.0, 0.0]) is None, "全错时应返回 None（退化组）"

    def check_step_2() -> None:
        datum = mod.build_grpo_datum(
            prompt_tokens=[1, 2, 3, 4],
            completion_tokens=[20, 21, 22],
            completion_logprobs=[-0.1, -0.2, -0.3],
            advantage=0.5,
        )
        assert isinstance(datum, trio.Datum)
        assert list(datum.model_input.to_ints()) == [1, 2, 3, 4, 20, 21]
        assert list(datum.loss_fn_inputs["target_tokens"].data) == [0, 0, 0, 20, 21, 22]
        assert np.allclose(datum.loss_fn_inputs["logprobs"].data, [0.0, 0.0, 0.0, -0.1, -0.2, -0.3])
        assert np.allclose(datum.loss_fn_inputs["advantages"].data, [0.0, 0.0, 0.0, 0.5, 0.5, 0.5])

    def check_step_3() -> None:
        call_count = {"sample": 0}

        class _MockSamplingClient:
            def sample(self, prompt: Any, num_samples: int, sampling_params: Any, return_text: bool = True) -> _MockFuture:
                call_count["sample"] += 1
                if call_count["sample"] == 1:
                    # 第 1 题：1 对 1 错 -> 正常组
                    seqs = [
                        SimpleNamespace(tokens=[10, 11], logprobs=[-0.4, -0.2], text=r"\boxed{42}"),
                        SimpleNamespace(tokens=[12, 13], logprobs=[-0.6, -0.3], text=r"\boxed{0}"),
                    ]
                else:
                    # 第 2 题：全对 -> 退化组（应跳过）
                    seqs = [
                        SimpleNamespace(tokens=[14, 15], logprobs=[-0.2, -0.1], text=r"\boxed{7}"),
                        SimpleNamespace(tokens=[16, 17], logprobs=[-0.3, -0.2], text=r"\boxed{7}"),
                    ]
                return _MockFuture(SimpleNamespace(sequences=seqs))

        class _MockTrainingClient:
            def __init__(self) -> None:
                self.sampler_created = False
                self.fwd_future: _MockFuture | None = None
                self.opt_future: _MockFuture | None = None
                self.datums_seen: list[trio.Datum] = []
                self.loss_fn_seen: str | None = None

            def save_weights_and_get_sampling_client(self) -> _MockSamplingClient:
                self.sampler_created = True
                return _MockSamplingClient()

            def forward_backward(self, datums: list[trio.Datum], loss_fn: str) -> _MockFuture:
                self.datums_seen = datums
                self.loss_fn_seen = loss_fn
                self.fwd_future = _MockFuture(SimpleNamespace(metrics={"loss_mean": -0.25}))
                return self.fwd_future

            def optim_step(self, adam_params: trio.AdamParams) -> _MockFuture:
                self.opt_future = _MockFuture(None)
                return self.opt_future

        client = _MockTrainingClient()
        batch_rows = [
            {"question": "Q1", "answer": "reasoning #### 42"},
            {"question": "Q2", "answer": "reasoning #### 7"},
        ]
        metrics = mod.grpo_train_step(
            training_client=client,
            tokenizer=_MockTokenizer(),
            batch_rows=batch_rows,
            sampling_params=trio.SamplingParams(max_tokens=16),
            adam_params=trio.AdamParams(learning_rate=4e-5),
            group_size=2,
            loss_fn="importance_sampling",
        )
        assert client.sampler_created, "每步必须先调用 save_weights_and_get_sampling_client()"
        assert len(client.datums_seen) == 2, f"退化组应跳过，预期 2 条 datum，实际 {len(client.datums_seen)}"
        assert client.loss_fn_seen == "importance_sampling"
        assert client.fwd_future is not None and client.fwd_future.awaited, "忘记调用 forward_backward().result()"
        assert client.opt_future is not None and client.opt_future.awaited, "忘记调用 optim_step().result()"
        assert np.isclose(metrics["reward"], 0.75)
        assert np.isclose(metrics["frac_degenerate"], 0.5)
        assert metrics["datums"] == 2
        assert np.isclose(metrics["loss_mean"], -0.25)

    checks = [
        ("Step 1 (组内相对优势 + 退化判断)", check_step_1),
        ("Step 2 (自回归右移 + Prompt 掩码)", check_step_2),
        ("Step 3 (On-Policy 训练闭环)", check_step_3),
    ]

    passed = 0
    print("=" * 56)
    print("GRPO 最小模板本地自检（离线零费用）")
    print("=" * 56)
    for label, fn in checks:
        try:
            fn()
            print(f"  [PASS] {label}")
            passed += 1
        except NotImplementedError as exc:
            print(f"  [TODO] {label} -> {exc}")
        except Exception as exc:
            print(f"  [FAIL] {label} -> {type(exc).__name__}: {exc}")

    print("-" * 56)
    print(f"进度：{passed}/{len(checks)} 步已通过。")
    if passed == len(checks):
        print("全部 3 步通过！现在可以执行 1 步冒烟测试：")
        print("  uv run python experiments/grpo/grpo_practice.py --steps 1 --batch-size 2 --group-size 2 --swanlab-mode disabled")
