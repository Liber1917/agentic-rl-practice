# agentic-rl-practice

参考 [datawhalechina/agentic-rl-lab](https://datawhalechina.github.io/agentic-rl-lab/) 进行的 Agentic RL 自学实践仓库。

环境与 lab 完全对齐：**Python 3.13 + uv**，训练与采样由远程 [PyTRIO](https://pytrio.com) 云端执行，实验记录用 [SwanLab](https://swanlab.cn)，**本地全程零 GPU**。

## 一键配置环境

```bash
bash scripts/setup.sh                        # 基础依赖 + 登录状态检查
bash scripts/setup.sh --extra alfworld       # 追加 ALFWorld/TEMPO/AgentOPSD 依赖
bash scripts/setup.sh --mirror               # 国内镜像加速 PyPI 下载
bash scripts/setup.sh --skip-check           # 只装依赖，跳过账号检查
```

脚本会依次：检查/安装 uv → `uv sync` 安装依赖（含 `torch` CPU 版）→ 校验 Python 与关键包版本 → 检查 PyTRIO / SwanLab 登录状态。可重复执行。

### 手动方式（与脚本等价）

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # 已装 uv 可跳过
uv sync
uv run trio login      # PyTRIO Key: https://pytrio.com/dashboard
uv run swanlab login   # SwanLab Key: https://swanlab.cn/space/~/settings#development
```

> 详细教程见 lab 的[环境配置与基础概念](https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/)。

## 需要的账号

| 服务 | 用途 | 注册地址 |
| --- | --- | --- |
| PyTRIO（免费） | 云端训练 / 采样，所有 RL 实验跑在它上面 | [pytrio.com](https://pytrio.com) |
| SwanLab | reward / loss 曲线等实验记录 | [swanlab.cn](https://swanlab.cn) |
| DeepSeek（可选） | Search-R1 章节的搜索 API | [platform.deepseek.com](https://platform.deepseek.com) |

密钥通过 `trio login` / `swanlab login` 保存在本机；脚本场景可复制 `.env.example` 为 `.env` 填写（已被 gitignore，切勿提交）。

## 验证安装

```bash
uv run python -c "from importlib.metadata import version; print(version('pytrio'), version('swanlab'))"
# 输出应为: 0.2.9 0.10.4

uv run python -c "import pytrio as trio; print(*trio.ServiceClient().get_supported_models(), sep='\n')"
# 能打印 Qwen/Qwen3.5-4B 等模型清单即连接成功（几乎不耗额度）
```

## 目录规划

实践代码按 lab 章节组织（对应关系见[文章目录](https://datawhalechina.github.io/agentic-rl-lab/)）：

```
experiments/     # 每章一个小目录：grpo/ dapo/ gspo/ search-r1/ ...
  <chapter>/
    *.py         # 实践脚本（从 lab 对应章节复现/改写）
    datasets/    # 运行时下载，已 gitignore
    outputs/     # 实验产物，已 gitignore
    swanlog/     # SwanLab 本地日志，已 gitignore
```
