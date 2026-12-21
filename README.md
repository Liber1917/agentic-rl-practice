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
experiments/                 # 每章一个小目录：grpo/ dapo/ gspo/ search-r1/ ...
  <chapter>/
    *.py                     # 实践脚本（从 lab 对应章节复现/改写）
    datasets/                # 运行时下载，已 gitignore
    outputs/                 # 实验产物，已 gitignore
    swanlog/                 # SwanLab 本地日志，已 gitignore
third_party/
  pytrio-skill/              # Git Submodule：PyTRIO 官方 Skill 文档与精简示例
```

## PyTRIO 参考示例与文档（Git Submodule）

本仓库通过 Git Submodule 引入了上游 [SwanHubX/pytrio-skill](https://github.com/SwanHubX/pytrio-skill)，方便直接对照阅读 PyTRIO 的最小示例与专题说明。

### 拉取与更新

```bash
# 首次克隆时一并拉取子模块
git clone --recursive <本仓库地址>

# 若已普通克隆，补拉子模块
git submodule update --init --recursive

# 后续同步上游最新版本
git submodule update --remote third_party/pytrio-skill
```

### 推荐阅读入口

| 目的 | 路径 |
| --- | --- |
| 最小 API 骨架（SFT 全链路） | [`third_party/pytrio-skill/skills/pytrio-skill/examples/quickstart_sft.py`](third_party/pytrio-skill/skills/pytrio-skill/examples/quickstart_sft.py) |
| 全部示例与专题总索引 | [`third_party/pytrio-skill/skills/pytrio-skill/references/doc-index.md`](third_party/pytrio-skill/skills/pytrio-skill/references/doc-index.md) |
| PyTRIO 核心规则速览 | [`third_party/pytrio-skill/skills/pytrio-skill/SKILL.md`](third_party/pytrio-skill/skills/pytrio-skill/SKILL.md) |
| GRPO 专题说明与示例 | [`grpo.md`](third_party/pytrio-skill/skills/pytrio-skill/references/grpo.md) · [`grpo-gsm8k.py`](third_party/pytrio-skill/skills/pytrio-skill/examples/grpo-gsm8k.py) |

> **版本提示**：本仓库当前锁定 `pytrio==0.2.9`；上游示例中的个别参数（如 `quickstart_sft.py` 的 `display_name` / `description`）需要 `pytrio>=0.2.12`，用于理解流程完全不受影响，直接运行时按锁定版本略作调整即可。

## 致谢与第三方开源声明

- 实验路线与章节内容参考自 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab)。
- `third_party/pytrio-skill/` 以 Git Submodule 方式引用自 [SwanHubX/pytrio-skill](https://github.com/SwanHubX/pytrio-skill)，版权归 **Emotion Machine (Beijing) Technology Co., Ltd.** 所有，遵循 **MIT License**（完整许可与版权声明见 [`third_party/pytrio-skill/LICENSE`](third_party/pytrio-skill/LICENSE)）。
