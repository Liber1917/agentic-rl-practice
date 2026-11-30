#!/usr/bin/env bash
# agentic-rl-practice 一键环境配置
# 环境对齐 datawhalechina/agentic-rl-lab：Python 3.13 + uv，torch 为 CPU 版，
# 训练与采样由远程 PyTRIO 执行，全程本地零 GPU。
#
# 用法:
#   bash scripts/setup.sh                      # 安装基础依赖并检查登录状态
#   bash scripts/setup.sh --extra alfworld     # 追加 ALFWorld/TEMPO/AgentOPSD 依赖
#   bash scripts/setup.sh --mirror             # 使用国内镜像加速 PyPI 下载
#   bash scripts/setup.sh --skip-check         # 跳过账号登录检查（离线装依赖）
#
# 可重复执行（幂等）：已装的部分会自动跳过。

set -euo pipefail

MIRROR="https://mirrors.cernet.edu.cn/pypi/web/simple"
USE_MIRROR=0
SKIP_CHECK=0
EXTRA_FLAG=""   # 例如: "--extra alfworld"

while [ $# -gt 0 ]; do
  case "$1" in
    --extra)
      [ $# -ge 2 ] || { echo "--extra 需要一个值，如: --extra alfworld" >&2; exit 1; }
      EXTRA_FLAG="--extra $2"; shift 2 ;;
    --mirror)     USE_MIRROR=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    -h|--help)    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)            echo "未知参数: $1（--help 查看用法）" >&2; exit 1 ;;
  esac
done

# 统一在仓库根目录执行
cd "$(dirname "$0")/.."

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }

# ---------------------------------------------------------------- 1. 检查 uv
step "检查 uv"
if command -v uv >/dev/null 2>&1; then
  info "已安装: $(uv --version)"
else
  info "未检测到 uv，开始安装..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || {
    echo "uv 安装失败。请手动执行: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
  }
  info "安装完成: $(uv --version)"
fi

# ---------------------------------------------------------------- 2. 安装依赖
step "同步依赖 (uv sync)"
SYNC_FLAGS=""
if [ "$USE_MIRROR" -eq 1 ]; then
  SYNC_FLAGS="--default-index $MIRROR"
  info "已启用国内镜像: $MIRROR"
fi
# shellcheck disable=SC2086
uv sync $SYNC_FLAGS $EXTRA_FLAG

# ---------------------------------------------------------------- 3. 验证环境
step "验证环境"
uv run python - <<'PY'
import sys
from importlib.metadata import version

assert sys.version_info >= (3, 13), f"需要 Python >= 3.13，当前 {sys.version.split()[0]}"
print(f"    Python    {sys.version.split()[0]}")
print(f"    pytrio    {version('pytrio')}")
print(f"    swanlab   {version('swanlab')}")
try:
    import torch
    build = getattr(torch.version, "git_version", "") or ""
    print(f"    torch     {torch.__version__}{'（CPU 版）' if '+cpu' in torch.__version__ else ''}")
except ImportError:
    print("    torch     （未安装，如需自定义 loss 请检查依赖）")
PY

# ---------------------------------------------------------------- 4. 登录检查
if [ "$SKIP_CHECK" -eq 0 ]; then
  step "检查 PyTRIO 登录状态"
  if uv run trio env show 2>/dev/null | grep -q "logged in"; then
    info "PyTRIO 已登录 ✓（凭据位于 ~/.pytrio/config.toml）"
    info "连接测试：$(uv run python -c "import pytrio as t; print(f'{len(t.ServiceClient().get_supported_models())} 个模型可用')" 2>/dev/null || echo '跳过（网络原因，稍后可手动验证）')"
  else
    info "未登录。运行: uv run trio login"
    info "API Key 来自: https://pytrio.com/dashboard"
  fi

  step "检查 SwanLab 登录状态"
  if uv run swanlab verify >/dev/null 2>&1; then
    info "SwanLab 已登录 ✓（凭据位于 ~/.swanlab/.netrc）"
  else
    info "未登录。运行: uv run swanlab login"
    info "API Key 来自: https://swanlab.cn/space/~/settings#development"
  fi
fi

# ---------------------------------------------------------------- 5. 完成
step "完成 🎉"
info "后续命令请加 uv run 前缀，或先激活: source .venv/bin/activate"
info "跑 ALFWorld/TEMPO/AgentOPSD 章节: bash scripts/setup.sh --extra alfworld"
info "PyPI 下载慢: bash scripts/setup.sh --mirror"
info "数据集下载慢: export HF_ENDPOINT=https://hf-mirror.com"
info "更多细节见 README.md 与 lab 官方教程: https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/"
