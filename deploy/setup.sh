#!/usr/bin/env bash
#
# 服务器侧：把 MicroDuck 策略模拟器装起来 / 更新到最新。
#
# 代码不由这个脚本拉 —— 客户端脚本 deploy/deploy.sh 先把代码用
# tar-over-ssh 推到 /opt/microduck-sim，再调用这里。
#
# 布局跟 deploy/README.md 一致：
#   /opt/microduck-sim/.venv/        uv 建的 CPython 3.12
#   /opt/microduck-sim/md_sim/        代码
#   /opt/microduck-sim/upstream/      上游训练 checkout 的三块
#   /opt/microduck-sim/.cache/        渲出来的片子
#   /var/lib/microduck-policies/      策略库（一条一个目录）
#
# 这台机器（dedirock18）有三条硬约束，决定了下面每一步：
#
#   1. 没装 git，而模拟器的依赖里有一个 git 直链（Rhoban/bam）。
#      → 装 git。
#   2. 系统 Python 是 3.14，但 bam 钉死了 >=3.12,<3.13，
#      mujoco 3.10 / onnxruntime 也没有 cp314 的 wheel。
#      → 用 uv 拉一个独立的 3.12，装到 /opt 下面（不能放 /root：
#      www-data 跑服务，ProtectHome=true 会挡住 /root）。
#   3. 没有 GPU，也没有 X。
#      → MuJoCo 走 EGL + Mesa 的 llvmpipe 软件渲染。**这一条不能忘**：
#      Linux 上 MUJOCO_GL 不设的话默认走 GLFW，没有 X 就直接失败。
#
# 幂等：可以反复跑。

set -euo pipefail

APP_DIR=/opt/microduck-sim
RL_DIR=$APP_DIR/upstream
RL_REPO=https://github.com/youttiao/microduck_rl.git
RL_BRANCH=${RL_BRANCH:-develop}
SERVICE=microduck-sim.service
POLICY_ROOT=/var/lib/microduck-policies
CACHE_DIR=$APP_DIR/.cache

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m警告:\033[0m %s\n' "$*" >&2; }

say "系统包"
# git：装依赖要用（bam 是 git 直链），拉上游 checkout 也要
apt-get update -qq
apt-get install -y -qq git curl ca-certificates >/dev/null
# MuJoCo 无头渲染：EGL 走 Mesa 的 llvmpipe，OSMesa 是退路
apt-get install -y -qq libegl1 libgl1-mesa-dri libglx-mesa0 libosmesa6 >/dev/null

say "Python 3.12"
# uv 装在系统路径上；解释器和 venv 都放 /opt —— www-data 得读得到
export UV_PYTHON_INSTALL_DIR=$APP_DIR/python
export UV_CACHE_DIR=$APP_DIR/uv-cache
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi
uv --version

if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
    uv python install 3.12
    rm -rf "$APP_DIR/.venv"
    ( cd "$APP_DIR" && \
      UV_PROJECT_ENVIRONMENT="$APP_DIR/.venv" \
      UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" \
      UV_CACHE_DIR="$UV_CACHE_DIR" \
      uv sync --no-dev )
fi
"$APP_DIR/.venv/bin/python" -V

say "上游训练 checkout"
# 模拟器只读上游三块：scripts/infer_policy.py、scripts/phase_recipe.py、
# src/mjlab_microduck/robot/microduck/（MJCF 和 86 个网格资产，23 MB）。
# 整个仓库本地 1.3 GB（大半是训练 venv），仓库本身小得多。
if [ ! -f "$RL_DIR/scripts/infer_policy.py" ]; then
    rm -rf "$RL_DIR"
    git clone --depth 1 -b "$RL_BRANCH" "$RL_REPO" "$RL_DIR"
fi
du -sh "$RL_DIR" | awk '{print "  上游 checkout "$1}'

say "目录"
id -u www-data >/dev/null 2>&1 || useradd --system --no-create-home www-data
mkdir -p "$POLICY_ROOT" "$CACHE_DIR"
chown -R www-data:www-data "$CACHE_DIR"
chmod 755 "$POLICY_ROOT" "$CACHE_DIR" "$APP_DIR"

say "策略库"
# 从 Hub 拉已发布的策略。没有 HF_TOKEN 的话 Hub 按 IP 限流，
# 目录会拉不到 —— token 从 microduck-platform.env 那儿借（同一个账号）。
if [ -f /etc/microduck-platform.env ]; then
    # shellcheck disable=SC1091
    . /etc/microduck-platform.env
fi
export HF_TOKEN=${HF_TOKEN:-}
if [ -n "$HF_TOKEN" ]; then
    ( cd "$APP_DIR" && "$APP_DIR/.venv/bin/python" tools/sync_from_hub.py \
        --root "$POLICY_ROOT" ) || warn "Hub 同步没成功 —— 目录里可能还是旧的"
else
    warn "没有 HF_TOKEN —— 不从 Hub 同步策略"
fi
ls -1 "$POLICY_ROOT" 2>/dev/null | sed 's/^/  /' || true

say "systemd"
install -m 644 "$APP_DIR/deploy/systemd/$SERVICE" "/etc/systemd/system/$SERVICE"
# Linux 上 MUJOCO_GL 不设的话默认走 GLFW —— 那条路要 X，没有 X 就直接报错。
# 所以这里补一行（仓库里那个 unit 也应该有，但别只靠它）。
#
# 默认值是 osmesa 不是 egl：EGL 在这台机器上能加载，但
# eglGetProcAddress('eglQueryDevicesEXT') 返回 null —— MuJoCo 的 EGL
# context 要一个真的 GPU 设备（EGL_PLATFORM_DEVICE_EXT），这台没有 GPU。
# 它会在起服务时抛 "AttributeError: 'NoneType' object has no attribute
# 'glGetError'"，然后 Restart=always 把它变成一个每 3 秒一轮的崩溃循环。
if ! grep -q '^Environment=MUJOCO_GL=' "/etc/systemd/system/$SERVICE"; then
    sed -i '/^Environment=PYTHONUNBUFFERED=1/i Environment=MUJOCO_GL=osmesa' \
        "/etc/systemd/system/$SERVICE"
    say "  补上了 MUJOCO_GL=osmesa"
fi
systemctl daemon-reload
systemctl enable --now "$SERVICE"
systemctl restart "$SERVICE"

say "等它起来"
ready=0
for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:8791/healthz" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
if [ "$ready" != 1 ]; then
    warn "模拟器 30 秒内没起来 —— 看 journalctl -u $SERVICE"
    journalctl -u "$SERVICE" --no-pager -n 40 || true
    exit 1
fi
say "模拟器好了"

say "冒烟：真的渲一条"
# 光 /healthz 不算数 —— 得真渲出一段视频才算数。
sample=$(find "$POLICY_ROOT" -mindepth 2 -maxdepth 2 -name policy.onnx | head -1)
if [ -z "$sample" ]; then
    warn "策略库是空的 —— 没有东西可渲。渲这条路等有策略了再验。"
else
    out=$CACHE_DIR/smoke.mp4
    rm -f "$out"
    render_ok=0
    used_gl=""
    # osmesa 在前：软件光栅化，不需要 GPU。egl 在后（要真设备，这台没有）。
    for gl in osmesa egl; do
        say "用 MUJOCO_GL=$gl 渲一次"
        if ( cd "$APP_DIR" && sudo -u www-data env MUJOCO_GL=$gl \
                "$APP_DIR/.venv/bin/render-policy" "$sample" --out "$out" --print-json ); then
            render_ok=1
            used_gl=$gl
            say "渲出来了"
            ls -la "$out" | awk '{print "  "$5" 字节"}'
            break
        fi
        warn "MUJOCO_GL=$gl 不行"
    done
    if [ "$render_ok" != 1 ]; then
        warn "OSMesa 和 EGL 都不行 —— 看日志"
        journalctl -u "$SERVICE" --no-pager -n 30 || true
        exit 1
    fi
    # 服务自己渲的时候得用同一个后端
    if ! grep -q "MUJOCO_GL=$used_gl" "/etc/systemd/system/$SERVICE"; then
        sed -i "s/^Environment=MUJOCO_GL=.*/Environment=MUJOCO_GL=$used_gl/" \
            "/etc/systemd/system/$SERVICE"
        systemctl daemon-reload && systemctl restart "$SERVICE"
        say "  服务改成 MUJOCO_GL=$used_gl 了"
    fi
fi

say "完成"
printf '  http://127.0.0.1:8791/healthz\n'
printf '  nginx: /sim/ -> 127.0.0.1:8791\n'
