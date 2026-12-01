#!/usr/bin/env bash
#
# 服务器侧：把 MicroDuck 策略模拟器装起来 / 更新到最新。
#
# 代码不由这个脚本拉 —— 客户端脚本 deploy/deploy.sh 先把代码用
# tar-over-ssh 推到 /opt/microduck-sim/repo，再调用这里。
#
# 这台机器（dedirock18）有三条硬约束，决定了下面每一步：
#
#   1. 没装 git，而且模拟器的依赖里有一个 git 直链（Rhoban/bam）。
#      → 装 git。
#   2. 系统 Python 是 3.14，但模拟器钉死了 >=3.12,<3.13，mujoco 3.10
#      和 onnxruntime 没有 cp314 的 wheel。
#      → 用 uv 拉一个独立的 3.12，装到 /opt 下面（不能放 /root，
#        www-data 跑服务，ProtectHome=true 会挡住 /root）。
#   3. 没有 GPU，也没有 X。
#      → MuJoCo 走 EGL + Mesa 的 llvmpipe 软件渲染，装不上再退到 OSMesa。
#
# 幂等：可以反复跑。

set -euo pipefail

APP_DIR=/opt/microduck-sim
REPO_DIR=${REPO_DIR:-$APP_DIR/repo}
RL_DIR=$APP_DIR/microduck_rl
RL_REPO=https://github.com/youttiao/microduck_rl.git
RL_BRANCH=${RL_BRANCH:-develop}
SERVICE=microduck-sim.service
POLICY_ROOT=/var/lib/microduck-policies
CACHE_DIR=/var/lib/microduck-sim-cache
ENV_FILE=/etc/microduck-sim.env

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m警告:\033[0m %s\n' "$*" >&2; }

say "系统包"
# git：装依赖要用（bam 是 git 直链），拉上游 checkout 也要
apt-get update -qq
apt-get install -y -qq git curl ca-certificates >/dev/null
# MuJoCo 无头渲染：EGL 走 Mesa 的 llvmpipe，OSMesa 是退路
apt-get install -y -qq libegl1 libgl1-mesa-dri libglx-mesa0 libosmesa6 >/dev/null

say "Python 3.12"
# uv 自己也要装在系统路径上，别放 /root
export UV_PYTHON_INSTALL_DIR=$APP_DIR/python
export UV_CACHE_DIR=$APP_DIR/uv-cache
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
fi
uv --version

if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
    uv python install 3.12
    rm -rf "$APP_DIR/.venv"
    # venv 放在 /opt/microduck-sim 下（默认 uv 会放项目目录里，
    # 而项目目录每��部署就换一次，venv 留在这儿才不用重装）。
    # 依赖装进 /opt 下的 venv，解释器也在 /opt 下 —— www-data 读得到
    ( cd "$REPO_DIR" && \
      UV_PROJECT_ENVIRONMENT="$APP_DIR/.venv" \
      UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" \
      UV_CACHE_DIR="$UV_CACHE_DIR" \
      uv sync --no-dev )
fi
"$APP_DIR/.venv/bin/python" -V

say "上游训练 checkout"
# 模拟器要读上游的 scripts/infer_policy.py、scripts/phase_recipe.py 和
# MJCF 场景 + 网格资产（23 MB）。整个仓库 1.3 GB，所以只稀疏检出这几块。
if [ ! -d "$RL_DIR/.git" ]; then
    rm -rf "$RL_DIR"
    git clone --filter=blob:none --sparse --depth 1 --branch "$RL_BRANCH" \
        "$RL_REPO" "$RL_DIR"
    git -C "$RL_DIR" sparse-checkout set scripts src/mjlab_microduck/robot
fi
if [ ! -f "$RL_DIR/scripts/infer_policy.py" ]; then
    warn "$RL_DIR/scripts/infer_policy.py 不在 —— 渲染跑不起来"
fi
du -sh "$RL_DIR" | awk '{print "  上游 checkout "$1}'

say "目录"
id -u www-data >/dev/null 2>&1 || useradd --system --no-create-home www-data
mkdir -p "$POLICY_ROOT" "$CACHE_DIR"
chown -R www-data:www-data "$CACHE_DIR"
chmod 755 "$POLICY_ROOT" "$CACHE_DIR"
find "$APP_DIR" -maxdepth 1 -type d -exec chmod 755 {} \;

say "策略库"
# 从 Hub 拉已发布的策略。没有 HF_TOKEN 的话 Hub 按 IP 限流，
# 目录会拉不到 —— token 从 microduck-platform.env 那儿借（同一个账号）。
if [ -f /etc/microduck-platform.env ]; then
    # shellcheck disable=SC1091
    . /etc/microduck-platform.env
fi
export HF_TOKEN=${HF_TOKEN:-}
if [ -n "$HF_TOKEN" ]; then
    ( cd "$REPO_DIR" && "$APP_DIR/.venv/bin/python" tools/sync_from_hub.py \
        --root "$POLICY_ROOT" --owner "${HF_OWNER:-youttiao}" ) || \
        warn "Hub 同步没成功 —— 目录里可能还是旧的"
else
    warn "没有 HF_TOKEN —— 不从 Hub 同步策略"
fi
ls -1 "$POLICY_ROOT" 2>/dev/null | sed 's/^/  /' || true

say "环境变量"
if [ ! -f "$ENV_FILE" ]; then
    cat > "$ENV_FILE" <<'EOF'
# MuJoCo 的渲染后端。这台机器没有 GPU、没有 X：
#   egl    —— Mesa 的 llvmpipe 软件渲染，优先用这个
#   osmesa —— 退路（EGL 起不来时换这个）
# 换一个之后要 systemctl restart microduck-sim
MUJOCO_GL=egl
EOF
    chmod 644 "$ENV_FILE"
fi

say "systemd"
install -m 644 "$REPO_DIR/deploy/systemd/$SERVICE" "/etc/systemd/system/$SERVICE"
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
# 用库里第一条策略（跳过 sample_*）。
sample=$(find "$POLICY_ROOT" -mindepth 2 -maxdepth 2 -name policy.onnx -not -path '*/sample_*/*' | head -1)
if [ -z "$sample" ]; then
    warn "策略库是空的 —— 没有东西可渲。渲这条路等有策略了再验。"
else
    folder=$(dirname "$sample")
    name=$(basename "$folder")
    out=$CACHE_DIR/smoke.mp4
    rm -f "$out"
    if ( cd "$APP_DIR" && sudo -u www-data env MUJOCO_GL="${MUJOCO_GL:-egl}" \
            "$APP_DIR/.venv/bin/render-policy" "$sample" --out "$out" --print-json ) ; then
        say "渲出来了：$out"
        ls -la "$out" | awk '{print "  "$5" 字节"}'
    else
        warn "渲染失败 —— 换 OSMesa 再试一次"
        ( cd "$APP_DIR" && sudo -u www-data env MUJOCO_GL=osmesa \
            "$APP_DIR/.venv/bin/render-policy" "$sample" --out "$out" --print-json ) || {
            warn "OSMesa 也不行 —— 看 MUJOCO_GL 该设成什么"
            journalctl -u "$SERVICE" --no-pager -n 20 || true
            exit 1
        }
        say "用 OSMesa 渲出来了"
    fi
fi

say "完成"
printf '  http://127.0.0.1:8791/healthz\n'
printf '  nginx: /sim/ -> 127.0.0.1:8791\n'
