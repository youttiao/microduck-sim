#!/usr/bin/env bash
#
# 部署 MicroDuck 策略模拟器到 dedirock18。
#
#   ./deploy/deploy.sh          # 从这台 Mac 推
#   ./deploy/deploy.sh          # GitHub Actions 里也跑这个
#
# 和网站那边同一套办法：代码用 tar-over-ssh 推过去（服务器没装 git，
# 仓库也是私有的），再叫服务器侧的 deploy/setup.sh 装。
#
# 幂等：可以反复跑。

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

HOST="${MICRODUCK_HOST:-dedirock18}"
PORT="${MICRODUCK_PORT:-}"

REMOTE=/opt/microduck-sim
NEW=/opt/microduck-sim.new
OLD=/opt/microduck-sim.old
SIM_URL=https://microduck.20231114.xyz/sim

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m警告:\033[0m %s\n' "$*" >&2; }

# 额外传给 ssh 的选项。本机要是直连不上这台机器（网络封了、或者中间有
# 台机器能连），就走中转：
#
#   MICRODUCK_SSH_OPTS="-J rack9gb"
#
# 不给就是直连 —— CI 里也是直连，那边的 IP 没被封。
SSH_OPTS="${MICRODUCK_SSH_OPTS:-}"

ssh_run() {
    if [ -n "$PORT" ]; then
        ssh $SSH_OPTS -p "$PORT" "$@"
    else
        ssh $SSH_OPTS "$@"
    fi
}

say "推代码到 $HOST:$REMOTE"
# .venv / .cache / upstream 是服务器上的东西，别覆盖 —— venv 重装一次要好几分钟。
# 代码先解到临时目录，再换过去，免得解一半服务就没文件了。
tar czf - \
    --exclude='.git' --exclude='.venv' --exclude='.cache' --exclude='upstream' \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
    --exclude='.DS_Store' --exclude='._*' \
    -C "$ROOT" . 2>/dev/null | ssh_run "$HOST" \
    "set -e
     rm -rf $NEW
     mkdir -p $NEW
     tar xzf - -C $NEW
     find $NEW -name '._*' -delete
     for keep in .venv .cache upstream python uv-cache; do
       if [ -e $REMOTE/\$keep ]; then
         rm -rf $NEW/\$keep
         mv $REMOTE/\$keep $NEW/\$keep
       fi
     done
     rm -rf $OLD
     if [ -d $REMOTE ]; then mv $REMOTE $OLD; fi
     mv $NEW $REMOTE
     rm -rf $OLD
     echo '  代码到位'"

say "服务器侧安装"
ssh_run "$HOST" "bash $REMOTE/deploy/setup.sh"

say "冒烟检查"
code=$(curl -s -o /dev/null -w '%{http_code}' "$SIM_URL/healthz")
[ "$code" = 200 ] || { echo "经 nginx 的 healthz 返回 $code，应为 200"; exit 1; }
echo "  ✓ $SIM_URL/healthz 200"

printf '\033[1;32m✓\033[0m 模拟器已上线（nginx 上的 /sim/）\n'
