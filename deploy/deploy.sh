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

REMOTE_REPO=/opt/microduck-sim/repo
SIM_URL=https://microduck.20231114.xyz/sim

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m警告:\033[0m %s\n' "$*" >&2; }

ssh_run() {
    if [ -n "$PORT" ]; then
        ssh -p "$PORT" "$@"
    else
        ssh "$@"
    fi
}

say "推代码到 $HOST:$REMOTE_REPO"
tar czf - \
    --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
    --exclude='*.pyc' --exclude='.pytest_cache' --exclude='.DS_Store' \
    -C "$ROOT" . 2>/dev/null | ssh_run "$HOST" \
    "set -e
     rm -rf $REMOTE_REPO.tmp
     mkdir -p $REMOTE_REPO.tmp
     tar xzf - -C $REMOTE_REPO.tmp
     rm -rf $REMOTE_REPO.old
     if [ -d $REMOTE_REPO ]; then mv $REMOTE_REPO $REMOTE_REPO.old; fi
     mv $REMOTE_REPO.tmp $REMOTE_REPO
     rm -rf $REMOTE_REPO.old
     find $REMOTE_REPO -name '._*' -delete
     echo '  代码到位'"

say "服务器侧安装"
ssh_run "$HOST" "bash $REMOTE_REPO/deploy/setup.sh"

say "冒烟检查"
code=$(curl -s -o /dev/null -w '%{http_code}' "$SIM_URL/healthz")
[ "$code" = 200 ] || { echo "经 nginx 的 healthz 返回 $code，应为 200"; exit 1; }
echo "  ✓ $SIM_URL/healthz 200"

printf '\033[1;32m✓\033[0m 模拟器已上线（nginx 上的 /sim/）\n'
