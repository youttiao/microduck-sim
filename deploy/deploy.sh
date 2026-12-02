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
# 暂存目录带 pid —— 固定名字会撞。两个部署同时跑的时候（CI 上两个推送、
# 或者 CI 和本地同时跑），固定名字会像这样把目录搅在一起：
#
#   A: rm -rf app.new; cp -a repo/app app.new
#   B: rm -rf app.new                    ← 把 A 刚拷好的删了
#   A: mv app app.old; mv app.new app    ← app.new 已经没了
#   B: cp -a repo/app app.new            ← app.new 进了 app/ 里面
#
# 站点的部署脚本那天就是这样把整站搞挂的。所以这里各自解到各自的目录，
# 谁也踩不到谁。
NEW=/opt/microduck-sim.new.$$
OLD=/opt/microduck-sim.old.$$
LOCK=/var/lock/microduck-sim-deploy.lock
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

# ssh 会把 agent 里的每一把钥匙都递上去，服务器只认一把。agent 里钥匙够多
# （MaxAuthTries 默认 6 把）的时候，认得的那把还没轮到，服务器就先掐了连接 ——
# 报 "Too many authentication failures"，还会把来源 IP 关进 fail2ban（1 小时）。
# 所以只递一把：递对了就一次成功，递错了也只算一次失败。
#
# CI 里没有 ~/.ssh/id_ed25519，那边的钥匙由 -i / SSH_AUTH_SOCK 给，脚本不动它。
SSH_IDENTITY="${MICRODUCK_SSH_IDENTITY:-$HOME/.ssh/id_ed25519}"
SSH_KEY_OPTS=""
if [ -f "$SSH_IDENTITY" ]; then
    SSH_KEY_OPTS="-o IdentitiesOnly=yes -i $SSH_IDENTITY"
fi

ssh_run() {
    if [ -n "$PORT" ]; then
        ssh $SSH_OPTS $SSH_KEY_OPTS -p "$PORT" "$@"
    else
        ssh $SSH_OPTS $SSH_KEY_OPTS "$@"
    fi
}

say "推代码并安装到 $HOST:$REMOTE"
# .venv / .cache / upstream 是服务器上的东西，别覆盖 —— venv 重装一次要好几分钟。
# 代码先解到临时目录，再换过去，免得解一半服务就没文件了。
#
# 换目录和装依赖在服务器侧同一把锁里做完：只锁其中一步的话，另一个部署
# 可以在两步之间把代码换掉，于是这一步装的是上一步的代码。
tar czf - \
    --exclude='.git' --exclude='.venv' --exclude='.cache' --exclude='upstream' \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
    --exclude='.DS_Store' --exclude='._*' \
    -C "$ROOT" . 2>/dev/null | ssh_run "$HOST" \
    "set -e
     exec 9>$LOCK
     # 等不到锁就报错，别无限期挂着 —— 上一次部署卡住的时候，
     # 后面的部署应该快速失败，而不是一直排队到 CI 超时。
     #
     # ${LOCK} 不能写成 \$LOCK：紧跟在变量名后面的多字节字符（这里是全角括号）
     # 在 UTF-8 locale 下会被 bash 当成变量名的一部分，于是去找一个叫
     # LOCK\xef 的变量，报 unbound variable。花括号在所有 locale 下都对。
     flock -w 300 9 || { echo '等不到部署锁（${LOCK}）—— 前面那次部署还没结束。' >&2; exit 1; }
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
     echo '  代码到位'
     bash $REMOTE/deploy/setup.sh
     rm -rf $OLD
     # 别的部署（或者上一次崩了的）留下的暂存目录，顺手清掉
     rm -rf /opt/microduck-sim.new.* /opt/microduck-sim.old.*"

say "冒烟检查"
code=$(curl -s -o /dev/null -w '%{http_code}' "$SIM_URL/healthz")
[ "$code" = 200 ] || { echo "经 nginx 的 healthz 返回 ${code}，应为 200"; exit 1; }
echo "  ✓ $SIM_URL/healthz 200"

printf '\033[1;32m✓\033[0m 模拟器已上线（nginx 上的 /sim/）\n'
