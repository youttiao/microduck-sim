#!/usr/bin/env bash
#
# 把本地一条已发布的策略装到服务器的策略库里。
#
#   ./deploy/seed-local-policy.sh <publish 目录> [策略名]
#
# 例：
#   ./deploy/seed-local-policy.sh ../microduck_rl/publish-cmu43-walk
#
# **目录名就是 policy id。** 发布管线生成的目录叫 `publish-<name>/`，
# 而模拟器的 policy id 是文件夹名 —— 直接搬过去会差一个前缀，
# 所以这里按 manifest 里的 `name` 改名成 `<name>/`。
#
# 装进去的策略**不用渲染**：模拟器的 `/render` 优先返回已发布的
# `media/preview.mp4`（就是真机要找的那个文件），`/meta` 直接答
# manifest 里的 `eval.render`。所以单核机器上也是秒回。

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

HOST="${MICRODUCK_HOST:-dedirock18}"
PORT="${MICRODUCK_PORT:-}"

POLICY_ROOT=/var/lib/microduck-policies

say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m错误:\033[0m %s\n' "$*" >&2; exit 1; }

# 额外传给 ssh 的选项 —— 中转机用得到：
#
#   MICRODUCK_SSH_OPTS="-J rack9gb"
#
# 不给就是直连。
SSH_OPTS="${MICRODUCK_SSH_OPTS:-}"

# 只递一把钥匙 —— 理由见 deploy.sh 里同一段话。递多了会被服务器掐掉
# （"Too many authentication failures"），还会把来源 IP 关进 fail2ban。
SSH_IDENTITY="${MICRODUCK_SSH_IDENTITY:-$HOME/.ssh/id_ed25519}"
SSH_KEY_OPTS=""
if [ -f "$SSH_IDENTITY" ]; then
    SSH_KEY_OPTS="-o IdentitiesOnly=yes -i $SSH_IDENTITY"
fi

[ $# -ge 1 ] || die "用法：$0 <publish 目录> [策略名]"
SRC="$1"
[ -d "$SRC" ] || die "目录不存在：$SRC"

# 策略名：manifest 里的 name，否则目录名去掉 publish- 前缀
NAME="${2:-}"
if [ -z "$NAME" ] && [ -f "$SRC/manifest.json" ]; then
    NAME=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('name') or '')" "$SRC/manifest.json" 2>/dev/null || true)
fi
[ -n "$NAME" ] || NAME=$(basename "$SRC")
NAME="${NAME#publish-}"

[ -f "$SRC/policy.onnx" ] || die "$SRC 里没有 policy.onnx"

say "装 $NAME 到 $HOST:$POLICY_ROOT/$NAME"
ssh_run() {
    if [ -n "$PORT" ]; then
        ssh $SSH_OPTS $SSH_KEY_OPTS -p "$PORT" "$@"
    else
        ssh $SSH_OPTS $SSH_KEY_OPTS "$@"
    fi
}

# 先解到临时名字再改名 —— 半路失败不会在策略库里留个半截目录
# `._*` 是 macOS 的 AppleDouble 残留（tar 从 Mac 上打过来会带上），
# 解到服务器上没人用得到，清掉。
tar czf - --exclude='.DS_Store' --exclude='._*' -C "$SRC" . 2>/dev/null | ssh_run "$HOST" \
    "set -e
     rm -rf $POLICY_ROOT/.staging.$$
     mkdir -p $POLICY_ROOT/.staging.$$
     tar xzf - -C $POLICY_ROOT/.staging.$$
     find $POLICY_ROOT/.staging.$$ -name '._*' -delete
     rm -rf $POLICY_ROOT/$NAME
     mv $POLICY_ROOT/.staging.$$ $POLICY_ROOT/$NAME
     chmod -R a+rX $POLICY_ROOT/$NAME
     echo '  装好了'"

say "验一下"
ssh_run "$HOST" "curl -fsS http://127.0.0.1:8791/meta/$NAME.json | head -c 400" || \
    warn "meta 没答上来 —— 看看 microduck-sim 的日志"
echo
printf '\033[1;32m✓\033[0m %s 在策略库里了\n' "$NAME"
