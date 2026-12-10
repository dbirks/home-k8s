#!/bin/sh
# Copied verbatim out of the Gizlang trial ConfigMap (apps/qwen4-gizlang.yaml, issue #181, deleted
# 2026-12-09); the only change is the inbound port, now JAIL_PORT (default 8000).
# $1 = serve | sealed. Runs as root with NET_ADMIN in an init container; rules live in the pod netns.
set -eu
MODE=${1:-serve}
PORT=${JAIL_PORT:-8000}
for T in iptables ip6tables; do
  $T -F INPUT; $T -F OUTPUT
  $T -A OUTPUT -o lo -j ACCEPT
  $T -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
  $T -A INPUT -i lo -j ACCEPT
  $T -A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
done
if [ "$MODE" = serve ]; then
  iptables -A INPUT -p tcp --dport "$PORT" -j ACCEPT
fi
for T in iptables ip6tables; do
  $T -A OUTPUT -j NFLOG --nflog-group 5 --nflog-prefix giz-egress || echo "WARN: $T NFLOG unavailable, drops are counted but not itemised"
  $T -A OUTPUT -j DROP
  $T -A INPUT -j DROP
  $T -P OUTPUT DROP
done
iptables -S; ip6tables -S
echo "jail ($MODE) armed"
