#!/bin/sh
# Copied verbatim out of the Gizlang trial ConfigMap (apps/qwen4-gizlang.yaml, issue #181, deleted
# 2026-12-09).
# Native sidecar (root, NET_ADMIN): prints each packet the jail drops, plus the DROP counters every 5 minutes.
echo "egress-log: every outbound packet the jail drops is printed as EGRESS-BLOCKED"
tcpdump -l -nn -tttt -i nflog:5 2>&1 | awk '{print "EGRESS-BLOCKED " $0; fflush()}' &
while true; do
  sleep 300
  iptables -L OUTPUT -v -x -n | awk '$3=="DROP"{print "EGRESS-DROP-COUNTER v4 packets=" $1 " bytes=" $2}'
  ip6tables -L OUTPUT -v -x -n | awk '$3=="DROP"{print "EGRESS-DROP-COUNTER v6 packets=" $1 " bytes=" $2}'
done
