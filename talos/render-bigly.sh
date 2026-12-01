#!/usr/bin/env bash
# Render the bigly worker config (2x Radeon AI PRO R9700, NVMe system disk).
# Output holds cluster secrets: write it OUTSIDE the repo.
#   talos/render-bigly.sh /path/outside/repo/bigly.yaml [hostname]
#
# WHY NOT `yq -i` (as render-dave-droid.sh does): the yq on this box is python-yq 4.1.2
# (a jq wrapper), which has no -i/--in-place at all - only mikefarah's Go yq does. The two
# yq lines in render-dave-droid.sh cannot run here. The same two edits are done with PyYAML
# below, and re-serialising a file full of certs is only acceptable because this script
# (a) asserts every join secret is byte-identical after the rewrite, and
# (b) asserts machine.install.disk is GONE, then (c) runs talosctl validate.
#
# The disk/selector point is the whole reason this script exists: the base file carries
# `machine.install.disk: /dev/sda`, and a strategic-merge patch CANNOT delete keys, so
# patching in a diskSelector leaves BOTH present. On this box /dev/sda at install time is
# plausible to be the USB stick you booted from. Selector-only, or don't apply at all.
set -euo pipefail
out=${1:?output path (outside the repo)}
host=${2:-bigly}
cd "$(dirname "$0")/.."
umask 077; mkdir -p "$(dirname "$out")"
tmp=$(mktemp); trap 'rm -f "$tmp"' EXIT

talosctl machineconfig patch _newconfig/worker.yaml \
  --patch @talos/patches/bigly-worker.yaml \
  --patch @talos/patches/yama-ptrace-scope.yaml \
  -o "$tmp"

python3 - "$tmp" "$out" "$host" <<'PY'
import sys, yaml, json
src, dst, host = sys.argv[1:4]
docs = [d for d in yaml.safe_load_all(open(src)) if d]

def secrets(d):
    m = d.get('machine') or {}; c = d.get('cluster') or {}
    ca = c.get('ca'); ca = ca.get('crt') if isinstance(ca, dict) else ca
    return {'machine.token': str(m.get('token')), 'cluster.token': str(c.get('token')),
            'cluster.ca.crt': str(ca)}

mc = next(d for d in docs if d.get('machine'))
before = secrets(mc)

edits = []
for d in docs:
    if d.get('machine'):
        ins = d['machine'].get('install') or {}
        if 'disk' in ins:
            del ins['disk']; edits.append('deleted machine.install.disk (/dev/sda from base)')
    if d.get('kind') == 'HostnameConfig':
        if 'auto' in d:
            del d['auto']; edits.append('deleted HostnameConfig.auto')
        d['hostname'] = host; edits.append(f'HostnameConfig.hostname = {host}')

with open(dst, 'w') as f:
    yaml.safe_dump_all(docs, f, explicit_start=True, default_flow_style=False,
                       width=10**9, sort_keys=False)

mc2 = next(d for d in yaml.safe_load_all(open(dst)) if d and d.get('machine'))
after = secrets(mc2)
bad = [k for k in before if before[k] != after[k]]
for e in edits: print('  edit:', e)
print('  join secrets byte-identical after rewrite:', 'YES' if not bad else f'NO -> {bad}')
assert not bad, 'secret drift - refusing to emit'
assert 'disk' not in mc2['machine']['install'], 'install.disk still present'
print('  machine.install.disk: ABSENT -> selector only:',
      json.dumps(mc2['machine']['install'].get('diskSelector')))
PY

talosctl validate --mode metal --config "$out"

echo "--- effective settings ---"
python3 - "$out" <<'PY'
import sys, yaml
for d in yaml.safe_load_all(open(sys.argv[1])):
    if not d: continue
    if d.get('machine'):
        m=d['machine']; i=m['install']; k=m.get('kubelet') or {}
        print(f"  role: {m['type']}   endpoint: {d['cluster']['controlPlane']['endpoint']}")
        print(f"  install image: {i['image']}")
        print(f"  diskSelector: {i.get('diskSelector')}   wipe: {i.get('wipe')}")
        print(f"  kubelet: {k.get('image')}")
        print(f"  labels: {m.get('nodeLabels')}")
        print(f"  taints: {m.get('nodeTaints')}  registerWithTaints: {((k.get('extraConfig') or {}).get('registerWithTaints'))}")
        exts=m.get('features') or {}
        print(f"  schematic extensions baked in: {sorted((d.get('machine') or {}).get('features',{}).keys())[:1]}")
    if d.get('kind')=='HostnameConfig': print(f"  hostname: {d.get('hostname')}  auto: {d.get('auto','(removed)')}")
PY
echo "wrote: $out"
