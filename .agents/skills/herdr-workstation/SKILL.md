---
name: herdr-workstation
description: How David's workstation runs long-lived coding agents (Claude Code, Codex, pi, antigravity) under herdr - the herdr-core terminal holder that his phone attaches to versus the herdr desktop server, how to start a new agent so it shows up on mobile, how to read or prompt it, and the traps (a stopped desktop server, duplicate agents). Use when asked to spin up an agent in a repo, open a herdr workspace, check what agents are running, or when something is missing from the herdr list on mobile.
---

# herdr on the workstation: start agents where David can see them

## The two layers (this is the part that bites)

| Piece | Binary / socket | What it is |
|---|---|---|
| **herdr core** | `herdr-core` (alias `hc`), `herdr-core serve`, socket `/run/user/1000/herdr-core/default.sock` | Holds the live terminals (`t1`, `t2`, ... ). **This is what David's phone attaches to.** Every long-lived agent lives here. |
| **herdr desktop server** | `herdr` / `herdr server`, socket `~/.config/herdr/herdr.sock`, log `~/.config/herdr/herdr-server.log` | The desktop TUI's workspace/tab/pane layer. It can die on a terminal hangup (log ends with `herdr exiting ... app.shutdown`) while the core keeps every agent alive. |

`herdr status` reporting `server: not running` does **NOT** mean herdr is down: check `herdr-core ls`.
A workspace created through `herdr workspace create` lives in the desktop server; it does not appear in
`herdr-core ls`, so it is invisible on mobile. **Start agents in the core.**

## Look before you start anything
```bash
herdr-core ls --table          # live terminals: NAME, AGENT (claude-code / codex / antigravity), WHERE, STATUS
herdr-core ls --all --table    # include finished ones
herdr status                   # desktop server only
ps -eo pid,lstart,args | grep -E 'herdr(-core)? ' | grep -v grep
```

## Start an agent in a repo (visible on the phone)
```bash
herdr-core run --bg --no-parent --outlive-parent --name <short-name> --cwd <repo-dir> -- <agent command>
```
- `--no-parent --outlive-parent`: otherwise it becomes a child of the terminal you ran it from and dies with it.
- `--name`: 1-32 chars `a-z0-9-_`, unique among live terminals; it is the label on mobile.
- Agent "skip permissions" flags:
  - Codex: `codex --dangerously-bypass-approvals-and-sandbox`
  - Claude Code: `claude --dangerously-skip-permissions`
- **Wrap it in `bash -lic 'exec ...'`** when the agent needs David's env: API keys such as the Collective key pi uses are
  exported from `~/.bashrc`, which an agent's non-interactive shell never sourced (pi then says "No models available").
  Example: `... --name llmc-pi --cwd ~/dev/eg/llm-collective -- bash -lic 'exec pi --model collective/david-birks/<model>:medium'`.
- pi's Collective models are a static list in `~/.pi/agent/models.json` (back it up before editing); a new Collective
  alias is invisible to `pi --list-models` until it is added there. Check the exact id on the gateway's `/v1/models`.
- The first Codex launch in a new folder shows a **"Trust this folder?"** screen. Press Enter (`herdr-core keys <name> enter`) once the user has asked for the agent there.

## Talk to an agent
```bash
herdr-core read <name> | grep -v '^\s*$' | tail -30   # screen + history
herdr-core send <name> "the prompt"                    # paste + Enter
herdr-core keys <name> enter | esc | ctrl+c
herdr-core wait <name>                                  # until it stops working; use instead of sleep
herdr-core kill <name>                                  # end it
```

## Desktop server, if David wants the TUI back
It needs a real TTY. From an agent, give it one with tmux:
```bash
tmux new-session -d -s herdr -x 220 -y 60 herdr
herdr status | sed -n '/server/,/socket/p'
```
It restores its saved workspaces from `~/.config/herdr/session.json`. Its `herdr workspace|pane|agent ...`
API only sees the desktop layer, so don't use it to start agents meant for mobile. If you created one there
by mistake, close it (`herdr workspace close <id>`) so there aren't two copies of the same agent.

## Other habits on this machine
- Many long-running helpers also sit in plain **tmux** sessions (`tmux ls`): pi workers named `pi-<repo>`, and watchers.
- Repos live under `~/dev/<name>`. Forks use `origin` = `dbirks/<repo>` (SSH) and `upstream` = the original.
  Git over SSH needs `SSH_AUTH_SOCK=/run/user/1000/ssh-agent.socket` when run from an agent shell.
- Never `pkill -f` a pattern (it can kill the agent's own shell); kill by PID or `herdr-core kill <name>`.
