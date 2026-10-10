# fsm-stackelberg 项目助手须知（跨 harness 通用）

任何 AI 助手（ZCode / Claude Code / Cursor / Codex 等）接手本仓库前先看这里。

## 进行中工作的交接快照

- **`docs/handoff_fsm_20261010.md`（2026-10-10 冻结快照，权威副本）**：Exp-A 加密战役状态（DeepSeek 402 余额阻塞，充值后 WSL crontab 每晚 00:30 自动续跑）、板数统一进度（pdbal 28/30、deswap 20/30、famH4 13/30、famH6 10/30）、冻结快照实验设计示意图（drawio）新任务的完整规格。

## 活状态（会更新，以这些为准）

- 战役与评审的活状态在 ZCode 项目记忆目录（其他 harness 直接读文件亦可）：
  `~/.zcode/cli/memories/projects/project-1011a0565a821cb7/memory/`
  - `MEMORY.md`（索引）、`fsm-densify-campaign.md`（加密战役全史）
- 夜间批处理：`scripts/densify_night.sh`（WSL crontab `30 0 * * *`；`--status` 为只读检查；四战役达标后自移除）。

## 仓库工作警示

- 工作区可能存在**多个会话并行留下的未提交改动**（manuscript.tex、figures/scripts 等）——修改前先读原文，禁止盲目 `git reset/checkout`。
- 密钥只在 `.env`，任何输出脱敏。
- 全局工作规则：ZCode 用户见 `~/.zcode/AGENTS.md`；Claude Code 用户见 `~/.claude/` 下既有规则（两者共享同一套专题记忆事实源）。
