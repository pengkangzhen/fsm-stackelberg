# 交接文档：fsm-stackelberg — Exp-A 加密战役状态 + 冻结快照示意图新任务

- 写作日期：2026-10-10（上午）
- 写给：接手本项目的下一个会话/agent
- 仓库：`/home/pengkangzhen/projects/research/fsm-stackelberg`（HEAD `394d89d`，工作区有未提交改动，见 §5）
- 用户身份与偏好：见 `~/.zcode/AGENTS.md`（中文交流、uv-only、TodoWrite 计划等，全部适用）

---

## 〇、三个问题的直接答案

**1. 定时任务完成了吗？** —— 定时**机制**完成且零漏发（WSL crontab 自 2026-09-29 起每晚 00:30 触发，13/13 晚有日志）；**战役没有完成**。根因：2026-09-30 00:46 起 DeepSeek 账户余额耗尽（HTTP 402 Insufficient Balance），每次冻结在第一次 LLM 调用即失败（0 token、0.67s），`run_p4_grid.py` 把它们记为「冻结失败」并烧 seed，四战役 seed 池全部打到旧 `seed_max` 上限；10-03 起每晚空转。**2026-10-10 上午实测探活仍返回 402，阻塞未解除——第一行动项是请用户给 DeepSeek 充值。**

**2. 板数统一到 30 了吗？** —— 没有。当前：pdbal 28/30、deswap 20/30、famH4 13/30、famH6 10/30。充值后无需人工干预：当晚 00:30 crontab 自动续跑（`scripts/densify_night.sh` 已把 seed_max 抬到 130/150/120/120，并加了探活护栏，402 时整夜放弃、零 seed 消耗）。预算闸仍有效（35/45/30/30 元，四战役累计已花约 53 元）。

**3. 冻结快照示意图（drawio）** —— 新任务，完整规格见 §4，尚未动工。

---

## 一、项目背景（30 秒版）

论文：LLM 多智能体管线自动建模两阶段随机 LP（空箱调运 ECR），把求解失败的诊断建模为 Stackelberg inspection game（LangGraph FSM 承载，探测顺序 ρ ∈ causal/random/reverse + 执行式反驳 ν=对 z* 的真实重解）。手稿 `els-cas-templates/manuscript.tex`，Elsevier cas-sc 模板，版心 468.33pt。

正在进行的主线：**把 Exp-A 四个 n=10 的行加密到 n=30**（动机：消除审稿人「板数不一」的第一眼疑问 + 修复评审 M1 的 n=10 功效不足）。加密战役全部细节存于 `fsm-densify-campaign.md`（本机记忆目录，动手前先读）。

---

## 二、加密战役：机制、状态、恢复

**机制**（全部已就位，勿重复搭建）：
- WSL crontab：`30 0 * * * /home/.../scripts/densify_night.sh`（cron.service enabled；脚本自带 flock 防跨夜重叠、四战役 ≥30 后**自动删除自己的 crontab 行**）
- 脚本：`scripts/densify_night.sh`，支持 `--status` 只读检查
- runner：`scripts/run_p4_grid.py`（断点续跑：已有 run_manifest.json 跳过；freeze 失败自动回填新 seed）
- 日志：`results/densify_logs/night_YYYYMMDD.log` + `cron_dispatch.log`
- 2026-10-10 新增护栏：`probe_api()`（开跑前向 DeepSeek 发 1-token 探活；200/400/404/422 放行，**402/401/403/429/000/5xx 弃夜**）；seed 池耗尽告警

**恢复路径**：用户充值 → 当晚 00:30 自动续跑，预计 2–3 晚补完（pdbal 差 2、deswap 差 10、famH4 差 17、famH6 差 20；DE 换补率高）。等不及可白天手动 `./scripts/densify_night.sh`（高峰价约 2 倍，多花二三十元）。

**完成后的白天清单**（不要提前做）：
1. 跑 `scripts/summarize_p4_grid.py` 重生成 `results/p4_grid/summary.json`
2. 改 `figures/scripts/fig6_visibility_matrix.py` 的 `EXPECTED` 契约 + 图内逐行标注 n（评审共识：10/10 与 30/30 同色饱和误导精度）
3. 手稿数字重算：`tab:exp_multiplant`、`tab:exp_instances`、Figure 5、全部 p 值/不一致对；**表外散文数字**：「12 of 22 freeze attempts」两处（~1747、~2118 行）、「55% rate」、「all 50 random-order cells」→ 90、summary 的 cross_plant 块
4. **402 污染清洗**：state.json 的 failed_freezes 混入了 402 基础设施失败，统计真实冻结失败率必须按 manifest 区分（tokens=0 且 error 含 402 = 基础设施，非 no-blackboard）；pdbal/deswap 后期、famH4/famH6 全部的"failed freezes"大多为 402
5. provenance 节补披露句：多植物/实例行后续加密到 n=30 for uniform reporting and power，expectations 不变（严禁呈现为一开始就设计成 30）
6. latexmk 重编译 + mutool 渲成品页视觉验收

---

## 三、夜间任务历史时间线（供追溯）

- 09-28 11:02 建 ZCode 定时任务 → 四晚全部未派发（宿主不在线），09-28 迁移 WSL crontab 并删除 ZCode 任务
- 09-29 夜：pdbal/deswap 真实推进（花费上涨）
- 09-30 00:46 起：402 风暴开始，当晚至 10-02 烧光全部 seed 池
- 10-03 → 10-10：每晚 00:30 空转（日志恒 4333B）
- 10-10 上午：诊断 + 修复（护栏/上限/告警）+ 探活确认仍 402

---

## 四、新任务规格：冻结快照实验设计示意图（drawio，未动工）

**目的（图契约）**：一图讲清 snapshot mode 的配对设计——同一块冻结失败板上，三个探测顺序从同一份拷贝出发诊断。服务 §5.1（snapshot mode 定义段，`manuscript.tex` ~1595 行附近），同时视觉支撑「paired by construction」的统计叙事（可考虑在同段补一句 CRN 锚定：the design analogue of common random numbers）。这张图直接回应评审对 audit/outcome 指标分离的关切，帮助读者第一眼理解「n=30 块板」是什么。

**用户给的 ASCII 草图（原样保留，布局以此为准）**：

```
seed s10:  [data→model→code 前向，植入故障] → 求解失败 → ❄️ 冻结 = 一块失败板
                                                     ├─ causal  从这份拷贝开始诊断
                                                     ├─ random  从同一份拷贝开始诊断
                                                     └─ reverse 从同一份拷贝开始诊断
```

**内容要求**：
- 左侧：前向管线 data→model→code（三层 agent，与论文记号一致：data_engineer/model_expert/python_developer 或层记号 `a_{\text{de}}`/`a_{\text{me}}`/`a_{\text{pd}}`，用论文的 agent 记号，见记忆 `fsm-stackelberg-agent-notation`）+ 植入故障标记（`a^{*}`）
- 中部：solver→诊断边界、失败黑板（blackboard）冻结快照（❄️或等价图形词汇）
- 右侧：一块板 → 三份相同拷贝 → causal/random/reverse 三臂诊断（每臂标 `\rho_1` 指向不同首探层，体现「执行首探=ρ₁ by construction」）
- 图内不放成段文字；所有解释进 `\caption{}`；术语用手稿原词（frozen failure blackboard / snapshot mode；probe order）

**制作流程（严格按 figure-plot 技能的 drawio 工作流）**：
1. 手写 `.drawio` XML 到 `els-cas-templates/figs/`（语义化 id；文件头 design tokens 注释）
2. `fontFamily=Times New Roman` 全部 cell；数学符号用 math=1 + 反引号（`` `\rho_1` ``）；**upright 文本必须 `\text{...}`，禁 `\mathrm`/`\rm**（drawio 30.x 实测不支持）
3. 画布与字号：cas-sc 版心 468.33pt；1060px 画布 → 缩放 0.61 → 最小字号 14px（公式见 figure-plot 技能 §4）
4. 导出：Windows 桌面版 CLI `"/mnt/c/Program Files/draw.io/draw.io.exe" -x -f pdf -crop`，wslpath 转 UNC；pageWidth 比最右内容多留 ~60px（防 MathJax 标签溢出分页）
5. 验收两轮：`mutool draw` 渲 PNG → 视觉模型开放式提问（先缺陷清单后 SHIP/FIX）；文本层核查（`mutool draw -F text`）抓未渲染的反引号原文；`mutool info -F` 核字体嵌入
6. `\includegraphics` 插入 §5.1，width 与相邻图协调（参考现有 0.72–0.95\linewidth），caption 重写为论文语域（遵守记忆 `manuscript-style-bans` 的七条禁令）

**设计词汇统一**：与同论文既有图共享词汇（`figs/fig_fsm.pdf` 的 FSM 图、`figs/fig2_causal_layering.pdf` 的层结构图）——同字号阶梯、同线宽分级、Okabe-Ito 配色、同圆角/描边风格；不要发明新视觉语言。

---

## 五、工作区注意事项

- `git status` 有**其他会话留下的未提交改动**：`manuscript.tex`、`fig_fsm.drawio/pdf`、`figures/scripts/fig3/fig4_*.py` 及其 PDF，另有未跟踪的 `figures/fig3_hitref_variant.*`、`figures/fig_fp_va_gap.*`、`els-cas-templates/cas-model2-names.bst`——**不要 reset/checkout，动 manuscript.tex 前先读原文**
- `figures/scripts/*.py` 的 figstyle 导入路径 2026-09-23 已修为 `~/.agents/skills/figure-plot/scripts`
- 手稿 ~1765 行 Figure 5 的图宽被用户改为 `0.52\linewidth`，与按 4.68in 设计的 `fig6_visibility_matrix` 画布不匹配（印刷字号跌破 6pt 下限）——统一 n=30 重生成图时**一并解决**（重设画布或与用户确认改回 0.72）
- 密钥只在 `.env`，任何输出脱敏

## 六、建议加载的技能（Skill tool）

| 场景 | 技能 |
|---|---|
| drawio 示意图制作/导出/验收 | `figure-plot`（含完整 drawio 工作流与字号换算） |
| 手稿改写（披露句、caption） | `paper-polishing` |
| 术语批量审计（改写后可选） | `term-audit` |

## 七、关键路径速查

- 手稿：`els-cas-templates/manuscript.tex`（§5.1 Setup 1325-1457；metrics 1487-1543；provenance 1544-1622；Exp-A 1624-1868）
- 战役状态：`results/p4_grid/{pdbal,deswap}/state.json`、`results/instance_family/fam{H4,H6}*/state.json`
- 夜间脚本/日志：`scripts/densify_night.sh`、`results/densify_logs/`
- 记忆：`fsm-densify-campaign.md`（战役全史）、`fig-acceptance-page-proof-rule.md`（验收看成品页）、`drawio-export-via-windows-exe.md`（导出链路）
- 图契约数据源（重算后）：`results/p4_grid/summary.json`
