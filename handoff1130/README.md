# HANDOFF — STJEWM 研究交接(v3.2 终版;2026-12-10 重整)

> 目标:接手本项目的 agent/作者在本目录 + 两个审计包内可以找到**每一个数字的出处、每一条主张的当前状态(含撤回)、每一个协议的精确定义**。本目录没有的内容 = 未完成或已撤回,不得写入论文。

## 0. 当前研究状态速览(2026-12-10)

**主线问题**:为什么 SNN 世界模型(spike-derived latent)在简单合成系统上能学动作效应,却无法在真实物理环境预测正确的动作效应方向并据此规划?

**已闭合的证据链**(全部基于逐位可复现数据;详见 `numbers.md` 末三节 + `audit_v31/`):
1. **P1 反事实基准**(真实物理分支,replay 逐位一致):LeWM 方向保真 CAF 0.90/0.81/0.66(H5/25/40);**SNN(spike/trace)≈0 且幅度响应存在(mag 0.7–2.6)→ "wrong-action-effect" 失败模式**;GRU 欠响应(mag 0.1–0.2)。
2. **O1–O4 可观测性判定**:特权完整状态(qpos+qvel)、history 4/8 均不恢复 SNN CAF → **部分可观测性/历史假说否决**。
3. **匹配对照**:LeWM-K1、GRU-192 潜维匹配、SNN-K5ord → **容量/潜维/块编码假说否决**。
4. **GO 轮三向否定级联**:动作穿 spike 积分 FAIL + FiLM/融合/对比/rollout 目标 FAIL + **act_head 线性旁路 FAIL** → 失配定位于 **spike 读出域承载受控转移的能力本身**(或 SNN predictor 优化动力学)。
5. **三项撤回**(见 `errata.md`):P2 synthetic CAF 0.95+(probe 泄漏)、surrogate 25–85×(FD 无稳定平台)、probe "信息存在"(action-only 对照解释)。

**写作口径**:`claims_evidence.md` §12(12 月终版主张矩阵,402 项审计的 claim 级映射在 `audit_v31/claim_evidence_matrix.csv`)。核心可写:开环动作效应预测保真 ≠ 闭环选择 ≈ ≠ 闭环反馈控制三个层次的能力分离 + 四个替代假说的受控否决 + spike 读出域承载失败的边界条件。

## 1. 数据代际纪律(写数字前必读)

| 代际 | 日期 | 权威范围 | 位置 |
|---|---|---|---|
| (a) **v4 重做代** | 2026-11-27 | 闭环控制唯一权威(AGR 主指标;忠实 LeWM;13 模型 × 3 seeds) | `results/journal_prep/v4/` + `/data/lx/tmp/results/v4` |
| (b) 最终修复代 | 2026-09-16/17 | 表示层度量(div/resp/ρ、probe、SIGReg、FLOPs) | 训练 manifest `4376bb14…` |
| (c) 2026-11-20~23 审计轮 | 11-23 | oodc_F1 seed1/2、λ control、剂量匹配遮蔽、E9 扩样等 | 审计包 `/home/lx/audit_20261120/` |
| (d) **cf_round_v2** | 2026-12-07 | P1 反事实基准 + P3 规划分解 + 三项撤回 | `/data/lx/tmp/results/cf_round_v2/` + `audit_v31/` |
| (e) **v5 机制矩阵** | 2026-12-10 | 135 单 env 训练(O1–O4 + 匹配臂)+ act_head 外科臂 | `/data/lx/tmp/results/v5_matrix/` + `audit_v31/v5_verdict.md` |

**规则**:不同代际数字不得混用;引用任何数字前先过 `errata.md`(作废清单);本目录没有 = 不存在。

## 2. 文件索引

| 文件 | 内容 |
|---|---|
| `protocol.md` | §1–§8 训练/闭环/goal/success 判定;**§9 P1 反事实基准协议**(paired action branch,`p1_truth.py`);§10 v5 臂协议(单 env F1、O1–O4、act_at_head) |
| `experiments.md` | 全部实验清单(E1–E14、G/P/S/M 系列、v4 重做、**cf_round_v2 P0–P3、v5 矩阵**) |
| `claims_evidence.md` | 主张→证据分级;**§12 = 12 月终版主张矩阵入口**(与 `audit_v31/claim_evidence_matrix.csv` 同步) |
| `errata.md` | 事故 #1–#8、三项撤回、作废清单、代际纪律 |
| `numbers.md` | 全部数字速查(标注出处);末三节 = cf_round_v2 / act_head / **v5 判定表** |
| `latent_qa_seed0.csv` | v4 潜空间质检原始行 |
| `p0_audit.md` | 2026-10-21 审计决议(历史) |

## 3. 审计与外部复核包

| 包 | 位置 | 内容 |
|---|---|---|
| `audit_20261120` | `/home/lx/audit_20261120/` = OBS `audit/20261120/` | 11 月审计(37-cell、λ control、动力学复现) |
| **`audit_v31`** | `/data/lx/tmp/results/audit_v31/` = OBS `audit_v31/` | **v3.1 强制审计 + v3.2 闭环**:402 行矩阵、13 张复算表、provenance bundle(198 P3 JSON + P1 npz)、FINAL_AUDIT_REPORT(= REVISE_CLAIMS_ONLY → 修正已落地)、**v5_p1_metrics_full496.csv、v5_verdict.md、acthead_p1_metrics.csv、probe_control_comparison.csv、gradient_epsilon_sweep.json** |
| `cf_round_v2` | `/data/lx/tmp/results/cf_round_v2/` = OBS `cf_round_v2/` | 反事实轮:P0_AUDIT.md、RUN_DECISION.md、v5 反事实保真度脚本、claim 原始分支 |

两份外部独立复核(2026-12-07/12-10)的全部修正要求已落地;复核者确认:P1 指标复算 PASS(误差 <1e-16)、P3 metadata 对账 PASS、三项撤回方向正确。

## 4. 仓库入口(代码级 ground truth)

- 闭环评测:`code/eval/closed_loop.py`(**已加 `--replan-interval`**,Task 4 反馈补偿口)
- P1 反事实:`code/scripts/p1_truth.py`(**含 `--qvel-obs`**)、`p1_predict.py`、`p1_metrics.py`(规范 = 全 496 pairs)
- 机制诊断:`code/scripts/probe_gonogo.py`(per-state bank 重设计)、`p3_forward_integrity.py`、`acthead_eval.py`
- v5 矩阵:`code/scripts/v5_matrix.py`(launch/status/run-one)、`gen_o4_data.py`、`v5_p1_eval.py`
- v4 改进臂评测:`code/scripts/v4arms_p1_eval.py`
- 训练:`code/train/train.py`(含 `--act-at-head`);STJEWM 变体:`code/stjewm.py`(act_at_head 分支)
- 复现:`reproduce_all.py` 未建,分阶段脚本均已提交(commit `44fa921` 起)

## 5. 历史决议索引(快速回溯)

- 2026-12-10 act_head 判定:`audit_v31/v5_verdict.md` 追加节
- 2026-12-10 v5 O1–O4 判定:`audit_v31/v5_verdict.md` + handoff `numbers.md` v5 节
- 2026-12-07 三项撤回:P2 CAF / surrogate 25–85× / probe 信息(`errata.md` + `FINAL_AUDIT_REPORT.md`)
- 2026-12-07 P3 表格勘误(事故 #7):`errata.md`
- 2026-12-02 P3 配置泄漏(事故 #6):`errata.md`
- 2026-11-24 LeWM 核查 + AGR 地板:README 旧版内容已迁至 `numbers.md` 对应节

## 6. 下一步(预注册边界)

- GO:SNN dynamics/objective 深层干预(连续载体旁路整个读出 / 读出容量重构)——**须先过新 Gate 设计评审**
- NO-GO:probe 分数作为训练目标;surrogate 梯度缩放干预;CEM 5-episode pilot 写入主结果
- 待补:instrumented CEM-vs-fixed-bank 扩样(当前 10 episodes exploratory);family-level probe split(如继续 probe 路线)

---

## Route A figure & table assembly (2026-12-11)

All NMI Route A main figures (Fig 1–4), main tables (Table 1–3), extended-data tables
(ED1/ED5–ED12), captions, per-panel source data and the canonical **all-496-pair**
P1 recomputation now live in `nmi_routeA_figures_20261211/` (repo root) and in the
transfer package `STJEWM_NMI_RouteA_Figure_Table_Package_20261211.zip` (also on OBS).

Key closure for writers:
- **Fig 3 / Table 3 numbers are the all-496-pair canonical values** (legacy 400-pair values retained only as sensitivity, ED7). H5 CAF medians: LeWM 0.8931, GRU 0.1115, Spike-only −0.0015, Trace-only −0.0179; coverage 1.00 (Trace seed-0 NaN cells resolved).
- **Fig 1c / Table 1 use the official seed-0 v4 AGR values** (62 cells/model); the raw recompute (56-cell active-floor join) matches ≤0.2 pp (LeWM +22.09 [14.63, 29.46]).
- Fig 2 / Table 2 come from the verified 2,457-row all-seed QA (`latent_qa_all.csv`).
- Fig 4 uses raw `v5_p1_metrics_full496.csv` (405 rows) + `acthead_p1_metrics.csv`; note actual arm names (`o1s_spike_spike`, …, `gru192_gru`) and that act-head arrives as a separate CSV.
- `membrane_readout` ≡ `no_trace` QA rows are weight-identical duplicates; counted once in figures.
- Reproduction: `nmi_routeA_figures_20261211/07_reproduction/reproduce_all.sh` (clean run PASS).
- Remaining draft: ED12 param counts for GRU-192 / LeWM-K1 (pending v5 checkpoint manifest).

## Manuscript recovery note (2026-12-11 evening)

`paper/nmi_article.{tex,pdf}` (full 35.7KB tex + 478KB PDF, generation `4e1d856`) were lost
locally (empty `paper/` dir) and on OBS after the bucket wipe. **Recovered from GitHub's
unreferenced objects** (old pre-rewrite commits remain fetchable by SHA despite force-push):
`raw.githubusercontent.com/SolarWindRider/STJEWM/4e1d856/paper/nmi_article.{tex,pdf}`.
Restored to local `paper/` and `obs://lixiang01/STJEWM_NMI/paper/`. The early 88f103d stub
tex (4.2KB) also archived in `/home/lx/NMI_restore/`. NOTE: unreferenced old objects may
still be garbage-collected by GitHub at any time — treat this recovery path as unreliable;
OBS is now the authoritative backup.

OBS data restore re-ran after the second wipe: intro/ v1–v4 + paper/ MDs+PDFs intact;
Route A package uploaded; `data/` big files re-queued (spiking_wm → pusht → tworoom,
real paths via readlink; obsutil does NOT follow symlinks — earlier 73B objects were
symlink stubs and are deleted). watchdog chains: obs_restore3.sh → obs_restore4.sh.

**OBS restore COMPLETE (2026-12-12 03:05 local):** final reconciliation all PRESENT —
`data/STJEWM_data.tar` 1.52GB (repacked from local `snn/data`, 1,629,337,600B),
`data/pusht_expert_train.h5.zst` 12.23GB, `data/tworoom.h5` 11.90GB,
`data/spiking_wm/` 992 files (7.68GB), `paper/nmi_article.{pdf,tex}` recovered+re-uploaded,
`paper/experiment_report_*`, `intro/` v1–v4, Route A package 1.79MB. Sources of truth:
`/tmp/obs_restore4.log`, `/tmp/obs_watchdog.log`, `/tmp/data_tar_up.log`.
