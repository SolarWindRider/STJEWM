# 实验清单(experiments.md)

来源层级:`results/journal_prep/EXP_Report.md`(v4.0,hub)→ 各专表 → 原始 cells。所有表格已随 bbacd08 入库;库外原始树标注 ⚠️库外。

## 主线网格

| # | 实验 | 规模 | 驱动脚本 | 输出位置 | 一句话结论 |
|---|---|---|---|---|---|
| E1 | State 5M 网格 | 13 模型 × 10 splits × **每 split 2–16 envs** = 每模型 **100 cells**(逐 split env 数:oodc_F1 5 / oodc_F2 6 / oodc_F3 2 / F1F2 11 / F1F3 7 / F2F3 8 / cross_benchmark 15·15·15 / generalist_16env 16)= **1300 cells**;每 cell 5 episodes | `repair_eval_grid.py`(逐格 `eval_one.sh`→`closed_loop`) | ⚠️库外 `state_final_corrected_20260916/`;逐 cell/逐 episode CSV 在 `verification_bundle/` 与审计包 | trace 簇与塌缩簇分离;env-SR 与 cos 不共线 |
| E2 | 3-seed(G5/B2 paired) | 13 模型 × 3 splits(**cross_benchmark_F1 15 + generalist_16env 16 + oodc_F2 6 = 37 cells**)× seeds{1,2} = **962 new cells**;seed0 的同 37 cells 取自 E1(评测流相同、逐 episode 对齐) | `B2/G5_multiseed_launcher.sh` + `G5_multiseed_aggregate.py` | ⚠️库外 `agg_final/g5_multiseed.json`(汇总);`journal_prep/E13_paired_control/`;审计包 `paired_episodes.csv`/`per_seed_summary.csv` | cos 簇结构 seed 稳定;**env-SR 配对差跨 seed 复现**:Trace−GRU +14.6/+10.8/+13.0、Trace−LeWM +13.0/+12.4/+12.4 pp;Trace−LIF-Tx 方向翻转(numbers.md) |
| E3 | Pixel 5M 网格 | 130 ckpts × 13 envs = 1690 cells | `run_pixel_eval_all.sh`→`eval_pixel_ckpt.py` | ⚠️库外 `5m_pixel_final_20260916/` | pixel 塌缩是**分级**而非二值(0.003–0.177 连续谱) |
| E4 | Held-out specs | 9 specs, 546 cells | `run_heldout_eval.sh` | state root `heldout_*` | — |
| E5 | 规模轴 div/resp/ρ | 36 ckpts,252 stats | `cls0917_scaling.py` | `agg_final/scaling_table.json` | 严格判据下 10/12 模型非尺度不变;失败模式跨尺度切换 |
| E6 | 三轴诊断 cells | state 910 + pixel 520 | `repair_auxiliary_grid.py`(manifest 门控) | `_repair_auxiliary_grid/20260916_final_resume/` ⚠️库外 | div/resp/ρ 全模型三元组 |
| E7 | SIGReg sweep | 4λ × 2 splits, 84 cells | `train_sigreg_sweep.sh`/`eval_sigreg_sweep.sh` | state root;审计包 `e7_sigreg_cells.csv` | λ=0 表示层塌缩:cos 0.101→0.005(cross_benchmark_F1),LeWM-SR 0.37→0.99;env-SR 0.35→0.32(合并 21 cells:0.248→0.238,ns) |
| E8 | Position probe R² | 91 cells | `probe.py`(+`probe_all.sh`) | `journal_prep/g2_summary.json` | 可解码性 ≠ 效用的核心证据之一 |
| E9 | Trace/窗口消融(6 模式) | 2 env × 6 模式 × **10 episodes** | `event_window_ablation.py` + `aggregate_event_window_ablation.py` | ⚠️库外 `trace_ablation_final/`;审计包 `e9_per_condition.csv` | baseline cartpole envSR 0.60→ablate_all 0.70;**探索性(样本量小),不作必要性结论** |
| E10 | Latent-goal MPC 视程 | 12 × 4 × 5 horizons | `utility/run_latent_goal_mpc.py` | ⚠️库外 `utility_final/` | `UTILITY_MPC_TABLE.md` |
| E11 | 外部 Spiking-WM(PNAS 2025) | 12 tasks,严格子树加载(82–96 tensors,7.23–7.48M) | `run_spiking_wm.py`(生成)+`eval_spiking_wm_protocol.py` | ⚠️库外 `spiking_wm_final_20260916/` | within-episode ρ 0.10–0.84(与本地同量级);**不主张跨协议排名** |
| E12 | 统一 rollout | 17 ckpts × 2 env × 2 split × 200 步 | `latent_rollout.py` | `results/latent_rollout/` | div/resp/ρ 三元组 + 轨迹 npz(Fig.2c/3d/5a 数据源) |
| E13 | 逐 env 配对控制 | — | `e13_paired_control.py` | `journal_prep/E13_paired_control/` | trace ≥ LeWM 逐 env 同向(state) |
| E14 | 规模轴闭环补测 | G4/G8/G16 × 12 模型 × in-union 4 env = 144 cells | `e14_scale_closed_loop.py` | `journal_prep/E14_scale_closed_loop/` ⚠️原始库外 | trace pooled 0.35→0.35→0.30;LeWM 0.10→0.15→0.15;cheetah@G16 全模型 0.00 |
| G1 | Event-alignment ρ | 13 模型 × 70 cells | `event_align.py` | per-cell json | **勘误**:readout ρ 0.004–0.527 全模型(LeWM 0.527 最高,trace 0.034);obs-embedding ρ 均值 0.814 |
| G3 | 能效代理 | 26 rows | `measure_energy.py --training-manifest` | `journal_prep/P11_energy_final/` | trace 3.37 vs 连续族 9.76–10.24(≈3×,**假想代理非硬件能耗**) |
| P12 | 合成验证(公开重建) | — | `p12_synthetic_validation.py` | ⚠️库外 `p12_synthetic_reconstruction/` | **重建实验**,protocol `p12_synthetic_reconstruction_20260917`,seed 20260917;写作必须标注"重建" |

## 机制探针(S/M 系列,27 帧窗口;协议见 protocol.md §3)

### ⭐ mech_0917_b 批次(2026-09-17,最终修复权重;初稿 Fig.2/3/4 数字的真实出处,此前 handoff 漏列)

`results/mech_0917_b/`(库内但被 `results/**` 忽略,**必须 -f 入库**)。ckpt 路径 = `/data/lx/tmp/results/5m_5mpar/.../final.pt`(最终代际 ✓,JSON 内嵌路径为证)。scaling_summary.md 自带 provenance 引用链(c20 ← rollout、gain20 ← gain、action_sens_rel ← action_ema、env_sr ← state_final_corrected + E13 交叉核对)。

| 文件 | 内容 | 初稿对应 |
|---|---|---|
| `rollout/rollout_summary.{json,md}` | **S1 rollout stability**:λ_lat/λ_state/E_lat(20)/c(20) pooled 表 | **Fig.2b contraction:c20 trace 0.032、membrane 6.966、gru 0.040、lewm 0.205(✅ 实测一致)** |
| `gain/gain_summary.{json,md}` | **S3 gain**:逐模型绝对 g_obs/g_a(含量纲)与 contractive 标注 | **Fig.3 CSR;写作时并列绝对值(审稿 P0.5)** |
| `action_ema/action_ema_summary.json` | action_sens_rel(part_a_pooled.s1step_rel) | Fig.3 |
| `scaling/scaling_summary.{json,md}` | 逐模型行(env_sr、λ、c20、csr)+ **Spearman csr↔env_sr +0.905(p=0.002,+0.886 剔 除?)** | **Fig.3b ρ≈0.905(✅ 实测一致)** |
| `maskobs/`、`nonlinear_probe/`、`transfer/`、`accessibility/`、`traceproj_repair/` | S4、非线性探针、transfer、可及性、trace_proj 修复 | Fig.4 素材 |

命名跨代警示:论文 Fig.2 的 "S1 perturbation protocol" = 此处 **S1 closed-loop rollout stability(stab0917_b)**;与 `mech_0917/history`(旧 a 批次的"历史"探针)无关。

**图号映射(旧初稿 → 2026-11-20 重排后)**:旧 Fig.2b→新 Fig.3b;旧 Fig.2c→新 Fig.3c;旧 Fig.2d→新 Fig.5a;旧 Fig.3a→新 Fig.4a;旧 Fig.3b→新 Fig.5b;旧 Fig.3c→新 Fig.4b;旧 Fig.3d→新 Fig.4c;旧 Fig.4a-c→新 Fig.2a-c(claims_evidence.md §6)。

### 旧 a 批次(`results/mech_0917/`,部分早于最终权重,引用前先核对)

| 探针 | 脚本 | 输出 | 状态 |
|---|---|---|---|
| history | `mech0917_history.py` | `mech_0917/history/` | 引用前核对代际 |
| multistep | `mech0917_multistep.py`(含 `load_model`) | `mech_0917/multistep/` | 同上 |
| timescale | `mech0917_timescale.py` | `mech_0917/timescale/` | 同上 |
| M4 瞬态 | `mech0917_transient.py`(✅2026-10-02 strict-load 修复后**全量重测**) | `results/mech_0917/transient/`(已入库) | **新版有效**;trace d_peak 0.005–0.011 / nr100% / 持续对照 0.044–0.048 ≫ 0.017–0.028;LeWM d_peak 13.7–21.1 瞬时恢复;GRU 指数 4–13 步 |
| 位置敏感性 | `imag_position_sensitivity.py`(✅2026-10-02 新增,已入库) | `results/actionctx_ablation/imag_position_sensitivity.json` | trace 全位置 0.23–1.27;LeWM 仅末位 0.018(其余 1.5e-4) |

## Utility 系列(报告 §12.6)

- **已跑**:latent-goal MPC(E10,`UTILITY_MPC_TABLE.md`)。
- **未跑**(报告 §12 明示"代码已修复待跑,不在本文主张范围"):`sample_efficiency.py`、`latent_env_grad.py`、`cross_env_gen.py`、`budget_scaling.py`。`results/utility/` 下 3 个 md 为旧版骨架,**不得引用其数字**。

## 历史存档

- 16 个早期 single-env ckpt 永久不可恢复;其评测数字唯一存档:`docs/single_env_historical_eval.md`(已入库)。**不可作为最终代际数字引用。**
- 库外根目录总索引:README "Experiments" 表 + `/data/lx/tmp/results/agg_final/HEADLINE_NUMBERS.md`。

## 2026-11 审计轮新增实验(原始数据与脚本在审计包:`/home/lx/audit_20261120/` = OBS `obs://lixiang01/STJEWM_NMI/audit/20261120/`)

| 实验 | 规模 | 脚本 | 产出 | 结论 |
|---|---|---|---|---|
| oodc_F1 seed1/2 补训 | trace(4 层)/GRU/LIF-Tx × seeds{1,2} = 6 ckpt(G5/B2 同配方;trace 首次误用 2 层已作废重训) | `code.train.train`(--multi-env-spec configs/oodc_5m/oodc_F1.json) | 仓库内 `results/5m_seed{1,2}/oodc_F1/`;`checkpoint_manifest_oodcF1_new.csv`(SHA256) | — |
| oodc_F1 同 split 三 seed 动力学(P0-1) | S1(128 窗/env)+ FD(64 窗/env)× 3 模型 × 3 seeds × 2 env,逐窗 | `export_dynamics_perwindow.py oodc_F1` | `oodc_F1_dynamics_per_window.csv`(57600)/`_summary.csv` | pooled c20 trace<gru 3/3;不对称 3/3;**环境依赖**(cheetah trace<gru、cartpole trace≥gru 各 3/3);seed0 与已发表值逐位一致 |
| cross_benchmark_F1 三 seed 动力学 | 同上,另一 split(补充复现,不冒充主图) | `export_dynamics_perwindow.py` | `dynamics_per_window.csv`/`dynamics_summary.csv` | 三观察复现;trace seed2 的 E_lat 异常 → 见下行 |
| latent 误差分解(P0-2) | trace/GRU × 3 seeds × 2 env × h∈{1,5,10,20} | `export_latent_error_decomposition.py` | `latent_error_decomposition.csv`(6144)/`_summary.csv` | seed2 异常 = z* 分母塌缩(分子最小);非预测发散 |
| λ 闭环(P1/P0-3) | λ=0(复用 E1)/control/0.1/1/10 × 100 cells × 5 eps | `eval_one.sh`(state 协议)+ `train_accessibility.py --lambda-decode 0`(control) | `lambda_closedloop_summary.csv`/`lambda_paired.csv`/`lambda_vs_continued_control.csv`/`lambda_vs_control_bootstrap.csv`/`lambda_episodes.csv`/`lambda_arm_checkpoints.csv` | 对 control:仅 λ=1 额外 −3.6 pp [−5.8,−1.2] |
| 独立 probe(R2) | 5 ckpt 冻结 latent,linear + MLP×3,同划分 | `export_independent_probes.py` | `probe_control_comparison.csv`/`probe_predictions.npz` | 线性 R² ≤0.10 非单调;MLP ≤0.26 |
| decoder score 对账 | receipts vs 重测 | — | `decoder_score_reconciliation.csv` | receipt 值为训练尾(非 held-out) |
| 剂量匹配遮蔽(P0-4) | 4 模型 × 2 env × 3 mask seed × 3 条件 × 64 窗 | `export_maskdose.py` | `maskdose_per_window.csv`(4608,含输入范数/绝对位移)/`_summary.csv` | trace B/A 2.2–3.2×;GRU/LeWM 对 27× 剂量不敏感(C/A≈1.0) |
| FD 同源逐窗重导 | oodc_F1 seed0 8 模型(Fig.4b provenance) | 内联脚本 | `fd_perwindow_oodcF1_seed0.csv`(10240)/`fd_perenv.csv` | 与 scaling 表逐位一致;Fig.4b n=128 |
| E1/E2/E4/E7 逐 cell/逐 episode 导出 | 1300+962+546+84 cells;E1 6500 episodes | `build_verification_bundle.py`(repo) | `verification_bundle/*.csv`;审计包 `e1_per_episode.csv` | 每 episode 含 episode_idx/init/goal/planning_calls=2 |
| 随机动作 / 零动作参照(2026-11-23) | E1 全网格;随机 10 seeds × 5 eps/cell,零动作 5 eps/cell | `code/scripts/extra_closed_loop_evals.py --mode random|zero`(替换 `CEM.plan`,同实例 manifest) | 审计包 `random_baseline_per_cell.csv`、`zero_action_per_env.csv` | 零动作 0.477 > 随机 0.356 > Trace 0.311;Trace 在 33/99 cells 低于零动作 |
| 动作通路剂量响应 | γ ∈ {1, 0.75, 0.5} × 97 cells(`cem_predict_hook` 内 a′=γ·a,环境执行原始序列) | 同上 `--mode dose` | `dose_response_summary.csv` | +0.41 / +2.89 pp(CI 含 0);γ=1 sham 与同日重跑逐 episode 一致 |
| 评测可复现性 | 同配置 4 次重跑 vs 9 月 E1 | `eval_one.sh` | `rerun_noise_summary.json` | 同会话确定;跨会话偏移 +0.82 pp |
| λ 多训练 seed | trace seed1/2(4 层)各微调 λ=0/0.1/1/10(8 ckpt)+ 原 ckpt,共 10 × 100 cells 闭环 + 独立 probe | `train_accessibility.py`(base 覆盖)、`eval_one.sh`、`export_independent_probes_multiseed.py` | `lambda_multiseed_summary.csv`、`probe_control_comparison_multiseed.csv` | 对 control 无跨 seed 一致效应;可访问性变化三 seed 一致 |
| E9 扩样 | cartpole/cheetah/pendulum/finger × 6 模式 × 50 eps | `event_window_ablation.py`(经 `/tmp/e9_expand.py` 扩 env) | `e9_expanded_per_condition.csv`;⚠️库外 `e9_expanded_20261123/` | finger ablate_all +40 pp [+24,+56];无一处显著下降 |
| P13 多 epoch | trace(4 层)/GRU/LeWM × 3 epochs(oodc_F1)→ 97 cells | `train.py --epochs 3`、`eval_one.sh` | 仓库内 `results/p13_epochs3/`;`p13_multiepoch_summary.csv` | Trace −0.8 pp;GRU +4.7;LeWM +0.8 |
| G2 事件类型 AUROC | 13 模型 × 17 envs × 事件目标 = 676 probes(52 skipped) | `probe.py --probe-target event_*`(worklist 见审计包) | ⚠️库外 `g2_event_auroc_20261123/`;`g2_event_auroc_summary.csv` | Trace 0.57–0.58 < LeWM/LIF-Tx;MLP≈0.5 |
| utility:sample_efficiency / latent_env_grad | 最终 manifest 驱动 | `run_sample_efficiency.py`、`run_latent_env_grad.py`(修复 cuDNN RNN backward) | ⚠️库外 `utility_final_gen/` | Trace 1%≈100%;潜-物理梯度 signed 相关 ≤0 |
| utility:budget_scaling | 新训 6 ckpt(trace/spike/MLP × 0.5×/2× G16)+ 独立评估(6 envs) | `train.py`(spec `/tmp/specs/…`)、`eval_one.sh` | ⚠️库外 `generalist_G16_compression/`、`budget_scaling_20261123/`;`budget_scaling_summary.csv` | Trace 无清晰预算效应 |
| utility:cross_env_gen | 新训 12 ckpt(G14 = G16 minus walker/humanoid)+ 两 regime × 7 envs 评估 | 同上 | ⚠️库外 `generalist_G16_minus_walker_humanoid/`、`cross_env_gen_20261123/`;`cross_env_gen_summary.csv` | walker/humanoid 全模型 0.00,不可测 |
| E4 held-out 审计 | 546 cells → 520 clean | — | `e4_per_model_ci.csv`、`e4_leaked_cell_ids.json` | 26 cells spec 泄漏;Trace 0.305 [0.19,0.43] |
| 主动运动目标协议 AGR(2026-11-24) | 13 模型 × 各自 E1 ckpt × 81 cells × 5 eps = 1053 cells;随机地板 10 seeds × 5 eps;零动作有效性检查 | `code/eval/closed_loop.py --active-goal-disp 2 --active-goal-cache …`(新增参数);地板:`extra_closed_loop_evals.py --active-goal-disp 2` | ⚠️库外 `active_goal_20261123/`、`active_goal_20261123_floors/`;`active_goal_*.csv` | 零动作 0.0000;随机 0.031;全部模型 0.012–0.049 → 无控制能力证据 |
| LeWM 核查(2026-11-24) | 官方权重×官方管线(PushT/TwoRoom 各 50 eps);官方权重×官方规划器×我们的环境循环(4 变体×50);直接状态动力学 MLP×我们原封不动的 CEM;我们架构单环境 PushT 训练(A′/B,5 epoch);13 模型 latent 诊断;末态 vs 任意时刻(13×6 env×10 eps);零速度可达性(12 envs×400 窗);忠实状态版 LeWM(官方预测器模块/损失/动作块/CEM) | `/tmp/lewm_check/*.py`(入库副本 `verification_bundle/audit_20261120/lewm_check/`) | `lewm_check/*.json`;`audit.md` v9 | 官方栈 PushT 44/50、TwoRoom 44/50;我们的环境循环 86–90%;13 模型单步 latent 预测 R² 全负;`train.py` H>1 目标错位已修;CEM 提议匹配数据尺度 20%→36%;DMC 末态→任意时刻 fish 0→0.3–0.9;零速度初态使 walker/hopper/quadruped/humanoid 80–99% 目标不可达 |

## v4 重做(2026-11-25~27;协议 protocol.md §8;本节优先于全部旧实验清单的闭环部分)

- 训练/评测入口 `code/scripts/v4_run.py`(13 模型配方 + E1/E4 网格 + 地板;`--tag` 协议变体、`--wait` 排队);队列 `code/scripts/v4_queue.sh`(多 worker,含自动重排);地板 `--floors`(E1∪E4,plain+AGR);质检 `code/scripts/v4_latent_qa.py` + 并行驱动 `v4_latent_qa_all.sh`;汇总 `code/scripts/v4_aggregate.py`(official_all/informative/agr 三集合 + 地板 + 配对自助法);改进臂 `code/scripts/v4_arms.sh`。
- 结果根目录 `/data/lx/tmp/results/v4`(208 ckpt、6124 评测单元、1497 agr-na、`_floors/`、`_agr_cache/`);汇总表入库于 `results/journal_prep/v4/`;全量数字见 `numbers.md`"v4 闭环全量结果"。
- 已知坑:磁盘瞬断会让看门狗 `ls` 误报(有 skip 保护);对比/滚动损失臂会发散(潜范数爆炸),λ 需重调或加潜范数正则。

## cf_round_v2 反事实轮(2026-12-07;`/data/lx/tmp/results/cf_round_v2/` + `audit_v31/`)

| 实验 | 内容 | 位置 | 关键结果 |
|---|---|---|---|
| P0 审计 | checkpoint provenance(137+SHA256)、P3 cell 对账(198=6×3×11)、K1/K5 forward(干预敏感 10–234 SD)、P2 probe 泄漏确认、surrogate/FD 审计 | `cf_round_v2/P0_AUDIT.md` | F1–F4 发现;25–85× 撤回 |
| P1 反事实 | reacher/cheetah/hopper × 16 AGR 状态 × 32 候选 × 40 步;replay 逐位一致;4 模型 × 3 seeds | `p1_counterfactual/` | LeWM CAF 0.90/0.81/0.66;SNN≈0(mag 0.7–2.6);GRU 欠响应 |
| P3 分解 | Oracle-Physical/Latent/Model/Random 同 bank regret | `p1_metrics_summary.csv` | Oracle-Latent≈0–0.04 → 目标几何非瓶颈 |
| v4 改进臂评测 | FiLM/融合/对比/rollout 在 P1 基准 | `v4arms_p1_eval/` | 全 FAIL(对比臂 mag 病态放大 5.8e3–7.5e4) |
| act_head 外科臂 | 动作绕过 spike 积分线性加读出(9 训练) | `acthead_p1_eval/` | CAF≈0 FAIL → 三向否定级联闭合 |
| 撤回 | P2 synthetic CAF 0.95+;surrogate 25–85×;probe 信息存在 | `P0_AUDIT.md` + `errata.md` | 全部文档同步标注 |

## v5 机制矩阵(2026-12-09~10;`/data/lx/tmp/results/v5_matrix/` + `audit_v31/v5_p1_metrics_full496.csv` + `v5_verdict.md`)

135 单 env 训练(cross_benchmark_F1 数据的 reacher/cheetah/hopper;40k 步;batch 128;3 seeds) covering:

| 臂组 | 训练数 | 判定 |
|---|---:|---|
| o1s(单 env 基线)spike/lewm/gru | 27 | spike CAF≈0;lewm H5 0.62;gru H5 0.39 |
| o2(hist4)/ o3(hist8) | 54 | 三模型均不恢复方向 |
| o4(qpos+qvel 特权) | 27 | **SNN 仍≈0(可观测性假说否决)**;lewm 升至 0.754 |
| lewm_k1(stride=1) | 9 | H5 0.717 ≥ K5 |
| snn_k5ord(块编码) | 9 | ≈0(块编码非原因) |
| gru192(潜维匹配) | 9 | ≈ gru560(容量非原因) |

评测规范:全 496 pairs;O4 用 `--qvel-obs` 真值分支(replay 逐位一致);预测 npz 含 checkpoint SHA16/block/ctx 元数据。审计:`audit_v31/v5_verdict.md`。
