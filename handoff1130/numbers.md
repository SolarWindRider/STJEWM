# 常用数字速查(numbers.md)

> **目录(自上而下为时间顺序;最新权威节在底部)**:State 闭环(E1/E2 旧协议)→ 机制数字(mech_0917_b)→ pixel/规模/SIGReg/能效/探针/SpWM/Trace 消融 → 37-cell 三 seed → λ control → 动力学/遮蔽/CSR → 地板 → γ 剂量 → λ 多 seed → E9 扩样 → P13 → utility → G2 AUROC → E4 → **AGR(2026-11-24,主控制指标)** → LeWM 核查 → v4 目标地板 → v4 潜空间质检 → v4 闭环全量(主控制权威)→ v4 改进臂 → P1 频率 → P2 synthetic → P3 因子矩阵(SUPERSEDED + 修正版)→ **cf_round_v2(P1 反事实基准,最新)→ act_head 外科臂 → v5 可观测性矩阵判定(2026-12-10,最新)**


**每个数字后括号 = 出处文件。**全部为最终修复代际(2026-09-16/17)。冲突时以 journal_prep 原表为准。

## State 闭环(E1/E2,G5 paired,13 模型 × 3 seeds)

| 模型 | pooled cos | 出处 |
|---|---|---|
| STJEWM-trace | 0.118±0.012 | G5_multiseed/ |
| STJEWM-spike | 0.213±0.016 | 同上 |
| LeWM-v2 | 0.196±0.018 | 同上 |
| LIF-Transformer | 0.001±0.002(塌缩) | 同上 |
| Stacked-LIF-trace | 0.017±0.009 | 同上 |
| ALIF-timecell | 0.028±0.021 | 同上 |
| Stacked-LIF-free | 0.030±0.002 | 同上 |

- seed 翻转:0(簇结构 seed 稳定)(⚠️库外 `agg_final/g5_multiseed.json`;**G5/B2 汇总不在 journal_prep**)
- trace env-SR **0.310**(100-cell,train seed 0)= 全场最高,与 LIF-Transformer **0.308** 并列(差 −0.2 pp;次高 stacked_lif_trace 0.282、rate 0.264;GRU 0.158、LeWM 0.154);readout ρ 0.034;div ~1e-4;resp 0.26(G1/E1;审计包 results.csv)
- **pooled cos 口径 = 冻结协议闭环终局 cos_dist**(split×env×seed cells 合并),≠ teacher-forced 单步预测精度,两者不可互换

## Fig.2/3 机制数字(mech_0917_b 批次,2026-09-17 最终权重,库内被忽略目录)

c(20) pooled(`results/mech_0917_b/rollout/rollout_summary.md`,ckpt=最终代际 ✓):trace **0.032**、membrane **6.966**、gru **0.040**、lewm **0.205**、mlp 0.000、slif_trace 0.169、spike 16.852、hidden_leak 6.143。逐 env(trace:cartpole 0.0498 / cheetah 0.0140;gru:0.0146 / 0.0660)——**cartpole 上 trace 的 c20 高于 gru,pooled 排序由 cheetah 驱动**。
CSR↔env-SR Spearman:**+0.905(p=0.002)**(`results/mech_0917_b/scaling/scaling_summary.md:40`;n=8 架构,只作关联)
逐模型绝对 gain(g_obs / g_a 含量纲):`results/mech_0917_b/gain/gain_summary.md`(写作时与 CSR 并列)

## 证伪分析(LeWM-SR@0.05)

LIF-Tx 1.00(cos 0.000)、ALIF 0.95、SLIF-trace 0.94、MLP 0.88、trace 0.37(README §1)

## Pixel(E3,1690 cells)

- trace 0.115 / spike 0.177(最高);ALIF 0.003;SLIF×2/MLP/LIF-Tx 0.000;rate/no_trace/leak/membrane/LeWM/GRU 0.020–0.044(MAIN_TABLE_5M_PIXEL_FULL.md)
- 跨模态配对(1105 pairs):state env-SR 0.252 / cos 0.080 / LeWM-SR 0.679 ↔ pixel 0.147 / 0.045 / 0.800(`agg_final/cross_modality_paired.json` ⚠️库外)

## 规模轴(E5/E14)

- 严格判据(div range<0.5 且 resp max/min<5):仅 STJEWM-spike 与 LeWM 通过;10/12 失败;ALIF resp 5.7/9.9→**1937.9**(G16);MLP div 1.4e8(G16)(SCALE_INVARIANCE.md)
- 闭环(E14,in-union 4 env pooled env-SR):trace 0.35/0.35/0.30;LeWM 0.10/0.15/0.15;cheetah@G16 全 12 模型 0.00;cartpole trace 恒 1.00(E14_scale_closed_loop/)

## SIGReg(E7)

λ=0(cross_benchmark_F1,15 cells):cos **0.101→0.005**,LeWM-SR 0.37→0.99,env-SR 0.35→0.32;oodc_F2:cos 0.178→0.063,env-SR 0.00→0.03。**两 split 合并 21 cells**:λ=0 cos 0.022 / env-SR 0.238,vs λ=0.09 0.123 / 0.248、λ=0.01 0.109 / 0.276、λ=0.001 0.141 / 0.248(paired t=+1.31 ns)→ **表示层塌缩但控制不变**;不得写"SNN 天然不坍缩"(SIGREG_SWEEP.md + 审计包 e7_sigreg_cells.csv)

## 能效代理(G3/P11)

trace 3.37;SLIF-free 3.66;SLIF-trace 5.05;GRU/MLP/LeWM 9.76–10.24 MFLOP-equiv/token;LIF-Tx soma sparsity 98.4%、ALIF 96.1%(**不转化为加权节省**)(P11_energy_final/)

## 机制探针(S3/S4/M4/位置敏感性)

- S3:trace g_a 相对 LeWM ≈27×;action 响应跨全窗口持续(mech_0917/gain/)
- S4:obs 脉冲 1 步内归零(mech_0917/maskobs/)
- M4(真权重,2026-10-02):trace d_peak 0.005–0.011 / T_recover >50(nr100%)/ 持续对照 0.044–0.048 vs 瞬态残差 0.017–0.028;LeWM d_peak 13.7–21.1 / 瞬时恢复;GRU 指数 4–13 步(`results/mech_0917/transient/transient_summary.md`)
- 位置敏感性:trace 0.23–1.27 全窗口;LeWM 末位 0.018、其余 1.5e-4(`results/actionctx_ablation/imag_position_sensitivity.json`)
- obs-embedding event_rho:0.9982(单 cell 实测);G1 批量均值 0.814

## Spiking-WM(E11)

严格子树加载 82–96 tensors、7.23–7.48M 参数、12 tasks;within-episode ρ 0.10–0.84(spiking_wm_final_20260916/ ⚠️库外)

## Trace 消融(E9,最终 ckpt × {cartpole, cheetah};每条件每环境 **10 episodes**,探索性)

| 模式 | cartpole envSR | cartpole cos | cheetah envSR | cheetah cos |
|---|---|---|---|---|
| baseline | 0.60 | 0.240 | 0.00 | 0.095 |
| event_window | 0.60 | 0.227 | 0.00 | 0.096 |
| non_event_window | 0.70 | 0.231 | 0.10 | 0.089 |
| random_window | 0.70 | 0.221 | 0.00 | 0.086 |
| ablate_all | 0.70 | 0.205 | 0.00 | 0.075 |
| cem_rollout_ablation | 0.70 | 0.205 | 0.00 | 0.075 |

(干预仅作用于 CEM 候选评分中的 `model.predict` 通路,见 protocol.md §2.6;样本量不足以证必要性/非必要性;`trace_ablation_final/` ⚠️库外,逐条件表在审计包 `e9_per_condition.csv`)

## 协议常数(数字审稿人会问)

pad_obs 128 / action_dim 56 / history_size 1 / horizon 25 / budget 50 / goal_offset 25 / CEM 300-30-10(pusht 30)/ embed 192 / 状态 128 维(零填充)/ **trace stack n_layers=4**(protocol.md §1)/ state 每 episode 2 次 planning;pixel H5 first-action、50 次 planning
**参数(2026-10-21 实测)**:state trace 总 10.523M = 冻结 ViT 5.459M + 可训练 **5.064M**;pixel trace 10.461M / 5.002M;基线全可训练 lewm 4.970M、gru 5.132M、mlp 5.001M;5M 口径 = 可训练参数(4.97–5.13M)

## 主图 Fig.5 相关系数(2026-10-22 从 scaling_summary.json 直接复算)

| 关联 | n=8 | n=6(去 MLP/SLIF) | p(n=8) | 来源 |
|---|---|---|---|---|
| ρ(c20, env-SR) | **−0.190** | +0.086 | 0.65(ns) | `results/mech_0917_b/scaling/scaling_summary.json` spearman_n8.c20 |
| ρ(CSR, env-SR) | **+0.905** | +0.886 | 0.002 | 同上 spearman_n8.csr / spearman_n6_no_mlp_slif.csr |

写作口径:小样本描述性关联,禁 causal/universal(claims_evidence §3.3、§6)。

## 37-cell 三训练 seed 配对闭环(2026-11-20;审计包 per_seed_summary.csv / paired_episodes.csv)

网格 = cross_benchmark_F1(15)+ generalist_16env(16)+ oodc_F2(6)= 37 cells;三 seed 共用同一评测流(eval seed 0,episode_idx/init 逐位一致)。**只代表该 37-cell 网格;Fig.1b 的 100-cell 仅 seed 0。**

| 模型 | seed0 | seed1 | seed2 | 均值±sd |
|---|---|---|---|---|
| Trace | 0.2595 | 0.2541 | 0.2757 | 0.263±0.011 |
| LIF-Tx | 0.2757 | 0.2595 | 0.2649 | 0.267±0.008 |
| LeWM | 0.1297 | 0.1297 | 0.1514 | 0.137±0.013 |
| GRU | 0.1135 | 0.1459 | 0.1459 | 0.135±0.019 |

配对差(pp,胜/平/负):Trace−GRU **+14.6(9/27/1)/+10.8(8/29/0)/+13.0(13/22/2)**;Trace−LeWM **+13.0(8/29/0)/+12.4(10/26/1)/+12.4(12/23/2)**;Trace−LIF-Tx **−1.6(2/29/6)/−0.5(4/29/4)/+1.1(4/31/2)**(方向翻转 → 只能写"相当")。

## λ 辅助解码器:matched continued-training control(2026-11-22~23;审计包 lambda_*.csv)

E1 同 100 cells 逐 episode 配对(5 条件 episode_idx/init/goal 100/100 一致)。control = 同日程 312 步继续训练、λ_decode=0。

| 条件 | env-SR | vs 原 ckpt | **vs control**(cell bootstrap 95% CI,20k,seed 0) |
|---|---|---|---|
| λ=0(原 ckpt) | 0.310 | — | — |
| λ=0 继续训练 control | 0.260 | −5.0 [−8.2, −2.0] | — |
| λ=0.1 | 0.270 | −4.0 [−8.0, −0.2] | +1.0 [−1.2, +3.4] |
| **λ=1** | 0.224 | −8.6 [−12.2, −5.2] | **−3.6 [−5.8, −1.2]** |
| λ=10 | 0.254 | −5.6 [−9.6, −2.0] | −0.6 [−2.2, +1.0] |

split-cluster bootstrap(10 splits):+1.0 [0.0, +2.0] / −3.6 [−4.5, −2.6] / −0.6 [−2.0, +0.3]。**只有 λ=1 相对 control 有额外下降;无单调剂量效应;单训练 seed。**

c20(dose 协议):原 1.36e-4 / control **2.4e-7**(继续训练保持收缩)/ λ=0.1 34.7 / λ=1 46.3 / λ=10 20.8(三臂翻转为放大)。

**独立 probe(冻结 latent,同划分,episode 级 75/25;审计包 probe_control_comparison.csv)**:

| ckpt | linear ridge R² | MLP R²(3 probe seeds) |
|---|---|---|
| orig | −1.828 | −0.231±0.089 |
| control | 0.013 | −0.171±0.391 |
| λ=0.1 | −0.085 | 0.104±0.021 |
| λ=1 | 0.103 | 0.236±0.039 |
| λ=10 | −0.102 | 0.260±0.012 |

线性可访问性增益**小且非单调**;共训 decoder head 的 receipt 分(0.094/0.304/0.331)**非 held-out**(验证尾在训练 shuffle 内),不得作可访问性证据。

## oodc_F1 同 split 三训练 seed 动力学(2026-11-23;4 层 trace;审计包 oodc_F1_dynamics_summary.csv)

pooled c20:trace **0.0319 / 0.0164 / 0.0185** vs GRU **0.0403 / 0.0293 / 0.0887**(trace<gru 3/3);逐 env:cheetah trace<gru 3/3(0.0140/0.0162/0.0083 vs 0.0660/0.0485/0.1483),**cartpole trace≥gru 3/3**(0.0498/0.0165/0.0288 vs 0.0146/0.0102/0.0290)——排序是环境依赖的,非因果机制。不对称:trace g_a/g_o = 30/20/83×;GRU 反向 329/573/245×(3/3)。seed0 与已发表值逐位一致。

## 剂量匹配遮蔽(2026-11-22;审计包 maskdose_*.csv)

同总元素数(0.25D,四舍五入≥1:cartpole 1 维、cheetah 2 维):scatter25/last25 位移比 Trace **2.23 / 3.20**(cartpole/cheetah)、GRU 0.09/0.06、LeWM 0.06/0.03、Membrane 0.25/0.55;win25(27× 剂量)/last25:Trace 4.3/4.6,GRU 1.1/1.0,LeWM 1.0/1.0。输入 ΔL2%:A≈B(−1.2/−0.9;−0.4/−0.4),win25 −37.2/−13.0。**仅 representation displacement,未做闭环。**

## CSR 两口径、floor 与 Fig.4b 口径(2026-11-20)

CSR_env(逐 env 比值再平均,Fig.5b)vs CSR_pooled(均值比,Fig.4a 坐标):trace 32.5 / 30.2;GRU 0.00292 / 0.00304;**SLIF-trace 2.81e4 / 4.65**(cheetah 的 g_o=0 → 逐 env 比值 2.3e5,1e-8 加数伪影,**不是真实有限敏感度**)。ρ(CSR, env-SR):+0.905(原)/ +0.929(均值比)/ +0.893(去 SLIF);ρ(c20, env-SR) −0.190(p=0.65)。n=8 = 模型配置数。
Fig.4b 统计单位 = 64 窗/env × 2 env = **128 窗**(± 为每窗两分支);h=5 用直接池化增益(v3 面板,SLIF obs h5 = 1.9e-4 实测;v1 的 17.9 为占位)。

## 像素 env-SR(E3;与 state 执行协议不同)

Trace 0.172 / spike-only 0.177 / MLP 0.178 / LeWM 0.091(pixel 为 first-action MPC,不得与 state 的分段开环混报)。

## Fig.1c 相关复算(2026-11-20)

teacher-forced rollout 相对 L2(h=1)vs env-SR:ρ=+0.238(全 8)/+0.886(去空心);线性 probe R² vs env-SR:**ρ=−0.786**(全 8)/−0.943(去空心)→ 解离核心成立。

## 参照地板(2026-11-23;同 E1 实例 manifest;`zero_action_per_env.csv`、`random_baseline_per_cell.csv`)

| 策略 | pooled env-SR |
|---|---|
| **零动作(保持不动 50 步)** | **0.477**(99 cells) |
| 随机均匀动作(10 seeds × 5 eps/cell) | 0.356(97 cells) |
| Trace(CEM,E1) | 0.311 |

零动作逐 env:ball_in_cup/cartpole/fish/humanoid_CMU 1.00;cheetah/finger/stacker 0.80;hopper 0.60;reacher/pendulum 0.20;其余 0.00(delayed_t_maze、tworoom 0.00)。随机逐 env:cartpole 0.99、ball_in_cup 1.00、fish 0.985、stacker 0.80、finger 0.61、delayed_t_maze 0.53、cheetah 0.25。**Trace 在 33/99 cells 低于零动作;58/97 cells 随机 ≥ 全部模型。**

## 动作通路剂量响应(γ 缩放 planner 可见的动作差异;`dose_response_summary.csv`)

γ=1(sham)0.303;γ=0.75 0.307(+0.41 pp [−2.68, +3.71]);γ=0.5 0.332(+2.89 pp [−0.62, +6.19])。

## 可复现性(`rerun_noise_summary.json`)

同会话 4 次同配置运行逐 episode 一致(agreement 1.000,aggregate 0.3031);9 月 E1 原始运行 0.3113,与今日运行 agreement 0.909(偏移 +0.82 pp)。

## λ 多训练 seed(`lambda_multiseed_summary.csv`;每 seed 100 cells)

| seed | orig | control | λ=0.1 | λ=1 | λ=10 |
|---|---|---|---|---|---|
| 0 | 0.310 | 0.260 | 0.270 | 0.224 | 0.254 |
| 1 | 0.266 | 0.258 | 0.298 | 0.272 | 0.306 |
| 2 | 0.322 | 0.260 | 0.258 | 0.256 | 0.312 |

对 control 的配对差:λ=1 −3.6 [−5.8,−1.2] / +1.4 [+0.4,+2.4] / −0.4 [−4.4,+3.6];λ=10 −0.6 / +4.8 [+2.4,+7.4] / +5.2 [+2.8,+8.0];λ=0.1 +1.0 / +4.0 [+2.2,+5.8] / −0.2。
独立 probe 线性 R²(orig/control/λ臂):seed0 −1.83/0.01/−0.09~0.10;seed1 −30.1/−4.76/0.06~0.17;seed2 −2.13/−0.78/−0.29~0.03;MLP R²(λ臂)0.10–0.34。

## E9 扩样(4 envs × 6 模式 × 50 eps;`e9_expanded_per_condition.csv`)

baseline → ablate_all:cartpole 0.68→0.72(+4 [0,+10]);cheetah 0.14→0.10(−4 [−14,+6]);pendulum 0.08→0.12(+4 [−4,+12]);**finger 0.20→0.60(+40 [+24,+56])**。

## P13 多 epoch(3 vs 1,97 cells;`p13_multiepoch_summary.csv`)

Trace 0.303 vs 0.311(−0.8);GRU 0.210 vs 0.163(+4.7);LeWM 0.167 vs 0.159(+0.8)。

## utility(最终代际;`utility_final_gen/`;摘要 `utility_*_summary.csv`)

- 样本效率(1%→100% 数据,4 envs):Trace 0.392→0.417;LeWM 0.159→0.400;MLP 0.000→0.125;GRU 0.150→0.217;spike 0.392→0.383;rate 0.342→0.359。
- 潜-物理梯度 signed 相关(4 envs 均值):Trace −0.135;spike −0.125;rate +0.027;no_trace/membrane −0.477;hidden_leak −0.486;ALIF −0.035;SLIF-trace −0.027;SLIF-free +0.054;LeWM −0.633;GRU −0.064;MLP −0.260。
- 数据预算(6 envs × 5 eps):Trace 0.500/0.433/0.467(0.5×/1×/2×);spike 0.267/0.333/0.467;MLP 0.467/0.400/0.500。
- 零样本跨环境(G14 → walker/humanoid):全部模型 0.00(full-G16 亦 0.00;零动作 0.00)。

## G2 事件类型 AUROC(676 probes;`g2_event_auroc_summary.csv`)

Trace contact/high/low = 0.583/0.572/0.569;GRU 0.589/0.585/0.568;LeWM 0.623/0.610/0.593;LIF-Tx 0.654/0.618/0.602;MLP 0.502/0.509/0.496;delayed_t_maze cue_state:Trace 0.198、GRU 0.881、LeWM 0.945。

## E4 held-out(排除 26 个泄漏 cells;`e4_per_model_ci.csv`)

Trace 0.305 [0.19, 0.43];stacked_lif_trace 0.295;LIF-Tx 0.275;SLIF-free/MLP 0.255;GRU 0.170;LeWM 0.160(n=40 cells/模型,CI 重叠)。

## 主动运动目标协议 AGR(2026-11-24;`active_goal_summary.csv`、`active_goal_paired_vs_trace.csv`、`active_goal_per_env.csv`)

实例:目标 ≥2×成功容差 且 零动作 50 步不可达;13 模型 × 81 cells(12 DMC envs)× 5 eps;零动作地板 **0.0000**(78/78,有效性检查);**随机地板 0.031**(78 cells × 50 eps)。

| 模型 | AGR env-SR | vs 随机 |
|---|---|---|
| LIF-Tx / rate-only / MLP | 0.049 | +1.84 |
| ALIF | 0.044 | +1.34 |
| Trace / spike-only / SLIF-trace | 0.040 | +0.85 |
| membrane / no_trace | 0.027 | −0.39 |
| SLIF-free | 0.022 | −0.88 |
| GRU | 0.015 | −1.62 |
| LeWM / hidden_leak | 0.012 | −1.87 |

Trace 配对差:vs GRU +2.47 [+0.49, +4.69];vs LeWM +2.72 [+0.99, +4.69];vs hidden_leak +2.72 [+0.74, +4.94];vs LIF-Tx −0.99 [−4.20, +1.98];vs SLIF-trace/spike 0.00;vs rate/MLP −0.99;vs ALIF −0.49;vs membrane/no_trace +1.23 [−1.23, +3.70];vs SLIF-free +1.73 [−0.49, +3.95]。每模型 405 episodes,SR≈0.04 时 SE≈1 pp。
逐环境(Trace):cartpole 0.23(随机 0.08)、finger 0.11(0.09)、walker 0.06(0.08)、hopper 0.03、cheetah 0.00(0.08);dog/fish/humanoid/humanoid_CMU/pendulum/quadruped 全模型 0.00。
各环境合格目标数:200(finger 102);ball_in_cup 0。

## LeWM 核查(2026-11-24;`audit.md` v9;`lewm_check/`)

**论文 LeWM**(arXiv 2603.19312v1):4 个像素任务、每任务单独训练 18.03M 模型(编码器 5.50M + 预测器 10.79M)、10 个 epoch。成功率 Two-Room 87 / Reacher 86 / Push-T 78(Fig. 6;Table 5 三 seed 96.0±2.83)/ Cube 79;随机 0 / 10 / 2 / 48。
**本机官方栈复现**:PushT 44/50 = 88%(随机 1–2/50);TwoRoom 44/50 = 88%(随机 11/50)。
**官方权重 + 官方规划器 × 我们的环境循环**(PushT,同 50 个 episode):我们的 `_set_env_state` + 渲染首帧 88%;我们的初始化 + 数据集首帧 86%;官方 `_set_state` 90% / 90%。
**忠实状态版 LeWM**(官方预测器模块/损失/动作块/CEM,MLP 状态编码器,12.69M;`h9_learning_curve.json`):lr 5e-5,2 万 → 16 万步(≈ 论文 10 epoch)每 2 万步 → 77.1 / 83.3 / 77.1 / 87.5 / 81.3 / 83.3 / 91.7 / **89.6%**(43/48);lr 2e-4,3 万 → 10 万步每 1 万步 → 75.0 / 75.0 / 81.3 / 87.5 / 83.3 / 87.5 / 89.6 / 87.5%。48 episodes 的 SE ≈ 4–6 pp。单步误差 1.7–2.2 vs 不动 101–107;25 步开环终点/起始距离 0.049–0.051;规划动作平均幅值 0.145–0.161(专家 0.135)。
**回放专家动作(无模型)**:47/48。
**我们的基线架构**(PushT 单环境分布内,各 9 万步 / 1160 万样本):基准配置(history 1)5k/10k/20k/40k/60k/90k 步 → 0.06/0.04/0.02/0.00/0.04/**0.00**;论文式配置(history 3、6 层、192 维,目标对齐已修)→ 0.04/0/0/0/0/**0**;25 步开环终点/起始距离 1.10(5k)→ 1.50(20k);`lewm_baseline_v2` 1.90。
**基准训练配置**:1 epoch、batch 32、5,000 步、16 环境 × 10,000 窗口 = 160,000 样本;`lewm_baseline_v2` 3 层、embed 288、4.97M。
**13 个 `generalist_16env` 模型在 PushT 上的单步 latent 预测 R²**:全部为负(LeWM-v2 −0.44、GRU −2.88、membrane/no_trace −0.37、LIF-Tx −169、SLIF-trace −1622、MLP −1.4e7;ST-JEWM 系 latent 范数≈1e-3,尺度敏感)。
**CEM 提议分布对照**(直接状态动力学 MLP,我们的 CEM):σ=1.0 → 20%,σ=0.21(= 数据动作 std)→ 36%;执行动作平均幅值 0.65 vs 0.20。
**DMC 末态 vs 任一时刻成功**(AGR 目标,13 模型 × 6 环境 × 10 eps):Trace 3/60 → 12/60;LeWM-v2 5/60 → 11/60;LIF-Tx 2/60 → 14/60;MLP 4/60 → 13/60。fish 0 → 0.3–0.9;finger → 0.1–0.5;cartpole / walker / humanoid 不变。
**DMC 零速度初态**(记录动作从静止重放 25 步,落入容差的比例;起点即已在容差内的比例):walker 17%(9%)/ hopper 21%(14%)/ quadruped 11%(2%)/ humanoid 0.5%(0%)/ cheetah 86%(13%)/ cartpole 49%(49%)/ pendulum 31%(24%)/ humanoid_cmu 88%(82%)/ finger 80%(69%)/ fish 93%(89%)/ stacker 86%(84%)/ ball_in_cup 100%(100%)。

## v4 目标设计与地板(2026-11-25;`/data/lx/tmp/results/v4_pilot/_floors`,每格 20 episodes,随机 10 次重复;任一时刻成功率)

| 环境 | 物理步长 (ms) | 容差 | 起点已在容差内 | 25 步位移中位数 / 容差 | 零动作地板 | 随机地板 | AGR 合格目标 | AGR 随机地板 |
|---|---|---|---|---|---|---|---|---|
| cartpole | 10 | 0.50 | 44% | 1.22 | 1.00 | 1.00 | 0 | — |
| pendulum | 20 | 0.50 | 26% | 2.20 | 1.00 | 1.00 | 0 | — |
| finger | 10 | 0.30 | 66% | 0.69 | 0.95 | 0.98 | 32 | 0.16 |
| ball_in_cup | 2 | 0.10 | 100% | 0.13 | 1.00 | 1.00 | 0 | — |
| cheetah | 10 | 0.10 | 16% | 1.47 | 0.80 | 0.92 | ≥200 | 0.33 |
| walker | 2.5 | 0.10 | 10% | 2.20 | 1.00 | 0.76 | ≥200 | 0.22 |
| hopper | 5 | 0.10 | 15% | 2.27 | 0.95 | 0.71 | ≥200 | 0.31 |
| quadruped | 5 | 0.10 | 3% | 2.00 | 1.00 | 1.00 | 1 | — |
| humanoid | 5 | 0.10 | 0% | 4.16 | 0.00 | 0.00 | ≥200 | 0.005 |
| humanoid_CMU | 2 | 0.10 | 82% | 0.72 | 1.00 | 1.00 | 1 | — |
| dog | 5 | 0.10 | 0% | 2.12 | 0.00 | 0.01 | ≥200 | 0.00 |
| fish | 4 | 0.10 | 91% | 0.40 | 1.00 | 1.00 | 19 | — |
| stacker | 1 | 0.10 | 84% | 0.24 | 1.00 | 1.00 | 15 | — |
| reacher | 20 | 0.05 | 7% | 3.08 | 0.10 | 0.25 | ≥200 | 0.215 |
| pusht | — | 原生 | — | — | 0.05 | 0.07 | 不适用 | — |
| tworoom | — | 16 px | — | — | 0.15 | 0.34 | ≥200 | 0.065 |

"起点已在容差内"与"25 步位移中位数 / 容差"取自评测数据(`data/dm_control/eval_fullstate/`,同一 episode 内 t 与 t+25 的 qpos)。AGR 合格目标 = 起点位移 ≥ 2 倍容差且零动作 50 步内到不了;扫描在 200 个合格目标或 4000 个位移合格候选处停止。

## v4 潜空间质检 seed-0(2026-11-26;13 模型 × 99 model-split-env 格 = 1287 次测量(每模型 99);`handoff1130/latent_qa_seed0.csv`)

单步 latent 预测 R²(相对"复制上一帧",>0 即优于复制)与一个规划视界的开环相对误差:

| model | median R2_1step | frac R2>0 | median rollout rel err |
|---|---|---|---|
| stjewm_trace_only | −11.354 | 0.06 | 32.52 |
| stjewm_spike_only | **+0.395** | **1.00** | 5.45 |
| stjewm_rate_only | −0.759 | 0.02 | 9.57 |
| stjewm_membrane_readout | −0.688 | 0.09 | 217.41 |
| stjewm_no_trace | −0.688 | 0.09 | 217.41 |
| stjewm_hidden_leak | −1.411 | 0.14 | 204.46 |
| alif_timecell_baseline | −0.259 | 0.28 | 271376 |
| lif_transformer_baseline | −2.123 | 0.29 | 5.22 |
| stacked_lif_trace | **+0.473** | **1.00** | 16.29 |
| stacked_lif_free | −60.931 | 0.00 | 45.40 |
| gru_baseline | −5.348 | 0.03 | 74.90 |
| mlp_baseline | −6.4e9(退化) | 0.00 | nan |
| lewm_baseline | **+0.711** | 0.89 | **1.13** |

三个结论:(1) 只有 LeWM、stacked_lif_trace、stjewm_spike_only 学到优于复制的单步潜动力学;(2) **trace 读出损害单步预测**(trace −11.4 vs spike +0.4,同核同训练),且与闭环先导一致——只有 LeWM 能控制;(3) **单步准 ≠ 能规划**:stacked_lif_trace 与 spike_only 在全部环境 R²>0 却不能控制(先导 pusht 0.05 = 地板),它们的开环漂移(5.5 / 16.3)远大于 LeWM(1.13)——规划需要的是多步动作条件化 rollout 的稳定性,不只是单步精度。另:**no_trace 与 membrane_readout 权重逐位相同**(同为 z = h_t),"6 读出"消融实际只有 5 个独立臂;mlp 的潜空间几乎不动(范数 ~0.37),其比值退化无意义。

### 3-seed 扩展(2026-11-27;2457 次测量,`/data/lx/tmp/results/v4_qa/latent_qa_all.csv`)

全种子跨模型中位数与逐种子稳定性(种子间无翻转):trace_only −14.0(−11.4/−45.4/−37.5)、spike_only **+0.40**(+0.40/+0.41/+0.42)、stacked_lif_trace **+0.47**(+0.47/+0.46/+0.47)、lewm **+0.61**(+0.71/+0.53/+0.53)、gru −5.35、stacked_lif_free −46.0、mlp 退化。开环漂移中位数:lewm **1.50**、spike_only 5.4、stacked_lif_trace 23.6、trace_only 137.9。**动作判别探针**(同窗口 64 候选中记录动作的排名百分位):LeWM 0.92–0.99(hit@1% 70% @pusht),全部 SNN 臂 0.44–0.58(=随机)——多步 rollout 动作响应缺失是 SNN 不能控制的直接瓶颈;由此启动 6 个改进臂(FiLM 动作调制、三源融合读出、动作对比损失、自由滚动损失;`code/scripts/v4_arms.sh`)。

## v4 闭环全量结果(2026-11-27;13 模型 × 3 seeds × 10 splits,4627 cells;`results/journal_prep/v4/summary.md` + v4_cells.csv + v4_floors.csv)

**协议**:修正后 v4(数据尺度 CEM 提议、预算内任一时刻成功、带速度初态、官方 history_len=1 滚动、预算 4 万步、E1+E4 每格 50 episodes)。三个报告集合:official_all(全部 140 格/模型)、official_informative(零动作地板 < 0.5 的 38 格/模型)、agr(主动目标 62 格/模型;PushT 无标量容差不适用、delayed_t_maze 同,均记 agr-na)。平凡环境(零动作地板 ≥ 0.5):cartpole、pendulum、ball_in_cup、finger、cheetah、walker、hopper、quadruped、humanoid_cmu、fish、stacker——其 official 数字无控制含义。全量地板(50 eps):pusht 零动作 0.00/随机 0.03;tworoom 0.06/0.22;reacher 0.06/0.22;dog 0.04/0.00;humanoid 0.00/0.00;delayed_t_maze 0.40/0.44。

**AGR(62 格/模型,主控制指标)**:

| model | any-step SR | 超出随机地板 [95% CI] (pp) | final-state SR |
|---|---|---|---|
| stjewm_trace_only | 0.195 | +0.1 [−1.2, +1.4] | 0.016 |
| stjewm_spike_only | 0.199 | +0.1 [−1.0, +1.3] | — |
| stjewm_rate_only | 0.201 | +0.2 [−1.2, +1.6] | 0.012 |
| stjewm_membrane_readout / no_trace | 0.122 | −4.8 [−7.9, −1.6] | 0.009 |
| stjewm_hidden_leak | 0.122 | −4.4 [−8.6, +0.3] | 0.005 |
| alif_timecell_baseline | 0.181 | −1.1 [−2.9, +0.8] | 0.012 |
| lif_transformer_baseline | 0.195 | +0.3 [−1.0, +1.7] | 0.019 |
| stacked_lif_trace | 0.198 | +0.8 [−0.9, +2.5] | 0.020 |
| stacked_lif_free | 0.192 | +0.3 [−1.7, +2.2] | 0.006 |
| gru_baseline | 0.133 | −4.3 [−7.6, −1.2] | 0.005 |
| mlp_baseline | 0.206 | +1.0 [−0.5, +2.5] | 0.014 |
| **lewm_baseline** | **0.408** | **+21.9 [+14.9, +28.7]** | **0.141** |

paired(同格同 seed,trace − model):lewm **−21.3 pp [−28.0, −14.8]**(W/T/L 10/10/42);其余模型全部 CI 跨零或为正(trace 不劣于任何 SNN/基线)。

**official_informative(38 格/模型)**:除 lewm 外全部 0.114–0.137(超额 ≈ 0);lewm 0.260(+13.8 [+7.0, +21.5]);paired trace−lewm −14.0 [−21.5, −7.3]。official_all(140 格)被平凡环境支配(全部 0.55–0.73),仅作透明性报告。

**头条结论(诚实负面结果)**:修正协议下,ST-JEWM 全部读出变体与全部自研 SNN/连续基线的闭环控制不超过随机地板;唯一显著高于地板的是忠实结构 LeWM(AGR +21.9 pp)。潜空间质检(同检查点)显示只有 LeWM(+0.71)/stacked_lif_trace(+0.47)/spike_only(+0.40) 单步 R²>0,而它们的开环漂移(5.5–16.3)远大于 LeWM(1.13)——单步精度不转化为控制。trace 读出的单步 R²(−11.4)显著差于 spike(+0.40)。no_trace ≡ membrane_readout(权重逐位相同),6 读出实为 5 臂。

### v4 改进臂结果(2026-11-27;6 臂 generalist 4 万步;`/data/lx/tmp/results/v4_arms/`)

针对动作判别瓶颈的四个机制修复(FiLM 动作调制、s/r/c 三源融合读出、动作对比 hinge(λ=0.5, margin=1)、自由滚动损失(λ=0.3, k=5))**均未修复动作无响应,且对比/滚动臂训练发散**:

- AGR(8 环境可评格):全部臂 0.16–0.18(LeWM 0.408);pusht 0.02–0.06 ≈ 地板。
- 探针:全部臂排名百分位 0.44–0.56(=随机)。对比臂(act_con/rollout)潜范数爆炸至 1.1e3–2.6e4(健康 ~1.5–15),单步 MSE ~1.5e8,R² ~−2e5——hinge 归零是两个垃圾预测互相抵消的假象。FiLM-only 臂(spike_film_h3)R² +0.50 健康但候选间响应差 ~0.0005(=动作无关)。
- H3 对照(spike_only_h3):R² +0.45/+0.47/+0.51 健康,排名仍随机——**H3 上下文不解决动作无响应**。

**剩余最强假设(下一步可测)**:LeWM 的动作条件化来自 transformer 预测器内**逐 block 的 AdaLN** + **stride-5 动作块**——每个动作 token 负责 5 个环境步的运动,信号被集中;而 SNN 逐步注入动作,单步动作信号相对状态电流可忽略(随机数据下尤甚)。对应可测改动:按 LeWM 方式给 SNN 用 stride-5 动作块(每块一次 FiLM 注入),而非逐步注入。再往后是结构性选项(动作门控的循环门、容量对齐 12.7M)。**诚实结论:四个有据可依的机制修复全部失败,差距可能是结构性的(transformer+AdaLN 注意力式动作条件化 vs 加法电流注入),不保证可追平。**

### P1 动作频率响应诊断(2026-11-27;5 模型 × 3 seeds × 3 环境 = 45 测量;`results/journal_prep/v4/p1_freq_summary.csv` 与 `/data/lx/tmp/results/p1_freq/`)

正弦稳态逐维增益中位数(ω=π/8 → π,驱动 RMS 匹配环境动作统计):

| model | gain π/8 | gain π | DC 增益 | 脉冲保持 K5→K25 | K25/K5 | act/state | eff_rank(K25,IID) |
|---|---|---|---|---|---|---|---|
| stjewm_spike_only | 0.005–0.013 | 0.002–0.005 | 7.2–30.7 | 0.69–0.71 → 1.56–1.73(**增长**) | 2.3–2.4 | 0.95–1.00 | 14.7–17.1 |
| stjewm_trace_only | 0.008–0.047 | 0.008–0.013 | 3.6–13.9 | 0.15–0.40 → 0.15–0.30(衰减) | 0.66–0.90 | 0.74–1.17 | 1.6–2.7 |
| stacked_lif_trace | 0.039–0.162 | 0.003–0.006 | 20.7–96.0 | 0.29–0.48 → **0.00–0.30** | ≤0.38(reacher=0) | ≈1.00 | 1.1–1.3 |
| gru_baseline | 0.049–0.157 | 0.007–0.012 | 23.3–100.0 | 0.37–0.44 → 0.35–0.64 | 0.93–1.74 | 0.98–1.03 | 1.8–3.1 |
| lewm_baseline | **0.102–0.225** | **0.018–0.044** | 26.1–94.6 | 0.18–0.49 → 0.11–0.56(衰减) | 0.63–0.83 | 0.75–1.38 | 5.1–9.6 |

**P1 判定:频率依赖存在且跨种子稳定,H1 不被证伪**。三个可重复的模型间差异:
1. **动作增益绝对量级**:LeWM 在所有频率下逐维增益是 spike_only 的 10–40 倍(π/8:0.10–0.24 vs 0.004–0.015);GRU/stacked 接近 LeWM 形状但量级略低。
2. **持续周期驱动的抑制**:spike/trace 对正弦驱动的稳态增益塌到近乎零(且远小于其 DC/脉冲响应)——门控迹与胞体在持续输入下适应掉周期分量;LeWM/GRU 的衰减平缓得多。
3. **脉冲响应的时间组织相反**:spike 的早期脉冲影响随视界**积累**(K25/K5 ≈ 2.3–2.4),LeWM/stacked **衰减**(0.0–0.83)。
全部模型均为低通;eff_rank:spike 响应协方差分布最广(15–17)但幅度小,LeWM 集中(5–10)且幅度大。

**对 P3 的指向**:K=5 ordered-block 驱动恰好避开"持续周期驱动被适应抑制"的问题(块内信号保持、块间等效于低频)——与 LeWM 的 action_block 结构一致。继续 P2(synthetic 已知动力学验证)→ P3(K×τ 因子)。

### P2 synthetic 已知动力学基准(2026-11-30;3 seeds × 5 模型 × 3 动作时间结构 = 45 训练+评测;`/data/lx/tmp/results/p2_synth/`)

线性系统 x_{t+1} = A x_t + B a_t(state 8、action 2、特征值 0.30–0.99 快慢混合、B 正交列、o = tanh(Mx) 可逆观测)。动作时间结构三条件(边际分布匹配):IID / AR(1) ρ=0.8 / block-5 分段常值。CAF = 模型预测的动作两两潜差与真实状态两两差的余弦中位数(ridge 探针映射)。

| model | CAF iid | CAF ar1(平滑) | CAF block5 | 种子 CAF(三 seed) |
|---|---|---|---|---|
| **snn_spike** | **0.951** | **0.989** | **0.979** | 0.93–0.99,极差 ≤0.03 |
| snn_trace | 0.556 | 0.757 | 0.708 | 0.53–0.77 |
| gru | 0.955 | 0.953 | 0.939 | 0.93–0.96 |
| mlp | 0.826 | 0.411 | 0.591 | 0.30–0.91(不稳定) |
| lewm_block(官方 stride-5) | 0.547 | 0.623 | 0.578 | 0.41–0.74(不稳定) |
| (全部) gramian_overlap(W_H top-2 子空间) | | | | 0.87–1.00 |

(三 seed 逐格值见 `/data/lx/tmp/results/p2_synth/p2_final_summary.json`;早期版本表 0.959/0.979 系末次写入而非中位数,已更正。)

**P2 判定(关键机制发现)**:在线性已知动力学系统上,**SNN spike 读出学到的反事实动作效应预测(CAF 0.96–0.99,种子极差 ≤0.009)匹配 GRU 并显著超过官方 stride-5 LeWM 式预测器(0.55–0.62,种子不稳定 0.27)**。因此——
1. "SNN 架构无法表示动作条件化"被否定:P1 的动作无响应**不是架构固有能力缺陷**,而是真实数据域(物理速率随机动作、长视界、非线性)下的训练/可辨识性问题;
2. LeWM 式 stride-5 块预测器在合成系统上并不优于逐逐步注入的模型——其在真实数据上的优势另有来源(容量、数据管线、训练配方),不是动作块的因果效应;
3. P3(K=5 ordered × τ 缩放)的检验目标相应精确化:**真实数据域中动作时间结构的可辨识性**,而非"块编码是否可行"。

### P3 因子矩阵结果(2026-12-02;8 臂 × generalist-16env × 4 万步;`/data/lx/tmp/results/p3_matrix/p3_eval_summary.json`)

> **⚠️ SUPERSEDED / INVALID(2026-12-07)**:本节为**配置泄漏首轮**的汇总(全部臂被 EXTRA_TRAIN_FLAGS 注入同一 K=5 ordered 配置,"逐格相同"由此产生,无信息量);且本表 k1 行数值系误填。**有效结果见下方"修正版因子矩阵结果"小节,以 eval JSON 逐 seed 重算为准。**本节仅作事故记录保留,不得引用。

| arm | cheetah | hopper | reacher | tworoom | walker | pusht | humanoid | dog |
|---|---|---|---|---|---|---|---|---|
| k1_nominal | 0.38 | 0.26 | 0.24 | 0.22 | 0.32 | 0.00 | 0.00 | 0.00 |
| k1_short(τ×0.5) | 0.42 | 0.24 | 0.14 | 0.12 | 0.20 | 0.04 | 0.02 | 0.00 |
| k1_long(τ×2) | 0.34 | 0.28 | 0.12 | 0.16 | 0.28 | 0.02 | 0.02 | 0.00 |
| k5ord_nominal(K=5 有序块) | 0.38 | 0.26 | 0.24 | 0.22 | 0.32 | 0.00 | 0.00 | 0.00 |
| k5ord_short | 0.42 | 0.24 | 0.14 | 0.12 | 0.20 | 0.04 | 0.02 | 0.00 |
| k5ord_long | 0.34 | 0.28 | 0.12 | 0.16 | 0.28 | 0.02 | 0.00 | 0.00 |
| k5mean(均值池化) | 0.38 | 0.18 | 0.10 | 0.26 | 0.18 | 0.02 | 0.00 | 0.00 |
| k5shuf(块内打乱) | 0.40 | 0.38 | 0.12 | 0.12 | 0.32 | 0.04 | 0.04 | 0.00 |

**P3 判定:H2/H3 证伪,时间尺度匹配假设不成立**。
1. **K=5 有序块 ≡ K=1 逐步注入**:六个环境逐格相同(k5ord_nominal 与 k1_nominal 逐位一致)——块内时间顺序经 SNN 胞体 3.5 步积分 + 加法注入后完全洗掉,有序信息不传递。
2. **时间尺度缩放效应小且混杂**:short τ 对 reacher(−10 pp)/tworoom(−10 pp)/walker(−12 pp)负面、pusht/humanoid +2–4 pp;long τ 对 pusht/reacher 负面、hopper +2 pp;无一致方向性匹配收益。
3. **编码消融**:mean_pool 对 reacher(−14 pp)/walker(−14 pp)负面;shuffled 对 hopper(+12 pp)正面——均为噪声级差异,无系统模式。
4. **全部 8 臂均不超过 v4 基线水平**(AGR/主动目标格),距 LeWM 0.408 差距未缩小。

**综合 P1–P3 诚实结论**:动作时间尺度匹配假设(H2/H3)在 ST-JEWM 上不成立。P1 证实频率依赖存在(低通 + 周期抑制 + 脉冲积累),P2 证实 SNN 架构在已知动力学上能学到近完美反事实动作效应(CAF 0.96–0.99),P3 证实块编码与时间尺度干预均无法在真实数据域恢复该能力——差距是真实数据域的结构性约束(物理速率随机动作的可辨识性不足),而非动作块编码或神经积分时间常数可调的参数。

### P3 修正版因子矩阵结果(2026-12-02;6 因子臂 × generalist × 4 万步,198 eval cells;EXTRA_TRAIN_FLAGS 配置泄漏已修复;2026-12-07 表格勘误)

> **勘误(2026-12-07)**:本节此前版本的 k1 行数值误填为 k5ord 行的值,并据此写出"K=5 ≡ K=1 逐格一致"的错误结论。下表为直接从 198 个 eval JSON 逐 seed 重算的正确值(`cf_round_v2/p3_integrity/p3_per_seed_results.csv`)。"23/24 聚合格相同"的说法**只属于作废的首轮**(配置泄漏使两条件为同一 checkpoint),对修正版不成立。

**AGR 协议逐环境 any-step SR(AGR cells;格式 = seed0/seed1/seed2 = 中位数)**:

| arm | cheetah | hopper | reacher | tworoom | walker | humanoid | dog |
|---|---|---|---|---|---|---|---|
| k1_nominal(per-step τ=1) | .42/.28/.42=.42 | .12/.36/.32=.32 | .16/.18/.14=.16 | .08/.12/.18=.12 | .28/.18/.14=.18 | .00/.04/.00=.00 | .00/.00/.00=.00 |
| k1_short(τ×0.5) | .18/.36/.34=.34 | .28/.16/.28=.28 | .14/.18/.12=.14 | .46/.16/.08=.16 | .26/.28/.38=.28 | .00/.00/.02=.00 | .00/.00/.00=.00 |
| k1_long(τ×2) | .40/.38/.34=.38 | .24/.22/.24=.24 | .12/.16/.20=.16 | .04/.08/.30=.08 | .20/.30/.28=.28 | .02/.00/.04=.02 | .00/.00/.00=.00 |
| k5ord_nominal(K=5 有序块) | .36/.38/.44=.38 | .26/.22/.30=.26 | .24/.12/.24=.24 | .22/.22/.12=.22 | .26/.32/.34=.32 | .00/.00/.00=.00 | .00/.00/.00=.00 |
| k5ord_short | .34/.42/.42=.42 | .24/.20/.42=.24 | .14/.08/.18=.14 | .12/.10/.12=.12 | .28/.20/.18=.20 | .10/.02/.00=.02 | .00/.00/.00=.00 |
| k5ord_long | .32/.34/.44=.34 | .18/.28/.28=.28 | .24/.12/.12=.12 | .16/.16/.10=.16 | .20/.28/.34=.28 | .02/.00/.04=.02 | .00/.00/.00=.00 |

**plain 协议(pusht / reacher / tworoom / walker,3-seed 中位数)**:

| arm | pusht | reacher | tworoom | walker |
|---|---|---|---|---|
| k1_nominal | 0.00 | 0.18 | 0.24 | 0.72 |
| k1_short | 0.00 | 0.20 | 0.30 | 0.78 |
| k1_long | 0.02 | 0.26 | 0.36 | 0.74 |
| k5ord_nominal | 0.00 | 0.26 | 0.30 | 0.76 |
| k5ord_short | 0.04 | 0.24 | 0.26 | 0.72 |
| k5ord_long | 0.02 | 0.26 | 0.22 | 0.78 |

**编码消融(仅 seed 0;JSON 已因目录竞争丢失,数值取自评测日志 `.eval_k5mean_plain.out` / `.eval_k5mean_agr.out` / `.eval_k5shuf_*.out`,n=50 episodes/格)**:

| arm | cheetah | hopper | reacher | tworoom | walker | pusht | humanoid | dog |
|---|---|---|---|---|---|---|---|---|
| k5mean | 0.38 | 0.18 | 0.10 | 0.26 | 0.18 | 0.02 | 0.00 | 0.00 |
| k5shuf | 0.40 | 0.38 | 0.12 | 0.12 | 0.32 | 0.04 | 0.04 | 0.00 |

(k5mean/k5shuf 的 reacher/tworoom/walker 取 AGR 协议值;plain 值分别为 k5mean .20/.30/.80,k5shuf .18/.24/.76。两臂只有 seed 0 训练,未做 3-seed。)

**P3 判定(修正版;2026-12-07 更新)**:
1. **K=5 ordered vs K=1(v3.2 三 context 全配对修订)**:Long 1,650 对 net 0;**Nominal 1,650 对 net +51,6/6 seed×protocol 聚合差同向 +1.0–4.5pp(三 seed +2.91/+2.55/+3.82)**;Short 1,650 对 net −13。逐格 McNemar 均不显著(p 0.14–1.0)——不构成等效也不构成显著优势。**任何一格都未达显著;不能声称优势,也不能声称等效**——小样本同向模式,报告为 context-dependent pattern,建议扩 seed 确认。原有 '无一致优势' 表述保留于环境级中位数,但需与配对方向性并读:nominal τ 下 7 个 AGR 环境中 3 个逐格相同(dog/humanoid 及 pusht),其余差异混合正负方向(walker +14 pp、tworoom +10 pp、reacher +8 pp 偏向 K5;hopper −6 pp、cheetah −4 pp 偏向 K1),且全部在 3-seed 噪声带内(单格 SE≈4–7 pp;如 k1_nominal cheetah 三 seed 为 .42/.28/.42,极差 14 pp)。short τ 下 K5 在 cheetah +8 pp 但在 walker −8 pp;long τ 同样混合。**没有任何 (env × τ) 格显示跨 seed 方向一致、超出噪声的编码效应。**
2. **τ 缩放无一致效应**:K1 家族内 short/nominal/long 在各环境的变化(如 tworoom .16/.12/.08、cheetah .34/.42/.38)无单调或跨环境一致方向。
3. **编码消融(单 seed,探索性)**:k5shuf hopper 0.38 为全部格的最高值,但仅单 seed、无对照显著性;k5mean 整体处于同噪声带下沿。
4. **全部臂的 21-cell AGR 合并中位数 0.14–0.24**(k1_nominal 0.14、k1_short 0.16、k1_long 0.20、k5ord_nominal 0.24、k5ord_short 0.18、k5ord_long 0.20),与 v4 spike-only 基线(~0.199)同带,距 LeWM 0.408 差距未缩小。

**与 P2 合成的对比**:合成线性系统上 SNN spike CAF 0.95–0.99(能学),真实环境 P3 全臂无改善(不能迁移)。编码与 τ 参数干预未能缩小差距——原因指向真实数据域/通路层面(动机、通路或激励结构),具体归因由 cf_round_v2 的 P0/P1 审计与反事实基准继续。

---

## cf_round_v2:反事实基准与机制定位(2026-12-07;`results/cf_round_v2/`;P0_AUDIT.md + RUN_DECISION.md 为权威文档)

### P1 真实物理 paired-action-branch 基准(核心结果)

协议:reacher/cheetah/hopper × 16 合格主动目标状态(复用 v4 AGR cache,disp=2.0)× 32 候选(6 家族:logged/iid/ar1/block5/alternating/local-perturb)× 40 物理步;完整状态恢复(qpos+qvel+act+qacc_warmstart),**replay 完整性 = 0.0 逐位一致**(三环境);4 模型 × 3 训练 seeds(v4 cross_benchmark_F1 checkpoints;F1 训练集含三环境,F1 仅 held-out PushT)。预测严格复刻 v4 闭环语义(clamp+pad56、CEM growing-context、LeWM action_block=5)。指标在 H=5/25/40 三个物理视界计算。

**三环境 × 三 seed 中位数**(`p1_metrics_summary.csv`,108 行):

| 模型 | CAF@5 | CAF@25 | CAF@40 | mag ratio@25 | τ@5 | top1@5 | regret(Model)@5 | regret(OracleLatent)@5 | regret(Random)@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LeWM | **+0.895** | +0.812 | +0.664 | 0.94 | **+0.550** | 0.44 | **0.005** | 0.000 | 0.062 |
| spike SNN | −0.001 | +0.000 | +0.000 | 1.27 | +0.012 | 0.00 | 0.061 | 0.025 | 0.062 |
| trace SNN | −0.003 | −0.022 | +0.017 | 1.21 | +0.022 | 0.00 | 0.065 | 0.007 | 0.062 |
| GRU | +0.115 | +0.013 | +0.008 | 0.22 | +0.062 | 0.06 | 0.061 | 0.002 | 0.062 |

**判定**:
1. SNN(spike/trace)= **wrong-action-effect** 类:幅度响应存在(mag 0.7–2.2),方向随机(CAF ≈ 0,自 H=5 起);模型选择不优于随机抽库(regM ≈ regRand)。
2. LeWM = 真实方向预测 + 幅度校准 + 优雅退化(0.90→0.66);选择近 oracle。
3. GRU = 严重欠响应(mag 0.12–0.22)+ 方向弱。
4. **Oracle-Latent regret ≈ 0–0.04(全部模型)**:冻结 encoder 的真实终点 latent cost 完美排序物理 cost → **latent 目标几何不是瓶颈;瓶颈在动作条件化转移预测**。

### 信息 vs 几何分解(新增分析;`p1_counterfactual/probe_cross_state_caf.csv` + `p2_synthetic_audit/`)

| 口径 | snn_spike | gru | lewm |
|---|---:|---:|---:|
| P2 synthetic 无 probe CAF(修正口径) | −0.021–0.103(中位 0.039) | 0.779–0.900 | 0.000–0.128 |
| P2 synthetic 跨状态 probe CAF | 0.933–0.986 | 0.913–0.957 | 0.554–0.807 |
| P1 真实 无 probe CAF@25 | ≈ 0.00 | ≈ 0.01 | 0.76–0.83 |
| P1 真实 跨状态 probe CAF@25 | 0.20–0.56 | 0.43–0.89 | 0.87–0.97 |

**probe 对照审计后(v3.1,2026-12-07)修正**:"信息存在但几何失配"的解读**不被支持**——
- action-only 探针(特征=纯动作差,不含 latent)在全部模型达 CAF 0.91–1.00(reacher 上 = 1.000):该基准的物理终点差本身可由动作差近乎线性预测;
- latent 探针值 ≈ 20-shuffle null 中位数(p50)且 ≤ action-only(AUD-222 增量检验 FAIL)——probe 未证明 SNN latent 含动作之外的信息;
- **仍然成立的主张**:无 probe 口径的原始几何分离(LeWM CAF 0.76–0.83 vs SNN ≈ 0)与全部 ranking/regret 结果(不含 probe);"SNN latent 是否含动作效应信息、其几何是否失配"在带强对照的 probe 设计(同 family pair、动作边际匹配、残差化)下**重新开放**。
数据:`audit_v31/probe_control_comparison.csv`。

### P0 审计要点(详见 `cf_round_v2/P0_AUDIT.md`)

1. **P2 原始 CAF 0.95+ 主张撤回**:ridge probe 在同一初始状态内拆 pair 训练/测试(近重复泄漏);无 probe 口径 snn_spike = 0.01–0.10。跨状态 probe 0.94–0.99 → 信息存在、几何失配。
2. **surrogate 梯度 vs 真实前向(2026-12-07 v3.1 审计降级)**:初版单一 eps=0.05 报告的低估 25–85 倍**已撤回**——epsilon sweep(1e-3–1e-1 × 8 方向)显示 FD 无稳定平台(k1 最大相对偏差 8.5×、k5 1348×;H=5 短视界同样无平台),尖峰阈值不连续使 FD 病态;可辩护表述仅为"surrogate 梯度范数不能可靠代理自由滚动 rollout 的真实前向敏感度"。数据:`audit_v31/gradient_epsilon_sweep.json`。
3. P3 修正版矩阵 K1/K5 checkpoint 哈希不同,forward 干预敏感度 10–234 SD(两模型在 forward 层面均强动作敏感;与 CAF ≈ 0 并读 = "响应存在但方向错")。
4. handoff P3 表格勘误(事故 #7):k1 行曾误填 k5ord 值;正确逐 seed 表见 `cf_round_v2/p3_integrity/p3_per_seed_results.csv`。

### RUN_DECISION

**`SWITCH_TO_MODEL_OR_PLANNER_MECHANISM`**。下一轮首选干预:(1) 动作效应对齐读出目标;(2) CEM-in-probed-space(冻结跨状态 ridge head 映射到物理差分空间再算 goal cost,零训练);(3) surrogate 梯度校正;(4) 条件性 D1 数据臂 + widened-SNN 12.7M 容量对照。必做反驳检验:action-only probe 对照、分 family probe CAF、CEM-vs-fixed-bank 逐 episode 对照。

### v5 可观测性×匹配矩阵判定(2026-12-10;135 单 env 训练;`audit_v31/v5_verdict.md` + `v5_p1_metrics_full496.csv`)

响应独立复核 Task 2/3。135 个单 env 训练(cross_benchmark_F1 的 reacher/cheetah/hopper;40k 步;3 seeds;LeWM 24 分钟/个、STJEWM ~3 小时/个)。

**判定:可观测性、历史长度、潜维容量、动作块编码四个假说全部否决——SNN 动作效应方向失配(CAF≈0)在其特权完整状态(qpos+qvel)输入下依然存在(三 seed 一致,H=5 即如此)。**

| 臂(3 env×3 seed 中位) | CAF@H5 | CAF@H25 | CAF@H40 | mag@H25 |
|---|---:|---:|---:|---:|
| o1s_spike(基线) | −0.001 | +0.003 | −0.002 | 1.53 |
| o2_spike hist=4 | +0.001 | +0.002 | −0.000 | 1.58 |
| o3_spike hist=8 | +0.000 | −0.001 | −0.001 | 2.32 |
| **o4_spike qpos+qvel** | **+0.001** | **−0.001** | **−0.001** | 1.06 |
| snn_k5ord | −0.001 | +0.001 | +0.004 | 4.61 |
| o1s_lewm(基线) | +0.622 | +0.623 | +0.578 | 0.87 |
| o4_lewm qpos+qvel | **+0.754** | +0.504 | +0.334 | 0.99 |
| lewm_k1(stride=1) | **+0.717** | +0.460 | +0.399 | 0.51 |
| o1s_gru | +0.388 | +0.129 | +0.177 | 0.64 |
| gru192(潜维匹配) | +0.402 | +0.046 | +0.016 | 0.57 |

1. **复核 Task 2"GO 条件"触发**:可观测性改善(O4 特权状态)后 SNN 仍 ≈ 0 → 按预注册规则,"继续研究 SNN dynamics / learning objective"路线 GO。
2. **对照正向发现**:LeWM 受益于 qvel(H5 0.622→0.754)——完整状态信息真实可用,而 SNN 完全不受益。
3. **时间分辨率**:LeWM-K1 优于 LeWM-K5@H5(0.717 vs 0.622);SNN-K5 与 SNN-K1 同为 ≈0——块编码非 SNN 失配原因。
4. 单 env 训练的 LeWM 基线(o1s)CAF 低于 F1 多 env 版(0.622 vs 0.895@H5)——单 env 数据多样性下降的影响,两组对照内部各自成立。
5. 现在的机制问题收窄为:**spike 域受控转移学习失败本身**(为何 SNN predictor 无法从完整状态学到线性动作→潜方向映射,而同数据同预算的 LeWM/GRU 可以)。候选:surrogate 梯度问题(F3 方向)、readout 几何、JEPA 目标在 spike 域的可辨识性——需在下一轮以受控目标干预检验。


### act_head 外科手术臂判定(2026-12-10;GO 轮;`audit_v31/acthead_p1_metrics.csv` + `v5_verdict.md`)

动作嵌入绕过 spike 循环积分、线性加到读出端(`z = readout(stack(ctx)) + act_emb`;`act_at_head': True` cmd 证实;参数增量 0):**CAF 全 27 格 |值|<0.008、coverage 1.00、tau≈0、top1≤0.08——同样失败**。
GO 轮三向否定级联:穿 spike 积分 FAIL + 强化动作目标(FiLM/对比/rollout)FAIL + 线性旁路 FAIL → 失配定位于 **spike 读出域本身承载受控转移的能力**(或 SNN predictor 优化动力学),非单一动作通路配置可修复。
写作约束:强化"spike-derived latent 在该基准失效"负结果(两个替代解释已排除);不得声称"所有修复已排除"。
