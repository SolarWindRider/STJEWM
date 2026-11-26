# v4 closed-loop summary (/data/lx/tmp/results/v4)

cells: 4627 | informative official cells: 38 | AGR-evaluable cells: 62 | models: 13 | seeds: [0, 1, 2]

## Environment coverage (floors = success of a policy that does not plan)

| env | zero-action floor | random floor | trivial | active goals | AGR random floor |
|---|---|---|---|---|---|
| ball_in_cup | 1.00 | 1.00 | yes | 0 | nan |
| cartpole | 1.00 | 1.00 | yes | 0 | nan |
| cheetah | 0.86 | 0.86 | yes | 200 | 0.38 |
| dog | 0.04 | 0.00 | no | 200 | 0.00 |
| finger | 0.78 | 0.91 | yes | 32 | nan |
| fish | 1.00 | 1.00 | yes | 19 | nan |
| hopper | 0.92 | 0.82 | yes | 200 | 0.29 |
| humanoid | 0.00 | 0.00 | no | 200 | 0.02 |
| humanoid_cmu | 1.00 | 1.00 | yes | 1 | nan |
| pendulum | 1.00 | 1.00 | yes | 0 | nan |
| pusht | 0.00 | 0.03 | no | 0 | nan |
| quadruped | 1.00 | 0.99 | yes | 1 | nan |
| reacher | 0.06 | 0.22 | no | 200 | 0.15 |
| stacker | 1.00 | 1.00 | yes | 15 | nan |
| tworoom | 0.06 | 0.22 | no | 200 | 0.07 |
| walker | 0.80 | 0.77 | yes | 200 | 0.26 |
| cheetah_qpos_masked | nan | nan | no | 200 | nan |
| delayed_t_maze | 0.40 | 0.44 | no | 0 | nan |

## official_all (140 cells per model)

| model | cells | any-step SR | final-state SR | excess over random [95% CI] (pp) |
|---|---|---|---|---|
| stjewm_trace_only | 140 | 0.703 | 0.273 | -0.7 [-1.3, -0.1] |
| stjewm_spike_only | 140 | 0.711 | 0.282 | +0.1 [-0.4, +0.5] |
| stjewm_rate_only | 140 | 0.713 | 0.300 | +0.3 [-0.0, +0.6] |
| stjewm_membrane_readout | 140 | 0.569 | 0.154 | -12.6 [-16.5, -9.0] |
| stjewm_no_trace | 140 | 0.569 | 0.154 | -12.6 [-16.5, -8.8] |
| stjewm_hidden_leak | 140 | 0.551 | 0.149 | -14.1 [-18.3, -10.2] |
| alif_timecell_baseline | 140 | 0.672 | 0.249 | -3.7 [-5.0, -2.5] |
| lif_transformer_baseline | 140 | 0.713 | 0.299 | +0.1 [-0.4, +0.6] |
| stacked_lif_trace | 140 | 0.697 | 0.261 | -1.1 [-2.3, -0.2] |
| stacked_lif_free | 140 | 0.701 | 0.231 | -0.7 [-1.7, +0.2] |
| gru_baseline | 140 | 0.602 | 0.172 | -9.7 [-13.2, -6.7] |
| mlp_baseline | 140 | 0.713 | 0.302 | +0.1 [-0.4, +0.5] |
| lewm_baseline | 140 | 0.727 | 0.382 | +1.8 [-1.5, +5.1] |

## official_informative (38 cells per model)

| model | cells | any-step SR | final-state SR | excess over random [95% CI] (pp) |
|---|---|---|---|---|
| stjewm_trace_only | 38 | 0.120 | 0.073 | -0.2 [-1.3, +1.0] |
| stjewm_spike_only | 38 | 0.132 | 0.085 | +1.0 [+0.0, +2.0] |
| stjewm_rate_only | 38 | 0.125 | 0.076 | +0.3 [-0.3, +0.9] |
| stjewm_membrane_readout | 38 | 0.118 | 0.071 | -0.4 [-1.5, +0.8] |
| stjewm_no_trace | 38 | 0.118 | 0.071 | -0.4 [-1.6, +0.8] |
| stjewm_hidden_leak | 38 | 0.114 | 0.071 | -0.9 [-2.1, +0.3] |
| alif_timecell_baseline | 38 | 0.119 | 0.078 | -0.3 [-1.9, +1.1] |
| lif_transformer_baseline | 38 | 0.119 | 0.076 | -0.3 [-1.5, +0.7] |
| stacked_lif_trace | 38 | 0.120 | 0.072 | -0.2 [-1.4, +1.1] |
| stacked_lif_free | 38 | 0.137 | 0.081 | +1.5 [+0.1, +3.0] |
| gru_baseline | 38 | 0.116 | 0.069 | -0.6 [-2.0, +1.1] |
| mlp_baseline | 38 | 0.116 | 0.068 | -0.6 [-1.6, +0.4] |
| lewm_baseline | 38 | 0.260 | 0.183 | +13.8 [+7.0, +21.5] |

## agr (62 cells per model)

| model | cells | any-step SR | final-state SR | excess over random [95% CI] (pp) |
|---|---|---|---|---|
| stjewm_trace_only | 62 | 0.195 | 0.016 | +0.1 [-1.2, +1.4] |
| stjewm_spike_only | 62 | 0.192 | 0.018 | -0.2 [-1.5, +1.1] |
| stjewm_rate_only | 62 | 0.201 | 0.012 | +0.2 [-1.2, +1.6] |
| stjewm_membrane_readout | 62 | 0.122 | 0.009 | -4.8 [-7.9, -1.6] |
| stjewm_no_trace | 62 | 0.122 | 0.009 | -4.8 [-8.0, -1.4] |
| stjewm_hidden_leak | 62 | 0.122 | 0.005 | -4.4 [-8.6, +0.3] |
| alif_timecell_baseline | 62 | 0.181 | 0.012 | -1.1 [-2.9, +0.8] |
| lif_transformer_baseline | 62 | 0.195 | 0.019 | +0.3 [-1.0, +1.7] |
| stacked_lif_trace | 62 | 0.198 | 0.020 | +0.8 [-0.9, +2.5] |
| stacked_lif_free | 62 | 0.192 | 0.006 | +0.3 [-1.7, +2.2] |
| gru_baseline | 62 | 0.133 | 0.005 | -4.3 [-7.6, -1.2] |
| mlp_baseline | 62 | 0.206 | 0.014 | +1.0 [-0.5, +2.5] |
| lewm_baseline | 62 | 0.408 | 0.141 | +21.9 [+14.9, +28.7] |

## Paired vs stjewm_trace_only: official_informative

| model | cells | trace - model (pp) [95% CI] | W/T/L |
|---|---|---|---|
| stjewm_spike_only | 38 | -1.2 [-2.7, +0.2] | 11/13/14 |
| stjewm_rate_only | 38 | -0.5 [-1.7, +0.6] | 11/13/14 |
| stjewm_membrane_readout | 38 | +0.2 [-1.1, +1.6] | 17/14/7 |
| stjewm_no_trace | 38 | +0.2 [-1.2, +1.6] | 17/14/7 |
| stjewm_hidden_leak | 38 | +0.7 [-0.2, +1.7] | 16/14/8 |
| alif_timecell_baseline | 38 | +0.2 [-1.5, +1.9] | 14/15/9 |
| lif_transformer_baseline | 38 | +0.1 [-1.0, +1.3] | 15/11/12 |
| stacked_lif_trace | 38 | +0.0 [-1.7, +1.5] | 13/19/6 |
| stacked_lif_free | 38 | -1.6 [-3.4, +0.0] | 14/9/15 |
| gru_baseline | 38 | +0.4 [-1.1, +1.6] | 17/14/7 |
| mlp_baseline | 38 | +0.5 [-0.4, +1.4] | 14/11/13 |
| lewm_baseline | 38 | -14.0 [-21.5, -7.3] | 5/11/22 |

## Paired vs stjewm_trace_only: agr

| model | cells | trace - model (pp) [95% CI] | W/T/L |
|---|---|---|---|
| stjewm_spike_only | 62 | +0.3 [-1.4, +2.2] | 19/17/26 |
| stjewm_rate_only | 62 | -0.5 [-2.4, +1.4] | 19/16/27 |
| stjewm_membrane_readout | 62 | +7.3 [+4.1, +10.6] | 39/15/8 |
| stjewm_no_trace | 62 | +7.3 [+4.2, +10.6] | 39/15/8 |
| stjewm_hidden_leak | 62 | +7.3 [+3.0, +11.5] | 39/15/8 |
| alif_timecell_baseline | 62 | +1.4 [-0.6, +3.4] | 30/14/18 |
| lif_transformer_baseline | 62 | +0.1 [-1.7, +1.7] | 27/13/22 |
| stacked_lif_trace | 62 | -0.3 [-2.1, +1.3] | 23/16/23 |
| stacked_lif_free | 62 | +0.3 [-2.0, +2.5] | 24/10/28 |
| gru_baseline | 62 | +6.2 [+2.9, +9.6] | 35/13/14 |
| mlp_baseline | 62 | -1.0 [-2.9, +0.8] | 22/15/25 |
| lewm_baseline | 62 | -21.3 [-28.0, -14.8] | 10/10/42 |
