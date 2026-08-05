# 历史 CC-IPPO（局部奖励）实验索引

> 本索引只是语义更正和可追溯性清单，不修改、重命名或重写任何历史 checkpoint、评价数据和报告。

## 统一语义

format-v1 checkpoint 使用每路口 individual local v5a reward 和 local return target。原路径中的 `mappo_v1`、`S-G` 和 `R-G` 之类名称仅为兼容保留：

- `critic_scope=global`：正确算法标签是 `cc_ippo_local_reward`；
- `critic_scope=local`：正确算法标签是 `ippo_local_reward`；
- 两者都不是 shared-team-reward cooperative MAPPO。

所有下列 checkpoint 的奖励定义为 `v5a:-0.60D+0.20F_safe-0.15B+0.05H;clip[-3,1]`。旧 format-v1 payload 没有 `reward_scope`、`critic_target_scope`、`team_reward_schema` 或 `joint_step_schema`；局部奖励语义由原设计、训练代码和报告交叉确认。

## Checkpoint 清单

路径均相对 `algorithms/mappo/runs/`。同运行目录 `checkpoints/` 中的最终 periodic 文件与表中 final 文件字节相同。

| Run / arm | 正确标签 | 训练 seed；评估 seed | Final checkpoint | Bytes | SHA-256 |
|---|---|---|---|---:|---|
| `smoke_4tls/G` | CC-IPPO smoke | 93001–93004；63101 | `smoke_4tls/mappo_v1_smoke.pt` | 1,408,730 | `ad65c4bd6f5d1241c9c02e7a993df880e521c6ce3d9660d07697d0027bbde5b4` |
| `paired_short/L` | IPPO local control | 93101–93116；63101–63108 | `paired_short_20tls_16ep_seed93101/local/ippo_v8_scratch_ep16.pt` | 1,054,962 | `3a52cc0021ae205953a66857fb52b82a2fa026e1d974d86123c6d720de53cf79` |
| `paired_short/G` | CC-IPPO | 93101–93116；63101–63108 | `paired_short_20tls_16ep_seed93101/global/mappo_v1_scratch_ep16.pt` | 1,482,842 | `80c0d9de87ecdd2da50227e91da44371f6885f6990cf106dd3aa85b746c7e39d` |
| `paired_medium/L` | IPPO local control | 93101–93132；63101–63108 | `paired_medium_20tls_32ep_seed93101/local/ippo_v8_scratch_ep32.pt` | 1,055,026 | `73d693a721f615f127f096e2532f39469e9e593d71a301fb3cae34aa4cb26697` |
| `paired_medium/G` | CC-IPPO | 93101–93132；63101–63108 | `paired_medium_20tls_32ep_seed93101/global/mappo_v1_scratch_ep32.pt` | 1,482,906 | `7376201fa85916dd15e02984c21c891852662afa2bab5c303373481ace41ae6a` |
| `diagnostic_8w/L` | IPPO local control | 94101–94116；64201–64208 | `diagnostic_smoke_20tls_16ep_8w_seed94101/local/ippo_local_control_scratch_ep16.pt` | 1,055,026 | `91cedcde8b8aadd0d9fca3dc1b8e83ec39004253db98f24a35cd73e37fa3e6c9` |
| `diagnostic_8w/G` | CC-IPPO | 94101–94116；64201–64208 | `diagnostic_smoke_20tls_16ep_8w_seed94101/global/mappo_v1_global_scratch_ep16.pt` | 1,482,906 | `cc66deb85543350d6b9f185cdc461140282a4cb136b10d0435a5d29a3e4f1246` |
| `v2 smoke/R-L` | residual IPPO control | 95401–95408；N/A | `mappo_v2/smoke/R-L/mappo_smoke.pt` | 1,610,550 | `33a10528c5cab5bcce19a5d8c88a5407a2667a38362bd0f1ce58078fddbf5de2` |
| `v2 smoke/R-G` | residual CC-IPPO | 95401–95408；N/A | `mappo_v2/smoke/R-G/mappo_smoke.pt` | 1,610,550 | `da2e7bbca7ee3478af90ccf11b6d478718e9c71602f7c8e95ab44ff8f6d2b4b9` |
| `v2 A/S-L` | shared IPPO control | 95101–95132；65301–65308 | `mappo_v2/A/S-L/mappo_ep32.pt` | 1,483,162 | `eebda66578b409331f51df5bfe032d83971e31dea210653328035273960f66d7` |
| `v2 A/S-G` | shared CC-IPPO | 95101–95132；65301–65308 | `mappo_v2/A/S-G/mappo_ep32.pt` | 1,483,162 | `ed8f81cf45a369c628f48bf0d1dd77e8a7abeb665d871ec2ff66c7718b7c3ffa` |
| `v2 A/R-L` | residual IPPO control | 95101–95132；65301–65308 | `mappo_v2/A/R-L/mappo_ep32.pt` | 2,600,054 | `7dd5006e4b95d47d0e4e9d50902fc244658485e7d8ed291a67b1dada879aa573` |
| `v2 A/R-G` | residual CC-IPPO | 95101–95132；65301–65308 | `mappo_v2/A/R-G/mappo_ep32.pt` | 2,600,054 | `6d8354d9e57bc48eb5c797c45c06292948a8f51355343d47d513d71d53031bcc` |
| `v2 B/S-L` | shared IPPO control | 95201–95232；65301–65308 | `mappo_v2/B/S-L/mappo_ep32.pt` | 1,483,034 | `7a1784878061c1e48c6716f23c596b42e160de56879a7655f1400f875dd84494` |
| `v2 B/S-G` | shared CC-IPPO | 95201–95232；65301–65308 | `mappo_v2/B/S-G/mappo_ep32.pt` | 1,483,034 | `b13d3e32039a2aab416bd8f9652c52dff36c50a53097efb8672738461a67f0ce` |
| `v2 B/R-L` | residual IPPO control | 95201–95232；65301–65308 | `mappo_v2/B/R-L/mappo_ep32.pt` | 2,599,926 | `6fbc00b6551500244e33f6aafc5e3cdaf5329584ef9f74be3498873778e4c192` |
| `v2 B/R-G` | residual CC-IPPO | 95201–95232；65301–65308 | `mappo_v2/B/R-G/mappo_ep32.pt` | 2,599,926 | `8db8f56ee5d19168ad0f7b074e95b9ac15153532a9d371578e4f3037fa9fc693` |
| `v2 C/S-L` | shared IPPO control | 95301–95332；65301–65308 | `mappo_v2/C/S-L/mappo_ep32.pt` | 1,483,098 | `fc003b3effb9d294144335623be8c251df2ad98f940f7475238baca747d7fe24` |
| `v2 C/S-G` | shared CC-IPPO | 95301–95332；65301–65308 | `mappo_v2/C/S-G/mappo_ep32.pt` | 1,483,098 | `d25875fbf2440dbf8effb2aa0f70af461497749e38a1b6dc40c7d5199b0d49c5` |
| `v2 C/R-L` | residual IPPO control | 95301–95332；65301–65308 | `mappo_v2/C/R-L/mappo_ep32.pt` | 2,599,926 | `fc8b19338b2d178fba124b17ad03343c167179fab754b71b88fb6410c2fdda17` |
| `v2 C/R-G` | residual CC-IPPO | 95301–95332；65301–65308 | `mappo_v2/C/R-G/mappo_ep32.pt` | 2,599,926 | `b337a7cd276b33a2d63f634ad66a0d54d00258b16ba5892d8d0e23e5588b4123` |

Periodic 检查点应保持原样：short 为 ep4/8/12/16，medium 为 ep20/24/28/32，diagnostic 8w 为 ep8/16；smoke 和 v2 factorial 的最终 periodic 与 final 具有相同 SHA。

## 证据报告

| 路径 | Bytes | SHA-256 |
|---|---:|---|
| `PHASE11_CRITIC_SIGNAL_REPORT.md` | 5,568 | `8764c43f85047c962a0471ad8f503fd31db06a7395639bfb52b354a18e2e6446` |
| `PHASE12_AGENT_GRADIENT_REPORT.md` | 4,876 | `da2677aed2002164ff34d7ea7ab348a31277698293f6a86c490130c18ce0da50` |
| `PHASE13_ACTION_SCORE_COVARIANCE_REPORT.md` | 7,044 | `58a7be5576b4659731e51cb636415e043293b2967b7f6ab68b76d929edfc84fc` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/REPORT.md` | 7,998 | `7c1b16f9241c165734aa1e6b6fcdc12b4899ee7e43442c665a60219de4f87987` |
| `runs/paired_short_20tls_16ep_seed93101/REPORT.md` | 3,034 | `1d7870aa6d1885526c6cbee5587f70c8572181ffe51765486d8540d26fd59922` |
| `runs/paired_short_20tls_16ep_seed93101/evaluation/REPORT.md` | 3,677 | `340e870e1ebe4c9fb105f8d96a83e515c7408ede06cb95acade36f8f255f3778` |
| `runs/paired_medium_20tls_32ep_seed93101/REPORT.md` | 5,351 | `f0f8279473e734a92c698f9a1348c4ec2097fb4350c78824c3244c142cb370c5` |
| `runs/paired_medium_20tls_32ep_seed93101/CHECKPOINT_CURVE_REPORT.md` | 6,689 | `bfa87536b5fbc54a98b3d5e9865b2c12e5f933d5604f7ebc097cf928560f81e0` |
| `runs/mappo_v2/preflight_assertions.txt` | 2,331 | `6fd28a87a32ee76fe9175df83be864dc2197096c754242bf00e8e1833370b4a4` |
| `runs/mappo_v2/smoke/smoke_validation.json` | 1,667 | `cf0e8842988c5630ddfa46a4342dca27dfb991db8215f6185f0d3570fd030033` |
| `runs/mappo_v2/factorial_report.md` | 1,328 | `e5a64e48f09af95f4c7e31ba4a2af93259321f5dc6a913b93e4114749a75a664` |
| `runs/mappo_v2/factorial_report.json` | 28,324 | `c45a6fa72aadd912a8026188c1ab011684cad90102465c73687f2b443bb49f57` |

Phase 14 只有 raw artifact：`runs/diagnostics/phase14_one_step_policy_response_global_actor_ep32_seed63101_63108.json`，797,692 bytes，SHA-256 `e74ef80b35e9a1e85ce4c7b054422701bfe4abdb8f9b14ad36e729f57568bf37`。

## N/A 与实验边界

- `mappo_v1` checkpoint 的 `actor_variant`、`residual_hidden_dim`、`residual_init_seed` 为 N/A；共享 Actor 语义只能由 model-version 路由和历史代码确认。
- smoke4 与 paired-short checkpoint metadata 的 `training_workers`、`episode_duration_s` 为 N/A。外部报告分别确认 paired-short 为 4 workers / 300 s，smoke4 为 4 workers / 120 s。
- v2 正式评估 seed 为 65301–65308；v2 smoke 没有正式评价，必须记为 N/A。
- 原 factorial hard stop 只适用于上述 local-reward CC-IPPO 实验，不适用于 shared-team cooperative MAPPO。
