# MAPPO-v1 归档 Manifest

> 本文件由脚本生成，登记 MAPPO-v1 研究归档的可复现索引：checkpoint 清单、源码/配置 SHA-256、SUMO 产物哈希与复现命令。

## 0. 归档信息

- 归档日期: 2026-08-05
- 分支: `codex/mappo-v1`
- 基线提交: `e5d6f7c` (docs(algorithms): expand usage and evaluation guide)
- 归档提交: `<archive_commit>`（提交后回填）
- 性质: **研究归档（负结果）**，非成功算法版本。v1/v1.1-AS 已按预注册 hard stop 冻结。
- Phase 14 (Jacobian probe / MAPPO-v2 Actor-factor): **Deferred / conditional gate**，不属于当前工作范围。

## 1. Checkpoint 清单

| 相对路径 | model_version | critic_scope | episode | generation | seed_start–end | size(B) | SHA-256 |
|---|---|---|---|---|---|---|---|
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000040.pt` | cooperative_joint_v1 | global | 40 | 5 | 95501–95540 | 1256154 | `ad46037843e51d9850e5b1fea7484cad5e779bb74c7e36a18e0c160ceee38a07` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000048.pt` | cooperative_joint_v1 | global | 48 | 6 | 95501–95548 | 1256154 | `026793248c3ceccef31027f1afdf0504255fbc35af9c20c6b5ab221b8963c672` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000056.pt` | cooperative_joint_v1 | global | 56 | 7 | 95501–95556 | 1256154 | `818b6009e87a42c741b2694875e6296a6f153b4ae3ddc6972079b75c5bb26215` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000064.pt` | cooperative_joint_v1 | global | 64 | 8 | 95501–95564 | 1256154 | `f4dcf794c050d7de70ac3f6fe889f2b25b60160d8c4d73fb48ddea8ce242ef08` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000072.pt` | cooperative_joint_v1 | global | 72 | 9 | 95501–95572 | 1256154 | `e1f196fe5ee2ad41165f4989eb7d75ec403bd9654f1ed5a6672a47b2f5ee1bc1` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000080.pt` | cooperative_joint_v1 | global | 80 | 10 | 95501–95580 | 1256154 | `05718e967329ee40959dca374805c312628b722b5ba83366aab4560229550719` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000088.pt` | cooperative_joint_v1 | global | 88 | 11 | 95501–95588 | 1256154 | `03b9a2f58e802174464ae611c43de6d74ea80a33b799dedb0a13148ef13a522b` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000096.pt` | cooperative_joint_v1 | global | 96 | 12 | 95501–95596 | 1256154 | `a6393c91ccc8e937fe4a89956accf3a872dd4acfce5cde5f7cf852b9b69fc867` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000104.pt` | cooperative_joint_v1 | global | 104 | 13 | 95501–95604 | 1256154 | `06760923fdbc506bd8a2d6c02dc48fd25adda87f73b5b969618c3890155c35bb` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000112.pt` | cooperative_joint_v1 | global | 112 | 14 | 95501–95612 | 1256154 | `707c743fdcb54daa78f5ac87a309b82b693e67b3666d8df9b7d06fea4460da2a` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000120.pt` | cooperative_joint_v1 | global | 120 | 15 | 95501–95620 | 1256154 | `68fefd5d3fe3f7ba63b383747452f1f3dfa997f640f1883c65d08c724f0bcf80` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000128.pt` | cooperative_joint_v1 | global | 128 | 16 | 95501–95628 | 1256154 | `030e8ed424cf7476ce7b2e9892726f776d746f22c6bdc614d0971be807a47ed8` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000136.pt` | cooperative_joint_v1 | global | 136 | 17 | 95501–95636 | 1256154 | `44a3eca6e1274f2667389bd1ec533e8eb656444b7a2845f577a55869a6513c6d` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000144.pt` | cooperative_joint_v1 | global | 144 | 18 | 95501–95644 | 1256154 | `a9b8c61b454bda501dc71f917e9ddc14bc3d3eacb2200b68e2cb34949d39180b` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000152.pt` | cooperative_joint_v1 | global | 152 | 19 | 95501–95652 | 1256154 | `a82ee74c5899d52aa88fdb03d5a6d1a045318cb691137732122223f2840c6221` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/checkpoints/cooperative_mappo_ep160_ep000160.pt` | cooperative_joint_v1 | global | 160 | 20 | 95501–95660 | 1256154 | `39775b3e3259d27d3b5061e4a167f79fddc21d7085c63322a561e0abb54e83e2` |
| `runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/cooperative_mappo_ep160.pt` | cooperative_joint_v1 | global | 160 | 20 | 95501–95660 | 1256154 | `39775b3e3259d27d3b5061e4a167f79fddc21d7085c63322a561e0abb54e83e2` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/checkpoints/cooperative_mappo_ep08_ep000008.pt` | cooperative_joint_v1 | global | 8 | 1 | 95501–95508 | 1256154 | `fc9f77357acc0385c29ea930d23a937fa6592c4860038db7ccade3c5890c2c63` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/checkpoints/cooperative_mappo_ep16_ep000016.pt` | cooperative_joint_v1 | global | 16 | 2 | 95501–95516 | 1256154 | `cb68994f99d2160836cf13b9ae119bca76ecacef257c87d7dd297c70d50f4d2d` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/checkpoints/cooperative_mappo_ep24_ep000024.pt` | cooperative_joint_v1 | global | 24 | 3 | 95501–95524 | 1256154 | `b5d7b90ec6d711859cccc7ac524104c4004c5d9b00313ce080a932abc8e3cde2` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/checkpoints/cooperative_mappo_ep32_ep000032.pt` | cooperative_joint_v1 | global | 32 | 4 | 95501–95532 | 1256154 | `d18c93961d762c9601c1cc206adee911b9ab10ba1bfdb13f38ae531a4f73c383` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/cooperative_mappo_ep08.pt` | cooperative_joint_v1 | global | 8 | 1 | 95501–95508 | 1256154 | `fc9f77357acc0385c29ea930d23a937fa6592c4860038db7ccade3c5890c2c63` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/cooperative_mappo_ep16.pt` | cooperative_joint_v1 | global | 16 | 2 | 95501–95516 | 1256154 | `cb68994f99d2160836cf13b9ae119bca76ecacef257c87d7dd297c70d50f4d2d` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/cooperative_mappo_ep24.pt` | cooperative_joint_v1 | global | 24 | 3 | 95501–95524 | 1256154 | `b5d7b90ec6d711859cccc7ac524104c4004c5d9b00313ce080a932abc8e3cde2` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/global/cooperative_mappo_ep32.pt` | cooperative_joint_v1 | global | 32 | 4 | 95501–95532 | 1256154 | `d18c93961d762c9601c1cc206adee911b9ab10ba1bfdb13f38ae531a4f73c383` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/checkpoints/cooperative_ippo_ep08_ep000008.pt` | cooperative_joint_v1 | local | 8 | 1 | 95501–95508 | 1256154 | `ff0379ada87e07381c9f57c7ff6d534e5b4c1f14ec71125b4accff5067901fce` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/checkpoints/cooperative_ippo_ep16_ep000016.pt` | cooperative_joint_v1 | local | 16 | 2 | 95501–95516 | 1256154 | `4d1a678806dc8bf9664bb28604fd954a2aa990705f6fec21c12886eeedf38653` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/checkpoints/cooperative_ippo_ep24_ep000024.pt` | cooperative_joint_v1 | local | 24 | 3 | 95501–95524 | 1256154 | `3174bfbc07c4ed7994ee33b8d1af8b7aa13ac6dd982b28aa08016e03326de314` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/checkpoints/cooperative_ippo_ep32_ep000032.pt` | cooperative_joint_v1 | local | 32 | 4 | 95501–95532 | 1256154 | `751e8298d365b017c017033ce579f871c696a695fd6e0f6b53130f0ace5f8ee7` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/cooperative_ippo_ep08.pt` | cooperative_joint_v1 | local | 8 | 1 | 95501–95508 | 1256154 | `ff0379ada87e07381c9f57c7ff6d534e5b4c1f14ec71125b4accff5067901fce` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/cooperative_ippo_ep16.pt` | cooperative_joint_v1 | local | 16 | 2 | 95501–95516 | 1256154 | `4d1a678806dc8bf9664bb28604fd954a2aa990705f6fec21c12886eeedf38653` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/cooperative_ippo_ep24.pt` | cooperative_joint_v1 | local | 24 | 3 | 95501–95524 | 1256154 | `3174bfbc07c4ed7994ee33b8d1af8b7aa13ac6dd982b28aa08016e03326de314` |
| `runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/local/cooperative_ippo_ep32.pt` | cooperative_joint_v1 | local | 32 | 4 | 95501–95532 | 1256154 | `751e8298d365b017c017033ce579f871c696a695fd6e0f6b53130f0ace5f8ee7` |
| `runs/cooperative_mappo_v1/smoke_20tls_8w/checkpoints/cooperative_mappo_ep8_ep000008.pt` | cooperative_joint_v1 | global | 8 | 1 | 95211–95218 | 1256154 | `0e253c8c748e8e8b43533ed2343e926fb3d715b5c179ca1d2f269b485e624e9e` |
| `runs/cooperative_mappo_v1/smoke_20tls_8w/cooperative_mappo_ep8.pt` | cooperative_joint_v1 | global | 8 | 1 | 95211–95218 | 1256154 | `0e253c8c748e8e8b43533ed2343e926fb3d715b5c179ca1d2f269b485e624e9e` |
| `runs/cooperative_mappo_v1/smoke_4tls/checkpoints/cooperative_mappo_ep1_ep000001.pt` | cooperative_joint_v1 | global | 1 | 1 | 95201–95201 | 1206746 | `ebfe69fd8f5038de3963c4f680b019358af1ff059a0e1cc73e610e88aeaf9140` |
| `runs/cooperative_mappo_v1/smoke_4tls/cooperative_mappo_ep1.pt` | cooperative_joint_v1 | global | 1 | 1 | 95201–95201 | 1206746 | `ebfe69fd8f5038de3963c4f680b019358af1ff059a0e1cc73e610e88aeaf9140` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1/checkpoints/cooperative_mappo_v1_ep32_ep000008.pt` | cooperative_joint_v1 | global | 8 | 1 | 95711–95718 | 1256154 | `e562dbb493460a22babe7be60b9386a2acef021aadbde84f56aadda735f2bfb3` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1/checkpoints/cooperative_mappo_v1_ep32_ep000016.pt` | cooperative_joint_v1 | global | 16 | 2 | 95711–95726 | 1256154 | `954b83e4ba325e162565d02e3dfba866e5613073792ac64772aa0bea9e95d32f` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1/checkpoints/cooperative_mappo_v1_ep32_ep000024.pt` | cooperative_joint_v1 | global | 24 | 3 | 95711–95734 | 1256154 | `33ccbc06fdf08e2163446543692a29aa36727f077abc5d33870cddedeca1f7fd` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1/checkpoints/cooperative_mappo_v1_ep32_ep000032.pt` | cooperative_joint_v1 | global | 32 | 4 | 95711–95742 | 1256154 | `6d5e5330c73023091b5c53c28a7c11ee1fd8c3a680416fde28ca3cc1a2ea98b9` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1/cooperative_mappo_v1_ep32.pt` | cooperative_joint_v1 | global | 32 | 4 | 95711–95742 | 1256154 | `6d5e5330c73023091b5c53c28a7c11ee1fd8c3a680416fde28ca3cc1a2ea98b9` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000008.pt` | cooperative_joint_owner_conditioned_v1 | global | 8 | 1 | 95711–95718 | 1483482 | `d5e3e20baa7777ac2cd9afc7211e7cb495c1eae65dad98a6072f971b0ab0f3ac` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000016.pt` | cooperative_joint_owner_conditioned_v1 | global | 16 | 2 | 95711–95726 | 1483482 | `c542f9a1f243459fafe0d56ccb564edd450202e70dd310e504e769370e7227fe` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000024.pt` | cooperative_joint_owner_conditioned_v1 | global | 24 | 3 | 95711–95734 | 1483482 | `3fddc1e027f79cb0e9ae71984c8e7a620306fff6ace31c9005c527759940c1ff` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000032.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95711–95742 | 1483482 | `6afaebaf8d7750ae12bfd2a57b6876891c9f37339ba0710a237abad6478dea89` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95711/v1_1_as/cooperative_mappo_v1_1_as_ep32.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95711–95742 | 1483482 | `6afaebaf8d7750ae12bfd2a57b6876891c9f37339ba0710a237abad6478dea89` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1/checkpoints/cooperative_mappo_v1_ep32_ep000008.pt` | cooperative_joint_v1 | global | 8 | 1 | 95811–95818 | 1256154 | `1218789bff4506a569a9ac2b3472291dd8c1ccf6de76bbbff44dae93d7afffc6` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1/checkpoints/cooperative_mappo_v1_ep32_ep000016.pt` | cooperative_joint_v1 | global | 16 | 2 | 95811–95826 | 1256154 | `b0e0109f20700eb9c05e0552ba5708f9257f2ef6d2c8bfe1f15c01fdfdf4f109` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1/checkpoints/cooperative_mappo_v1_ep32_ep000024.pt` | cooperative_joint_v1 | global | 24 | 3 | 95811–95834 | 1256154 | `5ac213cb2c458dfb2b09ce752fd53ac86a5ce09286805778fe3430f973b05e37` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1/checkpoints/cooperative_mappo_v1_ep32_ep000032.pt` | cooperative_joint_v1 | global | 32 | 4 | 95811–95842 | 1256154 | `1a54550f38b9f3879c033c19f5ba37f357b8b9ad6e319083fb8e95aa41765fbb` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1/cooperative_mappo_v1_ep32.pt` | cooperative_joint_v1 | global | 32 | 4 | 95811–95842 | 1256154 | `1a54550f38b9f3879c033c19f5ba37f357b8b9ad6e319083fb8e95aa41765fbb` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000008.pt` | cooperative_joint_owner_conditioned_v1 | global | 8 | 1 | 95811–95818 | 1483482 | `f5bcf807b59143d1b198c5ed20b9b99eb9d3f551d968989a327b2a5c625ab51c` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000016.pt` | cooperative_joint_owner_conditioned_v1 | global | 16 | 2 | 95811–95826 | 1483482 | `e54959c11072e876365ce6dae3c22c0f6f7cdcc5d46a710dea7ee3be4aed07cf` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000024.pt` | cooperative_joint_owner_conditioned_v1 | global | 24 | 3 | 95811–95834 | 1483482 | `ccc80094c37a30c5849e035ae836b6a9efb141ef5e9714950bd848de76d229ca` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000032.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95811–95842 | 1483482 | `4468e236e2a90353a2e2090ff4a37babd3ebb8dc7c4eb2779add3d8f44679959` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95811/v1_1_as/cooperative_mappo_v1_1_as_ep32.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95811–95842 | 1483482 | `4468e236e2a90353a2e2090ff4a37babd3ebb8dc7c4eb2779add3d8f44679959` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1/checkpoints/cooperative_mappo_v1_ep32_ep000008.pt` | cooperative_joint_v1 | global | 8 | 1 | 95911–95918 | 1256154 | `cf4dc74c3a422a0d06f351c53801c5290c1aa9c549907821af0cff1933582e44` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1/checkpoints/cooperative_mappo_v1_ep32_ep000016.pt` | cooperative_joint_v1 | global | 16 | 2 | 95911–95926 | 1256154 | `ceb45efb7f9e28b0e8698c73536bd3b974d7cf3f3f2c5d93c460f1e014544e35` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1/checkpoints/cooperative_mappo_v1_ep32_ep000024.pt` | cooperative_joint_v1 | global | 24 | 3 | 95911–95934 | 1256154 | `8c6b4da17cf71f195d6e7eeb4f5ddfd35186ab8e2fbdd3fa0b48c3a1bc5c2cd7` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1/checkpoints/cooperative_mappo_v1_ep32_ep000032.pt` | cooperative_joint_v1 | global | 32 | 4 | 95911–95942 | 1256154 | `366fd213385ece75e6e0310a69c1e1d4ced8f60dfe8b70ffd7c3d0cfc42e343d` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1/cooperative_mappo_v1_ep32.pt` | cooperative_joint_v1 | global | 32 | 4 | 95911–95942 | 1256154 | `366fd213385ece75e6e0310a69c1e1d4ced8f60dfe8b70ffd7c3d0cfc42e343d` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000008.pt` | cooperative_joint_owner_conditioned_v1 | global | 8 | 1 | 95911–95918 | 1483482 | `cb1be33b650af15175f2156d86f0e99feb848deafa0c42c84fe566924385e2ee` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000016.pt` | cooperative_joint_owner_conditioned_v1 | global | 16 | 2 | 95911–95926 | 1483482 | `18137ff2135385131cf402464f1f08a2bef744c75e2a71f4423824b2ab30cdc3` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000024.pt` | cooperative_joint_owner_conditioned_v1 | global | 24 | 3 | 95911–95934 | 1483482 | `d48d2671ea5c4daaeb104ece0ff3ee1ddba44c17937ce73dda6230706de59451` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1_1_as/checkpoints/cooperative_mappo_v1_1_as_ep32_ep000032.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95911–95942 | 1483482 | `dbfd80b877af31d6f58d46393e6df21a9bf3f6ca90dcd297661ba08286c1d65c` |
| `runs/cooperative_mappo_v1_1_as/paired_short_20tls_3seeds/seed95911/v1_1_as/cooperative_mappo_v1_1_as_ep32.pt` | cooperative_joint_owner_conditioned_v1 | global | 32 | 4 | 95911–95942 | 1483482 | `dbfd80b877af31d6f58d46393e6df21a9bf3f6ca90dcd297661ba08286c1d65c` |
| `runs/cooperative_mappo_v1_1_as/smoke_4tls_seed95701/checkpoints/cooperative_mappo_v1_1_as_ep1_ep000001.pt` | cooperative_joint_owner_conditioned_v1 | global | 1 | 1 | 95701–95701 | 1409498 | `b87da978f64dce6f8d296309663400320b932dc475357d03e9d2731fdeea53ef` |
| `runs/cooperative_mappo_v1_1_as/smoke_4tls_seed95701/cooperative_mappo_v1_1_as_ep1.pt` | cooperative_joint_owner_conditioned_v1 | global | 1 | 1 | 95701–95701 | 1409498 | `b87da978f64dce6f8d296309663400320b932dc475357d03e9d2731fdeea53ef` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/global/checkpoints/mappo_v1_global_scratch_ep16_ep000008.pt` | mappo_v1 | global | 8 | 1 | 94101–94108 | 1482906 | `8713d6acaf1877156d56727467c23360ef30823961f46a6fe531f9f86f8764db` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/global/checkpoints/mappo_v1_global_scratch_ep16_ep000016.pt` | mappo_v1 | global | 16 | 2 | 94101–94116 | 1482906 | `cc66deb85543350d6b9f185cdc461140282a4cb136b10d0435a5d29a3e4f1246` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/global/mappo_v1_global_scratch_ep16.pt` | mappo_v1 | global | 16 | 2 | 94101–94116 | 1482906 | `cc66deb85543350d6b9f185cdc461140282a4cb136b10d0435a5d29a3e4f1246` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/local/checkpoints/ippo_local_control_scratch_ep16_ep000008.pt` | mappo_v1 | local | 8 | 1 | 94101–94108 | 1055026 | `2c376b333990ae0a5ae8c19b48bbeaff4e74b9872838d6c650396b3acddb3161` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/local/checkpoints/ippo_local_control_scratch_ep16_ep000016.pt` | mappo_v1 | local | 16 | 2 | 94101–94116 | 1055026 | `91cedcde8b8aadd0d9fca3dc1b8e83ec39004253db98f24a35cd73e37fa3e6c9` |
| `runs/diagnostic_smoke_20tls_16ep_8w_seed94101/local/ippo_local_control_scratch_ep16.pt` | mappo_v1 | local | 16 | 2 | 94101–94116 | 1055026 | `91cedcde8b8aadd0d9fca3dc1b8e83ec39004253db98f24a35cd73e37fa3e6c9` |
| `runs/mappo_v2/A/R-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95101–95132 | 2600054 | `6d8354d9e57bc48eb5c797c45c06292948a8f51355343d47d513d71d53031bcc` |
| `runs/mappo_v2/A/R-G/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95101–95132 | 2600054 | `6d8354d9e57bc48eb5c797c45c06292948a8f51355343d47d513d71d53031bcc` |
| `runs/mappo_v2/A/R-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95101–95132 | 2600054 | `7dd5006e4b95d47d0e4e9d50902fc244658485e7d8ed291a67b1dada879aa573` |
| `runs/mappo_v2/A/R-L/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95101–95132 | 2600054 | `7dd5006e4b95d47d0e4e9d50902fc244658485e7d8ed291a67b1dada879aa573` |
| `runs/mappo_v2/A/S-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95101–95132 | 1483162 | `ed8f81cf45a369c628f48bf0d1dd77e8a7abeb665d871ec2ff66c7718b7c3ffa` |
| `runs/mappo_v2/A/S-G/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95101–95132 | 1483162 | `ed8f81cf45a369c628f48bf0d1dd77e8a7abeb665d871ec2ff66c7718b7c3ffa` |
| `runs/mappo_v2/A/S-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95101–95132 | 1483162 | `eebda66578b409331f51df5bfe032d83971e31dea210653328035273960f66d7` |
| `runs/mappo_v2/A/S-L/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95101–95132 | 1483162 | `eebda66578b409331f51df5bfe032d83971e31dea210653328035273960f66d7` |
| `runs/mappo_v2/B/R-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95201–95232 | 2599926 | `8db8f56ee5d19168ad0f7b074e95b9ac15153532a9d371578e4f3037fa9fc693` |
| `runs/mappo_v2/B/R-G/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95201–95232 | 2599926 | `8db8f56ee5d19168ad0f7b074e95b9ac15153532a9d371578e4f3037fa9fc693` |
| `runs/mappo_v2/B/R-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95201–95232 | 2599926 | `6fbc00b6551500244e33f6aafc5e3cdaf5329584ef9f74be3498873778e4c192` |
| `runs/mappo_v2/B/R-L/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95201–95232 | 2599926 | `6fbc00b6551500244e33f6aafc5e3cdaf5329584ef9f74be3498873778e4c192` |
| `runs/mappo_v2/B/S-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95201–95232 | 1483034 | `b13d3e32039a2aab416bd8f9652c52dff36c50a53097efb8672738461a67f0ce` |
| `runs/mappo_v2/B/S-G/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95201–95232 | 1483034 | `b13d3e32039a2aab416bd8f9652c52dff36c50a53097efb8672738461a67f0ce` |
| `runs/mappo_v2/B/S-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95201–95232 | 1483034 | `7a1784878061c1e48c6716f23c596b42e160de56879a7655f1400f875dd84494` |
| `runs/mappo_v2/B/S-L/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95201–95232 | 1483034 | `7a1784878061c1e48c6716f23c596b42e160de56879a7655f1400f875dd84494` |
| `runs/mappo_v2/C/R-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95301–95332 | 2599926 | `b337a7cd276b33a2d63f634ad66a0d54d00258b16ba5892d8d0e23e5588b4123` |
| `runs/mappo_v2/C/R-G/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | global | 32 | 4 | 95301–95332 | 2599926 | `b337a7cd276b33a2d63f634ad66a0d54d00258b16ba5892d8d0e23e5588b4123` |
| `runs/mappo_v2/C/R-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95301–95332 | 2599926 | `fc8b19338b2d178fba124b17ad03343c167179fab754b71b88fb6410c2fdda17` |
| `runs/mappo_v2/C/R-L/mappo_ep32.pt` | mappo_v2_isomorphic_residual_actor | local | 32 | 4 | 95301–95332 | 2599926 | `fc8b19338b2d178fba124b17ad03343c167179fab754b71b88fb6410c2fdda17` |
| `runs/mappo_v2/C/S-G/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95301–95332 | 1483098 | `d25875fbf2440dbf8effb2aa0f70af461497749e38a1b6dc40c7d5199b0d49c5` |
| `runs/mappo_v2/C/S-G/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | global | 32 | 4 | 95301–95332 | 1483098 | `d25875fbf2440dbf8effb2aa0f70af461497749e38a1b6dc40c7d5199b0d49c5` |
| `runs/mappo_v2/C/S-L/checkpoints/mappo_ep32_ep000032.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95301–95332 | 1483098 | `fc003b3effb9d294144335623be8c251df2ad98f940f7475238baca747d7fe24` |
| `runs/mappo_v2/C/S-L/mappo_ep32.pt` | mappo_v2_isomorphic_shared_actor | local | 32 | 4 | 95301–95332 | 1483098 | `fc003b3effb9d294144335623be8c251df2ad98f940f7475238baca747d7fe24` |
| `runs/mappo_v2/smoke/R-G/checkpoints/mappo_smoke_ep000008.pt` | mappo_v2_isomorphic_residual_actor | global | 8 | 1 | 95401–95408 | 1610550 | `da2e7bbca7ee3478af90ccf11b6d478718e9c71602f7c8e95ab44ff8f6d2b4b9` |
| `runs/mappo_v2/smoke/R-G/mappo_smoke.pt` | mappo_v2_isomorphic_residual_actor | global | 8 | 1 | 95401–95408 | 1610550 | `da2e7bbca7ee3478af90ccf11b6d478718e9c71602f7c8e95ab44ff8f6d2b4b9` |
| `runs/mappo_v2/smoke/R-L/checkpoints/mappo_smoke_ep000008.pt` | mappo_v2_isomorphic_residual_actor | local | 8 | 1 | 95401–95408 | 1610550 | `33a10528c5cab5bcce19a5d8c88a5407a2667a38362bd0f1ce58078fddbf5de2` |
| `runs/mappo_v2/smoke/R-L/mappo_smoke.pt` | mappo_v2_isomorphic_residual_actor | local | 8 | 1 | 95401–95408 | 1610550 | `33a10528c5cab5bcce19a5d8c88a5407a2667a38362bd0f1ce58078fddbf5de2` |
| `runs/paired_medium_20tls_32ep_seed93101/global/checkpoints/mappo_v1_scratch_ep32_ep000020.pt` | mappo_v1 | global | 20 | 5 | 93101–93120 | 1482906 | `338701d8189062b03e30f83cbce560472fa8040c13e0668de59ebc17b189802f` |
| `runs/paired_medium_20tls_32ep_seed93101/global/checkpoints/mappo_v1_scratch_ep32_ep000024.pt` | mappo_v1 | global | 24 | 6 | 93101–93124 | 1482906 | `2d757096ab24a29de47585644b7106bbfcbfd2965a755d83df1704bb250124a3` |
| `runs/paired_medium_20tls_32ep_seed93101/global/checkpoints/mappo_v1_scratch_ep32_ep000028.pt` | mappo_v1 | global | 28 | 7 | 93101–93128 | 1482906 | `ff9e68a7e8e8f19e1ac16736c3708e14c40fdc45d0763e387dd8eaddc90f1e56` |
| `runs/paired_medium_20tls_32ep_seed93101/global/checkpoints/mappo_v1_scratch_ep32_ep000032.pt` | mappo_v1 | global | 32 | 8 | 93101–93132 | 1482906 | `7376201fa85916dd15e02984c21c891852662afa2bab5c303373481ace41ae6a` |
| `runs/paired_medium_20tls_32ep_seed93101/global/mappo_v1_scratch_ep32.pt` | mappo_v1 | global | 32 | 8 | 93101–93132 | 1482906 | `7376201fa85916dd15e02984c21c891852662afa2bab5c303373481ace41ae6a` |
| `runs/paired_medium_20tls_32ep_seed93101/local/checkpoints/ippo_v8_scratch_ep32_ep000020.pt` | mappo_v1 | local | 20 | 5 | 93101–93120 | 1055026 | `c18b54eec4ca8310915108455fe5d8bc6bb4ca879abd9e4b63455efd14b2a6ad` |
| `runs/paired_medium_20tls_32ep_seed93101/local/checkpoints/ippo_v8_scratch_ep32_ep000024.pt` | mappo_v1 | local | 24 | 6 | 93101–93124 | 1055026 | `8efe7a899ae857595db42e330cb317e63e7af293465d17ec6cb1d3a4ee8ea918` |
| `runs/paired_medium_20tls_32ep_seed93101/local/checkpoints/ippo_v8_scratch_ep32_ep000028.pt` | mappo_v1 | local | 28 | 7 | 93101–93128 | 1055026 | `4c14e885594956e4ed747a960cd2344490509c44f7ca0e68681498d69b8f9bb2` |
| `runs/paired_medium_20tls_32ep_seed93101/local/checkpoints/ippo_v8_scratch_ep32_ep000032.pt` | mappo_v1 | local | 32 | 8 | 93101–93132 | 1055026 | `73d693a721f615f127f096e2532f39469e9e593d71a301fb3cae34aa4cb26697` |
| `runs/paired_medium_20tls_32ep_seed93101/local/ippo_v8_scratch_ep32.pt` | mappo_v1 | local | 32 | 8 | 93101–93132 | 1055026 | `73d693a721f615f127f096e2532f39469e9e593d71a301fb3cae34aa4cb26697` |
| `runs/paired_short_20tls_16ep_seed93101/global/checkpoints/mappo_v1_scratch_ep16_ep000004.pt` | mappo_v1 | global | 4 | 1 | 93101–93104 | 1482842 | `1e4bde7b880c0319f7eee4549db9cc7b7fd3cd0a22f582da103a756ef8e9cd7b` |
| `runs/paired_short_20tls_16ep_seed93101/global/checkpoints/mappo_v1_scratch_ep16_ep000008.pt` | mappo_v1 | global | 8 | 2 | 93101–93108 | 1482842 | `95873a8077758b2cddfbdb12f1ca1896ddcccea0e3ac0f64eba9f882dd95f35c` |
| `runs/paired_short_20tls_16ep_seed93101/global/checkpoints/mappo_v1_scratch_ep16_ep000012.pt` | mappo_v1 | global | 12 | 3 | 93101–93112 | 1482842 | `e329f59a09dc3b8d1866e0c896d942e7235b24f50e5b9980172089c655cd1c14` |
| `runs/paired_short_20tls_16ep_seed93101/global/checkpoints/mappo_v1_scratch_ep16_ep000016.pt` | mappo_v1 | global | 16 | 4 | 93101–93116 | 1482842 | `80c0d9de87ecdd2da50227e91da44371f6885f6990cf106dd3aa85b746c7e39d` |
| `runs/paired_short_20tls_16ep_seed93101/global/mappo_v1_scratch_ep16.pt` | mappo_v1 | global | 16 | 4 | 93101–93116 | 1482842 | `80c0d9de87ecdd2da50227e91da44371f6885f6990cf106dd3aa85b746c7e39d` |
| `runs/paired_short_20tls_16ep_seed93101/local/checkpoints/ippo_v8_scratch_ep16_ep000004.pt` | mappo_v1 | local | 4 | 1 | 93101–93104 | 1054962 | `17d9cff3e8df8385f4de897da9331721271164a19d6b59cd35a1b7bf4acdee90` |
| `runs/paired_short_20tls_16ep_seed93101/local/checkpoints/ippo_v8_scratch_ep16_ep000008.pt` | mappo_v1 | local | 8 | 2 | 93101–93108 | 1054962 | `fe75a16e07d3a374e8c79ba2c30f16b8e6e1580804732515e8360d60c2c179b2` |
| `runs/paired_short_20tls_16ep_seed93101/local/checkpoints/ippo_v8_scratch_ep16_ep000012.pt` | mappo_v1 | local | 12 | 3 | 93101–93112 | 1054962 | `e9159af5df253f7ad99f6c798c7e58ef955383d086675fc61c9dcbfa6d214e53` |
| `runs/paired_short_20tls_16ep_seed93101/local/checkpoints/ippo_v8_scratch_ep16_ep000016.pt` | mappo_v1 | local | 16 | 4 | 93101–93116 | 1054962 | `3a52cc0021ae205953a66857fb52b82a2fa026e1d974d86123c6d720de53cf79` |
| `runs/paired_short_20tls_16ep_seed93101/local/ippo_v8_scratch_ep16.pt` | mappo_v1 | local | 16 | 4 | 93101–93116 | 1054962 | `3a52cc0021ae205953a66857fb52b82a2fa026e1d974d86123c6d720de53cf79` |
| `runs/smoke_4tls/checkpoints/mappo_v1_smoke_ep000004.pt` | mappo_v1 | global | 4 | 1 | 93001–93004 | 1408730 | `ad65c4bd6f5d1241c9c02e7a993df880e521c6ce3d9660d07697d0027bbde5b4` |
| `runs/smoke_4tls/mappo_v1_smoke.pt` | mappo_v1 | global | 4 | 1 | 93001–93004 | 1408730 | `ad65c4bd6f5d1241c9c02e7a993df880e521c6ce3d9660d07697d0027bbde5b4` |

合计: 125 个 checkpoint，181541354 bytes。

## 2. 源码/配置 SHA-256（随归档提交）

| 相对路径 | SHA-256 |
|---|---|
| `algorithms/ippo/evaluate_paired.py` | `1a03b42a2565800fb0a82247a0bbba1e45de3975a505cb8e15d23c165100eb5c` |
| `algorithms/mappo/__init__.py` | `d8d266c6440eb339fb923645f2c44e2db2d14dede6eb7a73d1b8192118c29abc` |
| `algorithms/mappo/checkpoint.py` | `5b0ffa4c5a4b599672bf3dbb8828b03b5b01726e88d176394f306ffd62e6e443` |
| `algorithms/mappo/config.py` | `19c53c1c1994f8c1e5436861e714798920618921a8f369f25fdca246a3de06c5` |
| `algorithms/mappo/controller.py` | `b05fe23194bdc59d8af4e7a1923cc855b402e457f89343d5fea62a7ecfeb0880` |
| `algorithms/mappo/diagnose_critic_signal.py` | `f660de717161e8676608a8d6cd6b71ada2127b1874f9af779f94c9fb3940193f` |
| `algorithms/mappo/diagnostics.py` | `d82cd96fc1e5b4cc1abaf386b4c06fac8f4697eac46a1acd02313a39fb9ed56c` |
| `algorithms/mappo/evaluate_checkpoint.py` | `f3a3f122b857164f884ca92a4e0269390d0bbce1707058c2e82a2727891541e4` |
| `algorithms/mappo/evaluate_factorial.py` | `3adf2d91977ef7d65ca7170a50fd44ca1d11f42829aad9d60428ba869a328e37` |
| `algorithms/mappo/evaluate_paired.py` | `ad0d7220692c05be001f9af05e153d476ff6b41c200b52a333f77378e7daa3e8` |
| `algorithms/mappo/experiment_v2.py` | `85a5fc0fdb3411c49680f717e3c1ec64036222a492bc59c008dfb418f5c43c2e` |
| `algorithms/mappo/features.py` | `287d0c554405a33bbcba45b7f7f0bb2eda541369bf7b4b07ebcb8487ffe312cb` |
| `algorithms/mappo/joint_rollout.py` | `20610d7d692ec2a4a789550f73dd3c3a3a1c8d53eeff2e7a115d6681bcbb1045` |
| `algorithms/mappo/models.py` | `0f134935fef0bd4f386334714846284ec2994bac1f0026ff74fc4e2a439855f0` |
| `algorithms/mappo/parallel_train.py` | `b014b53cd20db0b9e4308a16fde1f7f0574f37776c08652956d513ef158577a7` |
| `algorithms/mappo/reward.py` | `89bb11156dc7dc2d397a5f1be889b71669e67d581387db81a55c239e04e52aa4` |
| `algorithms/mappo/rollout.py` | `6a787999f335ca8dea431d16b172c28254b81a7225791ec282f47ce457dbc3ec` |
| `algorithms/mappo/test_batch_builder.py` | `5c93a528bc66431cda7eb8a4c3b2a56c14846c48d2d31e25853ea96e5c87226c` |
| `algorithms/mappo/test_checkpoint.py` | `3c876d164663a825468b11104fed0d28dcc423a40b951efd581e0d8fbe16493f` |
| `algorithms/mappo/test_config.py` | `624570dd84fe8db9fc1b4f4221c79b7b112271a54a049c1e36a71c9f56929e98` |
| `algorithms/mappo/test_diagnostics.py` | `a789653b26747d8d9c161bb744216e147884deef598001446046320c7cfffdac` |
| `algorithms/mappo/test_entrypoint.py` | `920816a3b79dc81d35f4f3d541bd2ff19452d2ea2fe7f82b7de2dd78abc33daf` |
| `algorithms/mappo/test_evaluate_checkpoint.py` | `472d2917e7056ea5f109d2b8aea6cadcea5648afd7067ca41e004d96ae98923b` |
| `algorithms/mappo/test_evaluate_factorial.py` | `2a7d4668486dbd59f15c8b0fab17774d7aa0c8fa9990ef1ce9e2cb700f67f2a0` |
| `algorithms/mappo/test_evaluate_paired.py` | `08bc45fcebf325e7f1fa550a18d48e2cda9db16d4ed8819cf5b64f6e72a8b29b` |
| `algorithms/mappo/test_experiment_v2.py` | `86b8a56ade8fbfb828e613fe68a9a69f43bef59590f188f708e2e8117294d17b` |
| `algorithms/mappo/test_features.py` | `a0ed563a3b71df5917ec0c2b652f875feb1d36057ebf53d23fdb470d0d70cc18` |
| `algorithms/mappo/test_ippo_parity.py` | `bce512ba0474ca005a94349e56da3a77e262363626ece653e45123e178cbbf43` |
| `algorithms/mappo/test_joint_rollout.py` | `7934641fb44ff549399631a306d8d77152701ba7658ebdb7342da0912fd0cf5b` |
| `algorithms/mappo/test_models.py` | `60b4d751b34e9d0a9b3d44e37a6b487a8726270126164703af560d342d482325` |
| `algorithms/mappo/test_parallel_train.py` | `ac3e35c0245911ff2e22cec287a14d9fdbbc88834b73aa65b3a4920a113ec782` |
| `algorithms/mappo/test_protocol.py` | `faf040d5428dc01d3fcc3f2dd817130a6f246fd7ddcf148b6a08e80044fd32b5` |
| `algorithms/mappo/test_reward.py` | `1db7de8f56994f75c49fd159a00149ac45c4d8e961bba185cd38726a4f965724` |
| `algorithms/mappo/test_rollout.py` | `1ef24b64a8ce9e0eb499347b5fcb57a6fdab284c7d9912cc0011984f29fb5208` |
| `algorithms/mappo/test_team_reward.py` | `dcad77b21098d6aca72341b645f65e9e95d9bb1bda7be391fdd2d19a24f4c9dd` |
| `algorithms/mappo/test_train.py` | `fc46b351afbf4634bb7c1d0bdfe8bcd866efa90b83508eb72b380b0f85822c7e` |
| `algorithms/mappo/test_trainer.py` | `783fe3527c0988ef0916cd5d01a6bb18199341ed289bf757c2e37f7b7c5531ab` |
| `algorithms/mappo/train.py` | `4b17e80305394752dd2803b640da5b94287a38ec6fc504d1131ad2907fbadee6` |
| `algorithms/mappo/trainer.py` | `65a45c257333b4d1e2fa54e12faaaf761c7f98249510efe165f7889731adcd70` |
| `simulation/sumo/tripinfo.py` | `d85f70d50ea2abe3c746b909438fe2b0f3c3efc255271f1a08e1136d4d3e85dd` |

## 3. SUMO/网络生成产物 SHA-256（gitignored，仅磁盘保留）

| 相对路径 | size(B) | SHA-256 |
|---|---|---|
| `data/maps/sumo/generated/manifests/tls_manifest.json` | 337865 | `1125780013c60200114f12ee6c9f2c08e6cdcfcaeb4ab54fc59806013c00cf27` |
| `data/maps/sumo/generated/manifests/traffic_manifest.json` | 33167 | `dc759a9e900c2ba85c90924cc8f6b6f79552c9be1134a5cb873d0ca973daa7bc` |
| `data/maps/sumo/generated/network/TotalMap_20.signals.net.xml` | 48310601 | `ca0adc2edffe0b4db746e561771b56b87607995278e0c557561ac2f4a933bd34` |
| `data/maps/sumo/generated/reports/official_tls_connections.csv` | 32993 | `8a83da69e83fda6be5ba02c985bc1b22355159cb0f0e41bbfb049740f378d66e` |
| `data/maps/sumo/generated/reports/traffic_evening_peak_bus_mismatch.xml` | 524 | `dc7ea6c7c22be921ab59c242c3747e1dcb04ff815cdd855043f5641127208aaf` |
| `data/maps/sumo/generated/reports/traffic_evening_peak_electric_bicycle_mismatch.xml` | 537 | `87cdc18e70664467b9f7957ad5b59ea832241e85a93b80dd3ad4532cccb99444` |
| `data/maps/sumo/generated/reports/traffic_evening_peak_passenger_mismatch.xml` | 530 | `aa923ad286f5dd49153602a0b92ee26245a0a0d8eb1229c4720811db4ca0e0e3` |
| `data/maps/sumo/generated/reports/traffic_evening_peak_truck_mismatch.xml` | 526 | `26e33423f9714802548a69a3821be5119ade29edbe68f3f3b27f777e4b748fac` |
| `data/maps/sumo/generated/reports/traffic_morning_peak_bus_mismatch.xml` | 524 | `25bd685cb19d9bb6da81bfaffc025d738fa865c0ffecb99166561fdb8d66de12` |
| `data/maps/sumo/generated/reports/traffic_morning_peak_electric_bicycle_mismatch.xml` | 537 | `15ca24100bc761349bbc01b331e1955c0ab26d7de7f4579f7f655458631d6b7f` |
| `data/maps/sumo/generated/reports/traffic_morning_peak_passenger_mismatch.xml` | 530 | `35d2b5ca662aa2fd9301a4750c22848a27a4374c5e8acceb76b689c2f47af0f5` |
| `data/maps/sumo/generated/reports/traffic_morning_peak_truck_mismatch.xml` | 526 | `a5d38d6613cacc33d81c12b17f246b7449bc1195e59eb4e82756a0ff93f59d88` |
| `data/maps/sumo/generated/reports/traffic_od_evening_peak.csv` | 534 | `111e5219a18ce1d1004c094b43ff7fc30ccc1d44d26f5e5c15481608dff06803` |
| `data/maps/sumo/generated/reports/traffic_od_evening_peak.json` | 3736 | `dcc4de270145ecb67fc663bf838bb494748133daf3df4e78a76dc71bd5faed77` |
| `data/maps/sumo/generated/reports/traffic_od_morning_peak.csv` | 539 | `3e19c359f1c2315b4e09b6f8eeea1e0ea63dac3b49739b6707f4518359c4cae8` |
| `data/maps/sumo/generated/reports/traffic_od_morning_peak.json` | 3728 | `51c019bd8cfe0d92730637598316977cb59002f4ffa6095060184cc36c92a48c` |
| `data/maps/sumo/generated/reports/traffic_od_off_peak.csv` | 518 | `ae468e73610a467cc227c34c9cafb69dd7e56c8df5e38589095b840341456eda` |
| `data/maps/sumo/generated/reports/traffic_od_off_peak.json` | 3701 | `11625816cf65f27989c03304925806a7166dcd60f9f8044220259614ebfef2b8` |
| `data/maps/sumo/generated/reports/traffic_off_peak_bus_mismatch.xml` | 520 | `72f0626e716122526978ac8695f950b22f41ded758e6ddbe96bc55f9bbb1de16` |
| `data/maps/sumo/generated/reports/traffic_off_peak_electric_bicycle_mismatch.xml` | 533 | `e2defed99f6ad6933a9757c10a269dd70a7bc1236e901eae3db8e09d0109fea1` |
| `data/maps/sumo/generated/reports/traffic_off_peak_passenger_mismatch.xml` | 526 | `db65e21bd40ae9a9f494a687cab4b21ef7be6fe2dcfd3cc32fb166c8b9e307c7` |
| `data/maps/sumo/generated/reports/traffic_off_peak_truck_mismatch.xml` | 522 | `c38dc500fdd2ab83c04259f80efecff2dce1b96a20b71b32f501fe829b421e7e` |
| `data/maps/sumo/generated/reports/traffic_quality_evening_peak.csv` | 207750 | `92562e82492a9dfcb004c5918877c8420f15f0323ecac0383d54cc4babca9b18` |
| `data/maps/sumo/generated/reports/traffic_quality_evening_peak.json` | 1559456 | `f62a76fd262b64ca7d7d41f9526ab790bf55e53eaad5c5800255489716e1cee2` |
| `data/maps/sumo/generated/reports/traffic_quality_morning_peak.csv` | 207440 | `46ce3c3356c7c484fcf93d50b24c8b3f40bbfcb3db52f8201a61ddfdbcb03fdd` |
| `data/maps/sumo/generated/reports/traffic_quality_morning_peak.json` | 1559045 | `3f97c5665efb4a15e6436f2d3d6e181277e723025a906b3e8dc8d1901c69697c` |
| `data/maps/sumo/generated/reports/traffic_quality_off_peak.csv` | 206418 | `caaadc8c5699599d8d74393633d8fdaceae5f0fd4efc92dcdb2b7913cdcc44e8` |
| `data/maps/sumo/generated/reports/traffic_quality_off_peak.json` | 1557340 | `1df9f3fcc3aab70c09db6e727440028efeb5b577d13fc725aa93493a336802f0` |
| `data/maps/sumo/generated/signals/official_tls.add.xml` | 35211 | `c238ecb748dd288618d500146260994a6ac733cbe4793eac7d01ca2fc44f22fc` |
| `data/maps/sumo/generated/traffic/global/evening_peak/routes.rou.xml` | 11433237 | `4094f5d5f839bcfa63b8d0e10784c180e6a6d6ebe922d299783b0ef6f51563d8` |
| `data/maps/sumo/generated/traffic/global/evening_peak/signals.add.xml` | 11885 | `4c7f43c5412fc02082e5fccb9a09758637df826f34f8ded31344a8daf2081e8b` |
| `data/maps/sumo/generated/traffic/global/evening_peak/simulation.sumocfg` | 422 | `411b73b8790e36dd90fe4e55fdf1d8d4d6ed3e31876a00532effd4049ca43be9` |
| `data/maps/sumo/generated/traffic/global/evening_peak/traffic_od_evening_peak.csv` | 534 | `111e5219a18ce1d1004c094b43ff7fc30ccc1d44d26f5e5c15481608dff06803` |
| `data/maps/sumo/generated/traffic/global/evening_peak/traffic_od_evening_peak.json` | 3736 | `dcc4de270145ecb67fc663bf838bb494748133daf3df4e78a76dc71bd5faed77` |
| `data/maps/sumo/generated/traffic/global/morning_peak/routes.rou.xml` | 10434212 | `79325f7e77480a31d661b8dbe9def177c699073112cac5cc6e1f26b3bbebedf7` |
| `data/maps/sumo/generated/traffic/global/morning_peak/signals.add.xml` | 11885 | `a7156025f2e0ad22e7512d379278954d5c43c79cfc8d8185c6aacce35e2ec7a8` |
| `data/maps/sumo/generated/traffic/global/morning_peak/simulation.sumocfg` | 422 | `411b73b8790e36dd90fe4e55fdf1d8d4d6ed3e31876a00532effd4049ca43be9` |
| `data/maps/sumo/generated/traffic/global/morning_peak/traffic_od_morning_peak.csv` | 539 | `3e19c359f1c2315b4e09b6f8eeea1e0ea63dac3b49739b6707f4518359c4cae8` |
| `data/maps/sumo/generated/traffic/global/morning_peak/traffic_od_morning_peak.json` | 3728 | `51c019bd8cfe0d92730637598316977cb59002f4ffa6095060184cc36c92a48c` |
| `data/maps/sumo/generated/traffic/global/off_peak/routes.rou.xml` | 7309835 | `82584cb91d17bb6a294e4bddcddb2daae0af60df9aa4d2a3eda888cc0504d34c` |
| `data/maps/sumo/generated/traffic/global/off_peak/signals.add.xml` | 11571 | `f271e7c55e784ca34eb3885afcb3c3d731d4992465fe0f30831800e961a73069` |
| `data/maps/sumo/generated/traffic/global/off_peak/simulation.sumocfg` | 422 | `411b73b8790e36dd90fe4e55fdf1d8d4d6ed3e31876a00532effd4049ca43be9` |
| `data/maps/sumo/generated/traffic/global/off_peak/traffic_od_off_peak.csv` | 518 | `ae468e73610a467cc227c34c9cafb69dd7e56c8df5e38589095b840341456eda` |
| `data/maps/sumo/generated/traffic/global/off_peak/traffic_od_off_peak.json` | 3701 | `11625816cf65f27989c03304925806a7166dcd60f9f8044220259614ebfef2b8` |

## 4. 复现命令（详见 task_plan.md / progress.md / findings.md）

```bash
# 全量 MAPPO/回归测试
python3 -m pytest algorithms/mappo -q
# 训练：parallel_train（每组 seed/方法见 runs/*/REPORT.md 与 train.log）
python3 -m algorithms.mappo.parallel_train --help
# 配对评估：evaluate_paired（评价口径 simulation/sumo/tripinfo.py，md5 c98be49d）
python3 -m algorithms.mappo.evaluate_paired --help
```
