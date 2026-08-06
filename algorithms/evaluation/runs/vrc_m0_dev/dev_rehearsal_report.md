# VRC 开发集彩排报告（66501-66508）

- **rehearsal_verdict**: `DEV_BLOCKED`
- **overall**: `FAIL`

## M0 审计
- status: `pass`
- checks: wiring=True, schema=True, exposure=True, observer_interval_1s=True, fuel_four_checks=True

## 锚点
- selected: `senior` (pooled M=16.015)

## 主 H1（VRC vs anchor）
- status: `fail`; wins 0/8; p=1; median rel improvement=-0.4095626853526762

## NoCollab H1
- status: `fail`; mean diff=4.498028673835126

## 二级门禁
- `avg_travel_time_s`: **pass** (ucb95=0.49874999999999403, lcb95=0.3712500000000034, bound=1.0)
- `avg_queue_length_veh`: **fail** (ucb95=0.095, lcb95=0.08375, bound=0.005)
- `fuel_intensity_l_per_100km`: **fail** (ucb95=0.6812500000000001, lcb95=0.5987500000000001, bound=0.05)
- `throughput`: **fail** (ucb95=0.9301948051948052, lcb95=0.893987341772152, bound=0.98)
- `unfinished_waiting_per_departed`: **fail** (ucb95=1.436773554311031, lcb95=1.397344093781181, bound=1.05)
- `end_waiting_per_departed`: **fail** (ucb95=1.423034888880229, lcb95=1.3865398608182984, bound=1.05)
- `end_queue_veh`: **fail** (ucb95=4.216216216216217, lcb95=3.186046511627907, bound=1.05)

## 安全门禁
- `emergency_braking`: **pass** tier=high anchor_rate=1006.339144215531

> 本报告为开发集彩排，不构成最终验收结论；最终集 77501-77510 尚未运行。
