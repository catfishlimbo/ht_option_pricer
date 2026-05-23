# 熔断气囊期权模型验证输出

- 网格方法: `fixed`
- 空间网格数: `4000`
- Spot sweep: `2600` 到 `3900`, 共 `651` 个点

## 常规测试

| case        | pv         | delta     | gamma     | vega       | theta    | rho       |
| ----------- | ---------- | --------- | --------- | ---------- | -------- | --------- |
| call_airbag | 137.896993 | 6.801134  | -0.010991 | -15.156749 | 5.423729 | 0.162026  |
| put_airbag  | 129.687047 | -6.909522 | -0.010324 | -14.151592 | 5.109401 | -0.168689 |

## 压力情景测试

| case        | scenario             | pv           | delta     | gamma     | vega       | theta        | rho       |
| ----------- | -------------------- | ------------ | --------- | --------- | ---------- | ------------ | --------- |
| call_airbag | spot*1.2（已敲出）        | 1200.000000  | 0.000000  | 0.000000  | 0.000000   | -1200.000000 | 0.000000  |
| call_airbag | spot*0.8（已敲入）        | -5985.324100 | 9.975540  | -0.000000 | 0.000000   | 5985.324100  | 0.260584  |
| call_airbag | spot*1.045（临近敲出）     | 1045.537489  | 7.256080  | 0.216708  | -9.497292  | 0.399974     | 0.040532  |
| call_airbag | spot*0.955（临近敲入）     | -994.039423  | 8.195078  | 0.052013  | -6.726375  | 2.128315     | 0.244562  |
| call_airbag | vol*1.5              | 27.630599    | 6.900290  | -0.005334 | -13.208381 | 6.033461     | 0.158422  |
| call_airbag | vol*0.5              | 196.055781   | 4.848835  | 0.015044  | 6.047725   | -2.001886    | 0.124130  |
| call_airbag | T=1/245              | 96.310079    | 4.016701  | 0.109227  | 6.352033   | -93.066836   | 0.005294  |
| call_airbag | T=80/245             | 20.600762    | 7.011617  | -0.000775 | -9.542896  | 0.386595     | 0.595018  |
| call_airbag | time_steps_per_day=1 | 135.933991   | 6.705014  | -0.011456 | -15.726540 | 5.577884     | 0.161010  |
| call_airbag | time_steps_per_day=8 | 138.260498   | 6.817542  | -0.010895 | -15.043801 | 5.390834     | 0.162206  |
| put_airbag  | spot*1.2（已敲入）        | -5985.324100 | -9.975540 | 0.000000  | 0.000000   | 5985.324100  | -0.268728 |
| put_airbag  | spot*0.8（已敲出）        | 1200.000000  | 0.000000  | 0.000000  | 0.000000   | -1200.000000 | 0.000000  |
| put_airbag  | spot*1.045（临近敲入）     | -1001.197162 | -8.014933 | 0.053806  | -6.811923  | 1.988614     | -0.250691 |
| put_airbag  | spot*0.955（临近敲出）     | 1055.710230  | -7.417637 | 0.242305  | -8.661495  | 0.336943     | -0.041745 |
| put_airbag  | vol*1.5              | 27.355682    | -6.996457 | -0.004885 | -12.305008 | 5.527394     | -0.162973 |
| put_airbag  | vol*0.5              | 191.108274   | -4.978117 | 0.011397  | 3.967068   | -1.549015    | -0.130571 |
| put_airbag  | T=1/245              | 96.279931    | -3.994631 | 0.109053  | 6.326830   | -93.036687   | -0.005346 |
| put_airbag  | T=80/245             | 23.354724    | -7.068893 | -0.000680 | -8.933671  | 0.339881     | -0.609744 |
| put_airbag  | time_steps_per_day=1 | 128.031122   | -6.825745 | -0.010894 | -14.796590 | 5.308173     | -0.167700 |
| put_airbag  | time_steps_per_day=8 | 130.000472   | -6.923706 | -0.010211 | -14.025144 | 5.068692     | -0.168863 |

## 图片文件

- `call_airbag_pv_vs_spot.png`
- `call_airbag_delta_vs_spot.png`
- `call_airbag_gamma_vs_spot.png`
- `call_airbag_vega_vs_spot.png`
- `call_airbag_theta_vs_spot.png`
- `call_airbag_theta_vs_spot_between_barriers.png`
- `call_airbag_rho_vs_spot.png`
- `call_airbag_pre_expiry_payoff.png`
- `call_airbag_expiry_payoff.png`
- `put_airbag_pv_vs_spot.png`
- `put_airbag_delta_vs_spot.png`
- `put_airbag_gamma_vs_spot.png`
- `put_airbag_vega_vs_spot.png`
- `put_airbag_theta_vs_spot.png`
- `put_airbag_theta_vs_spot_between_barriers.png`
- `put_airbag_rho_vs_spot.png`
- `put_airbag_pre_expiry_payoff.png`
- `put_airbag_expiry_payoff.png`