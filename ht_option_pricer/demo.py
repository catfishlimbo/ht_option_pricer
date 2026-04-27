"""
ht_option_pricer demo

统一函数：
1） 计算pv：model.get_pv()
    - return value: pv
2) 计算全部希腊字母：model.get_greeks()
   - return dict: {'delta': , 'gamma': , 'vega': , 'theta': , 'rho': , 'phi': , 'dddt': , 'dddq': }
"""


import numpy as np
from ht_option_pricer.protos.protos import *
#
#
# # --------------------折价建仓凤凰雪球----------------------------
# from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
#
# # call
# ko_obs_dates = np.arange(6, 41 + 1, 5)
# obs_num = len(ko_obs_dates)
#
# s0 = 9383
# spot = s0
# ko_barrier = s0
# ki_barrier = s0 * 0.95
#
# ko_coupon = 0.2
# phoenix_coupon = 0.01 / 8
# phoenix_barrier = s0 * 0.95
#
# year_base = 245
#
# paras = {
#     'val_date': 0.5,
#     'end_date': ko_obs_dates[-1],
#     'notional': s0 * 1000,
#     'spot': spot,
#     's0': s0,
#     'ko_barriers': ko_barrier * np.ones(obs_num),
#     'ko_obs_dates': ko_obs_dates,
#     'vol': 0.22,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0,
#     'ko_coupons': ko_coupon * (ko_obs_dates - 1) / year_base,
#     'no_ko_coupon': 0.0,
#     'fixed_swap_coupons': np.zeros(obs_num),
#     'ki_flag': False,
#     'ki_barrier': ki_barrier,
#     'strike': s0,
#     'enhanced_strike': s0,
#     'enhanced_multiplier': 1,
#     'phoenix_coupons': phoenix_coupon * np.ones(obs_num),
#     'phoenix_barriers': phoenix_barrier * np.ones(obs_num),
#     'option_type': OptionType.call,
#     'ki_multiplier': 1.0,
#     'year_base': year_base,
#     's_steps': 4000,
#     'is_ko_frac': True,
#     'is_ki_frac': True,
# }
# model = DiscountedSnowball(**paras)
# pv = model.get_pv()
# print(pv, list(model.get_greeks().values()))
# # 60124.601050343634 [895.2311018271556, -0.46192418467560725, -3737.8981153194036, 5960.221366411155, 30.164905996934976, -303.0265000899526, -38.87510640111941, 0.2748735919179808]
#
#
# # put
# ko_obs_dates = np.arange(6, 41 + 1, 5)
# obs_num = len(ko_obs_dates)
# s0 = 9383
# spot = s0
# ko_barrier = s0
# ki_barrier = s0 * 1.05
#
# ko_coupon = 0.2
# phoenix_coupon = 0.01 / 8
# phoenix_barrier = s0 * 1.05
#
# year_base = 245
#
# paras = {
#     'val_date': 1,
#     'end_date': ko_obs_dates[-1],
#     'notional': s0 * 1000,
#     'spot': spot,
#     's0': s0,
#     'ko_barriers': ko_barrier * np.ones(obs_num),
#     'ko_obs_dates': ko_obs_dates,
#     'vol': 0.22,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0,
#     'ko_coupons': ko_coupon * (ko_obs_dates - 1) / year_base,
#     'no_ko_coupon': 0.0,
#     'fixed_swap_coupons': np.zeros(obs_num),
#     'ki_flag': False,
#     'ki_barrier': ki_barrier,
#     'strike': s0,
#     'enhanced_strike': s0,
#     'enhanced_multiplier': 1,
#     'phoenix_coupons': phoenix_coupon * np.ones(obs_num),
#     'phoenix_barriers': phoenix_barrier * np.ones(obs_num),
#     'option_type': OptionType.put,
#     'ki_multiplier': 1.0,
#     'year_base': year_base,
#     's_steps': 4000,
#     'is_ko_frac': False,
#     'is_ki_frac': True,
# }
# model = DiscountedSnowball(**paras)
# pv = model.get_pv()
# print(pv, list(model.get_greeks().values()))
# # 93227.52941660375 [-933.9490725179046, -0.4251034672106922, -2916.890226218762, 7154.007850401002, -31.032604480700684, 307.6238759311236, 87.71075465727233, 0.3597285198005693]
#
#
# # ------------------------------欧式雪球------------------------------
# print('\n', '--------欧式雪球')
# from ht_option_pricer.snowball.normal_snowball import Snowball
#
#
# tradingDaysPerPeriod = 20  # 观察频率
# obs_year_base = 240  # 观察日的年化系数
#
# endPeriod = 12  # 总期数
# lockedPeriod = 1  # 锁定期（即第一个观察期）
# lockedPeriod = max(lockedPeriod, 1)
# obs_num = endPeriod - lockedPeriod + 1
#
# start_date = 0  # 起始日
# end_date = tradingDaysPerPeriod * endPeriod  # 到期观察日
#
# val_date = 0
# s0 = 100  # 标的入场价格
# s = s0  # 标的当前价格
# notional = s0
# amount = notional / s0
#
# KO_barriers = 100 * np.ones(obs_num)
# KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(lockedPeriod, obs_num + 1)])  # 敲出观察日
#
# KOCoupon = 0.1  # 敲出票息
# KOCoupons = np.array([KOCoupon * (KO_obs_dates[j] - start_date) / obs_year_base for j in range(0, obs_num)])
# KOCoupons[6:] = 0.0
#
# NoKOCoupon = KOCoupons[-1]  # 未敲出票息
# FixedSwapCoupon = 0.0  # 互换的固定年化利息
# FixedSwapCoupons = np.array([FixedSwapCoupon * (KO_obs_dates[j] - start_date) / obs_year_base for j in range(0, obs_num)])
#
# ki_barrier = 70
#
# # 增强雪球参数
# enhancedCallStrike = s0
# enhancedCallMultiplier = 0
#
# # 凤凰参数
# phoenixCoupons = 0.00 * np.ones(obs_num)
# phoenixBarriers = 85 * np.ones(obs_num)
#
# vol = 0.3
# r = 0.03
# q = 0.07
# marginRate = 0.
#
# model = Snowball(
#     val_date=val_date,
#     end_date=end_date,
#     notional=notional,
#     spot=s,
#     s0=s0,
#     ko_barriers=KO_barriers,
#     ko_obs_dates=KO_obs_dates,
#     vol=vol,
#     r=r,
#     q=q,
#     margin_rate=marginRate,
#     ko_coupons=KOCoupons,
#     no_ko_coupon=NoKOCoupon,
#     fixed_swap_coupons=FixedSwapCoupons,
#     ki_flag=False,
#     ki_barrier=ki_barrier,
#     ki_multiplier=1,
#     strike=s0,
#     floor_rate=0,
#     year_base=obs_year_base,
#     enhanced_strike=enhancedCallStrike,
#     enhanced_multiplier=enhancedCallMultiplier,
#     phoenix_coupons=phoenixCoupons,
#     phoenix_barriers=phoenixBarriers,
#     option_type=1
# )
#
# print(model.get_pv())
# print(model.get_greeks())
# print(model.get_gap())
#
#
# # --------------------建仓累计----------------------------
from ht_option_pricer.accumulator import (
    FixedAccBarrierKI,
    FixedAccKI,
    LinearAccFusingKI,
    LinearAccFusingPlusKI,
    LinearAccKI,
    FixedAccFusingKI,
)
#
# # ----------------FixedAccBarrierKI-------------
# paras = {
#     'val_date': 1.5,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 95,
#     'barrier': 105,
#     'payoff': 2,
#     'base_quantity': 10,
#     'ki_barrier': 90,
#     'ki_strike': 98,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'option_type': OptionType.call,
# }
# model = FixedAccBarrierKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,
#     'payoff': 2,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'base_quantity': 10,
#     'barrier': 95,
#     'ki_barrier': 110,
#     'ki_strike': 102,
#     'option_type': OptionType.put,
#     'obs_price_list': None,
#     # 's_steps': 4000,
# }
# model = FixedAccBarrierKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# ----------------FixedAccKI-------------
# paras = {
#     'val_date': 1.9999,
#     'obs_date': 1,
#     'end_date': 20,
#     'spot': 3077,
#     'vol': 0.45,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 2000,
#     'payoff': 20,
#     'base_quantity': 1,
#     'ki_barrier': 2000,
#     'ki_strike': 2000,
#     'leverage': 2,
#     'final_position_quantity': 20,
#     'option_type': OptionType.call,
# }
# model = FixedAccKI(**paras)
# pv = model.get_pv()
# print(pv)
# # theta = model.get_theta()
# # print(f'theta:{theta}')
# delta = model.get_delta()
# print(f'delta:{delta}')
# dddt = model.get_dddt()
# print(f'dddt:{dddt}')
# print(model.get_greeks().values())
#
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,
#     'payoff': 2,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'base_quantity': 10,
#     'ki_barrier': 110,
#     'ki_strike': 102,
#     'option_type': OptionType.put,
# }
# model = FixedAccKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# ----------------LinearAccFusingKI-------------
# ---------call--------
# paras = {
#     'val_date': 1.1,
#     'obs_date': 1,
#     'end_date': 30,
#     'spot': 3374,
#     'vol': 0.1498,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 3321,
#     'barrier': 3435.32,
#     'payoff': 54.32,
#     'base_quantity': 150,
#     'ki_barrier': 3321,
#     'ki_strike': 3361,
#     'leverage': 2,
#     'final_position_quantity': 0,
#     'option_type': OptionType.call,
#     # 'obs_price_list': [3115]
# }
# model = LinearAccFusingKI(**paras)
# delta = model.get_delta()
# print(f'delta:{delta}')
# # theta = model.get_theta()
# # print(theta)
# # dddt = model.get_dddt()
# # print(dddt)
# pv = model.get_pv()
# print(f'pv:{pv}')
# # print(model.get_greeks().values())
#
# # ---------put--------
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,
#     'payoff': 2,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'base_quantity': 10,
#     'barrier': 95,
#     'ki_barrier': 110,
#     'ki_strike': 102,
#     'option_type': OptionType.put,
# }
# model = LinearAccFusingKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# ----------------LinearAccFusingPlusKI-------------
# ---------call--------
paras = {
    'val_date': 33.5,
    # 'obs_date': 1,
    'end_date': 35,
    'spot': 2450,
    'vol': 0.19,
    'r': 0.03,
    'q': 0.03,
    'strike': 2400,
    # 'barrier': 2578,
    'payoff': 89,
    'base_quantity': 1,
    'ki_barrier': 2400,
    'ki_strike': 2480,
    'leverage': 1,
    'final_position_quantity': 100,
    'option_type': OptionType.call,
    # 'obs_price_list': [3185]
}
model = FixedAccKI(**paras)
delta = model.get_delta()
print(f'delta:{delta}')
dddt = model.get_dddt()
print(f'dddt:{dddt}')
expdddt = model.expiry_dddt()
print(f'expdddt:{expdddt}')
pv = model.get_pv()
print(pv)
# print(model.get_greeks().values())
#
# # ---------put--------
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,
#     'payoff': 2,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'base_quantity': 10,
#     'barrier': 95,
#     'ki_barrier': 110,
#     'ki_strike': 102,
#     'option_type': OptionType.put,
#     'obs_price_list': None,
# }
# model = LinearAccFusingPlusKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# # ----------------LinearAccKI-------------
# # ---------call--------
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 95,  # 执行价格
#     'barrier': 105,
#     'base_quantity': 10,  # 每日数量
#     'ki_barrier': 90,  # 敲入边界
#     'ki_strike': 98,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'option_type': OptionType.call,  # 期权类型
# }
# model = LinearAccKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# paras = {
#     'val_date': 1,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,  # 执行价格
#     'barrier': 95,
#     'base_quantity': 10,  # 每日数量
#     'ki_barrier': 110,  # 敲入边界
#     'ki_strike': 102,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'option_type': OptionType.put,  # 期权类型
# }
# model = LinearAccKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# # ----------------FixedAccFusing-------------
# # ---------call--------
# paras = {
#     'val_date': 1,
#     'obs_date': 6,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.01,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 95,
#     'barrier': 105,
#     'payoff': 1,
#     'rebate': 2,
#     'base_quantity': 10,
#     # 'ki_barrier': 90,
#     # 'ki_strike': 98,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'option_type': OptionType.call,
#     'acc_type': AccType.ACC,
#     # 'acc_type': AccType.KI_ACC,
# }
# model = FixedAccFusingKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
# # ---------put--------
# paras = {
#     'val_date': 1,
#     # 'obs_date': 6,
#     'end_date': 20,
#     'spot': 100,
#     'vol': 0.14,
#     'r': 0.03,
#     'q': 0.03,
#     'strike': 105,
#     'payoff': 1,
#     'rebate': 2,
#     'leverage': 2,
#     'final_position_quantity': 200,
#     'base_quantity': 10,
#     'barrier': 95,
#     # 'ki_barrier': 110,
#     # 'ki_strike': 102,
#     'option_type': OptionType.put,
#     'obs_price_list': None,
#     'acc_type': AccType.ACC,
#     # 'acc_type': AccType.KI_ACC,
# }
# model = FixedAccFusingKI(**paras)
# pv = model.get_pv()
# print(pv)
# print(model.get_greeks().values())
#
#
# # --------------------凤凰雪球----------------------------
# from ht_option_pricer.snowball.normal_snowball import Snowball
#
# # call
# ko_obs_dates = np.array([5, 10, 15, 20, 25, 30, 35, 40])
# obs_num = len(ko_obs_dates)
#
# s0 = 9383
# spot = s0
# ko_barrier = s0
# ki_barrier = s0 * 0.95
#
# ko_coupon = 0.2
# phoenix_coupon = 0.01 / 8
# phoenix_barrier = s0 * 0.95
#
# year_base = 245
#
# paras = {
#     'val_date': 0,
#     'end_date': 40,
#     'notional': s0 * 1000,
#     'spot': spot,
#     's0': s0,
#     'ko_barriers': ko_barrier * np.ones(obs_num),
#     'ko_obs_dates': ko_obs_dates,
#     'vol': 0.22,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0,
#     'ko_coupons': ko_coupon * ko_obs_dates / year_base,
#     'no_ko_coupon': 0.0,
#     'fixed_swap_coupons': np.zeros(obs_num),
#     'ki_flag': False,
#     'ki_barrier': ki_barrier,
#     'strike': s0,
#     'floor_rate': 0.95,
#     'enhanced_strike': s0,
#     'enhanced_multiplier': 1,
#     'phoenix_coupons': phoenix_coupon * np.ones(obs_num),
#     'phoenix_barriers': phoenix_barrier * np.ones(obs_num),
#     'option_type': OptionType.call,
#     'ki_multiplier': 1.0,
#     'year_base': year_base,
#     's_steps': 4000,
#     'prefix_ko': False,
#     'prefix_ki': False,
#     'is_ko_frac': True,
# }
# model = Snowball(**paras)
# pv = model.get_pv()
# print(pv, list(model.get_greeks().values()))
#
# # put
# ko_obs_dates = np.array([5, 10, 15, 20, 25, 30, 35, 40])
# obs_num = len(ko_obs_dates)
# s0 = 9383
# spot = s0
# ko_barrier = s0
# ki_barrier = s0 * 1.05
#
# ko_coupon = 0.2
# phoenix_coupon = 0.01 / 8
# phoenix_barrier = s0 * 1.05
#
# year_base = 245
#
# paras = {
#     'val_date': 0,
#     'end_date': 40,
#     'notional': s0 * 1000,
#     'spot': spot,
#     's0': s0,
#     'ko_barriers': ko_barrier * np.ones(obs_num),
#     'ko_obs_dates': ko_obs_dates,
#     'vol': 0.22,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0,
#     'ko_coupons': ko_coupon * ko_obs_dates / year_base,
#     'no_ko_coupon': 0.0,
#     'fixed_swap_coupons': np.zeros(obs_num),
#     'ki_flag': False,
#     'ki_barrier': ki_barrier,
#     'strike': s0,
#     'enhanced_strike': s0,
#     'enhanced_multiplier': 1,
#     'floor_rate': 0.95,
#     'phoenix_coupons': phoenix_coupon * np.ones(obs_num),
#     'phoenix_barriers': phoenix_barrier * np.ones(obs_num),
#     'option_type': OptionType.put,
#     'ki_multiplier': 1.0,
#     'year_base': year_base,
#     's_steps': 4000,
#     'prefix_ko': False,
#     'prefix_ki': False,
#     'is_ko_frac': True,
# }
# model = Snowball(**paras)
# pv = model.get_pv()
# print(pv, list(model.get_greeks().values()))
#
#
# # **END 20241121
#
# from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
#
# obs_date = np.array([5, 10, 15, 20, 25, 30, 35, 40])
# year_base = 245
# input_paras1 = {
#     'val_date': 0, 'end_date': 40, 'notional': 16125000.0, 'spot': 3225.0, 's0': 3225.0,
#     'ko_barriers': np.array([3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25]),
#     'ko_obs_dates': np.array([5, 10, 15, 20, 25, 30, 35, 40]), 'vol': 0.18, 'r': 0.03, 'q': 0.03, 'margin_rate': 0.1,
#     'ko_coupons': 0.15 * obs_date / year_base,
#     'no_ko_coupon': 0.15 * obs_date[-1] / year_base, 'fixed_swap_coupons': np.array([0, 0, 0, 0, 0, 0, 0, 0]),
#     'ki_flag': False,
#     'ki_barrier': 2967.0, 'floor_rate': 0.84, 'strike': 3225.0, 'enhanced_strike': 3257.25, 'enhanced_multiplier': 0.5,
#     'phoenix_coupons': np.array([0, 0, 0, 0, 0, 0, 0, 0]), 'phoenix_barriers': np.array([0, 0, 0, 0, 0, 0, 0, 0]),
#     'option_type': 1, 'obs_price_list': None, 'ki_multiplier': 1, 'year_base': 245, 's_steps': 800,
#     'time_steps_per_day': 1,
#     'cal_vega': True, 'cal_rho': True, 'cal_phi': True, 'prefix_ko': False, 'prefix_ki': False
# }
#
# input_paras2 = {
#     'val_date': 0, 'end_date': 40, 'notional': 16125000.0, 'spot': 3225.0, 's0': 3225.0,
#     'ko_barriers': np.array([3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25, 3257.25]),
#     'ko_obs_dates': np.array([5, 10, 15, 20, 25, 30, 35, 40]),
#     'vol': 0.18, 'r': 0.03, 'q': 0.03, 'margin_rate': 0.1,
#     'ko_coupons': 0.15 * obs_date / year_base,
#     'no_ko_coupon': 0.15 * obs_date[-1] / year_base,
#     'fixed_swap_coupons': np.array([0, 0, 0, 0, 0, 0, 0, 0]),
#     'ki_flag': False, 'ki_barrier': 2967.0, 'floor_rate': 0.84, 'strike': 3225.0,
#     'enhanced_strike': 3257.25, 'enhanced_multiplier': 0.5, 'phoenix_coupons': np.array([0, 0, 0, 0, 0, 0, 0, 0]),
#     'phoenix_barriers': np.array([0, 0, 0, 0, 0, 0, 0, 0]), 'option_type': 1,
#     'obs_price_list': None, 'ki_multiplier': 2.0, 'year_base': 245, 's_steps': 800,
#     'time_steps_per_day': 1, 'cal_vega': True, 'cal_rho': True, 'cal_phi': True,
# }
#
# obs_num = 10
# s0 = 3550
# input_paras3 = {
#     'val_date': 3,
#     'end_date': 50,
#     'notional': 17750000.0,
#     'spot': 3300,
#     's0': 3550,
#     'ko_barriers': np.array([3621] * obs_num),
#     'ko_obs_dates': np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50]),
#     'vol': 0.23,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0.1,
#     'ko_coupons': np.array([10 / s0] * obs_num),
#     'no_ko_coupon': 0,
#     'fixed_swap_coupons': np.zeros(obs_num),
#     'ki_flag': False,
#     'ki_barrier': 3337,
#     'strike': 3550,
#     'enhanced_strike': 3621,
#     'enhanced_multiplier': 1,
#     'phoenix_coupons': np.array([20 / 10 / s0] * obs_num),
#     'phoenix_barriers': np.array([3337] * obs_num),
#     'option_type': 1,
#     'obs_price_list': None,
#     'ki_multiplier': 2.0,
#     'is_ki_frac': True,
#     'year_base': 260,
#     's_steps': 800,
#     'time_steps_per_day': 1, 'cal_vega': True, 'cal_rho': True, 'cal_phi': True,
# }
#
# model1 = DiscountedSnowball(**input_paras3)
# model1.get_pv(3200)
# spot_array = np.array([3480.784, 3402.856, 3324.928, 3247.0, 3169.072, 3091.144, 3013.216])
# pv = [model1.get_pv(s) for s in spot_array]
# print('delta', '\n', model1.get_delta(3225))
# print('spot', '\t', '\t', '\t', '\t', 'pv')
# for s in spot_array:
#     print(s, '\t', -model1.get_pv(s))
#     # print(-model1.get_pv(s))
#
# # ------------------------------折价建仓凤凰plus------------------------------
# from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
#
# print('\n', '--------折价建仓凤凰，正向')
#
# tradingDaysPerPeriod = 5            # 观察频率
# obs_num = 8                         # 总期数
# obs_year_base = 245                 # 年化天数
#
# val_date = 0                        # 估值日
# s0 = 3500                           # 标的入场价格
# s = 3500                            # 标的当前价格
# notional = 3e7
#
# # 敲出价格序列
# KO_barriers = np.array([3605.0, 3605.0, 3570.0, 3570.0, 3535.0, 3535.0, 3500.0, 3500.0])
# # 敲出观察日
# KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(1, obs_num + 1)])
# end_date = KO_obs_dates[-1]
#
# # 敲出票息序列
# coupon_list = np.array([0.18, 0.18, 0.18, 0.18, 0.1, 0.1, 0.1, 0.1])
# # 敲出票息序列（转化为绝对票息）
# KOCoupons = np.array([coupon * day / obs_year_base for coupon, day in zip(coupon_list, KO_obs_dates)])
# NoKOCoupon = 0          # 未敲出票息
#
# ki_flag = False
# KI_barrier = 3325                   # 敲入价格
# ki_multiplier = 2                   # 敲入乘数
# strike = 3395                     # 执行价
#
# enhanced_strike = 3500              # 增强执行价
# enhanced_multiplier = 0.5           # 增强乘数
#
# vol = 0.2
# r = 0.03
# q = 0.03
#
# option_type = OptionType.call
#
# FixedSwapCoupons = np.zeros(len(KO_obs_dates))  # 互换的固定年化利息
# marginRate = 0
#
# phoenix_coupons = [0.002, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001]  # 转化为每期绝对票息
# phoenix_barriers = np.array([3365, 3364, 3363, 3362, 3361, 3360, 3359, 3358])
# # phoenix_coupons = np.zeros(len(KO_obs_dates))   # 转化为每期绝对票息
# # phoenix_barriers = np.zeros(len(KO_obs_dates))
#
# # obs_price_list = np.array([3500, 3675.0, 3325.0])
# obs_price_list = None
#
# model = DiscountedSnowball(
#     val_date=val_date,
#     end_date=end_date,
#     notional=notional,
#     spot=s,
#     s0=s0,
#     ko_barriers=KO_barriers,
#     ko_obs_dates=KO_obs_dates,
#     vol=vol,
#     r=r,
#     q=q,
#     margin_rate=marginRate,
#     ko_coupons=KOCoupons,
#     no_ko_coupon=NoKOCoupon,
#     fixed_swap_coupons=FixedSwapCoupons,
#     ki_flag=ki_flag,
#     ki_barrier=KI_barrier,
#     ki_multiplier=ki_multiplier,
#     strike=strike,
#     year_base=obs_year_base,
#     enhanced_strike=enhanced_strike,
#     enhanced_multiplier=enhanced_multiplier,
#     option_type=option_type,
#     phoenix_coupons=phoenix_coupons,
#     phoenix_barriers=phoenix_barriers,
#     is_ki_frac=True,  # 是否按照比例进行折价建仓
#     obs_price_list=obs_price_list,  # 已观察价格序列，默认为None
# )
# print('PV', model.get_pv())
# # print(model.get_delta())
# print('DELTA', model.get_delta_gamma()[0])
# print('GAMMA', model.get_delta_gamma()[1])
# print('VEGA', model.get_vega())
# print('THETA', model.get_theta())
# print('RHO', model.get_rho())
# # print('PHI', model.get_phi())
# # print('DDDT', model.get_dddt())
#
#
# print('\n', '--------折价建仓凤凰plus 反向')
#
# tradingDaysPerPeriod = 5            # 观察频率
# obs_num = 8                         # 总期数
# obs_year_base = 245                 # 年化天数
#
# val_date = 0                       # 估值日
# s0 = 3500                           # 标的入场价格
# s = 3500                            # 标的当前价格
#
# # 敲出价格序列
# KO_barriers = np.array([3395.0, 3395.0, 3430.0, 3430.0, 3465.0, 3465.0, 3500.0, 3500.0])
# # 敲出观察日
# KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(1, obs_num + 1)])
# end_date = KO_obs_dates[-1]
#
# # 敲出票息序列
# coupon_list = np.array([0.18, 0.18, 0.18, 0.18, 0.1, 0.1, 0.1, 0.1])
# # 敲出票息序列（转化为绝对票息）
# KOCoupons = np.array([coupon * day / obs_year_base for coupon, day in zip(coupon_list, KO_obs_dates)])
# NoKOCoupon = 0          # 未敲出票息
#
# ki_flag = False
# KI_barrier = 3675                   # 敲入价格
# ki_multiplier = 2                   # 敲入乘数
# strike = 3605                     # 执行价
#
# enhanced_strike = 3500              # 增强执行价
# enhanced_multiplier = 0.5           # 增强乘数
#
# notional = 3e7
#
# vol = 0.2
# r = 0.03
# q = 0.03
#
# option_type = OptionType.put
#
# FixedSwapCoupons = np.zeros(len(KO_obs_dates))  # 互换的固定年化利息
# marginRate = 0
# #
# # phoenix_coupons = np.array([60, 60, 60, 60, 20, 20, 20, 20]) / s0 / 8       # 转化为每期绝对票息
# # phoenix_barriers = np.ones(len(KO_obs_dates)) * s0 * 1.04
#
# phoenix_coupons = [0.002, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001]  # 转化为每期绝对票息
# phoenix_barriers = np.array([3645, 3644, 3643, 3642, 3641, 3640, 3639, 3638])
#
# # obs_price_list = np.array([3500, 3675.0, 3325.0, 3500, 3500, 3500, 3500])
# obs_price_list = None
#
# model = DiscountedSnowball(
#     val_date=val_date,
#     end_date=end_date,
#     notional=notional,
#     spot=s,
#     s0=s0,
#     ko_barriers=KO_barriers,
#     ko_obs_dates=KO_obs_dates,
#     vol=vol,
#     r=r,
#     q=q,
#     margin_rate=marginRate,
#     ko_coupons=KOCoupons,
#     no_ko_coupon=NoKOCoupon,
#     fixed_swap_coupons=FixedSwapCoupons,
#     ki_flag=ki_flag,
#     ki_barrier=KI_barrier,
#     ki_multiplier=ki_multiplier,
#     strike=strike,
#     year_base=obs_year_base,
#     enhanced_strike=enhanced_strike,
#     enhanced_multiplier=enhanced_multiplier,
#     option_type=option_type,
#     phoenix_coupons=phoenix_coupons,
#     phoenix_barriers=phoenix_barriers,
#     is_ki_frac=True,                        # 是否按照比例进行折价建仓
#     obs_price_list=obs_price_list,          # 已观察价格序列，默认为None
# )
# print('PV', model.get_pv())
# # print(model.get_delta())
# print('DELTA', model.get_delta_gamma()[0])
# print('GAMMA', model.get_delta_gamma()[1])
# print('VEGA', model.get_vega())
# print('THETA', model.get_theta())
# print('RHO', model.get_rho())
# print('PHI', model.get_phi())
# print('DDDT', model.get_dddt())
#
#
# # ------------------------------凤凰雪球plus------------------------------
# from ht_option_pricer.snowball.normal_snowball import Snowball
#
# print('\n', '--------凤凰雪球plus，正向')
#
# tradingDaysPerPeriod = 5            # 观察频率
# obs_num = 8                         # 总期数
# obs_year_base = 245                 # 年化天数
#
# val_date = 4                       # 估值日
# s0 = 3500                           # 标的入场价格
# s = 3500                            # 标的当前价格
# notional = 3e7
#
# # 敲出价格序列
# KO_barriers = np.array([3605.0, 3605.0, 3570.0, 3570.0, 3535.0, 3535.0, 3500.0, 3500.0])
# # 敲出观察日
# KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(1, obs_num + 1)])
# end_date = KO_obs_dates[-1]
#
# # 敲出票息序列
# coupon_list = np.array([0.18, 0.18, 0.18, 0.18, 0.1, 0.1, 0.1, 0.1])
# # 敲出票息序列（转化为绝对票息）
# KOCoupons = np.array([coupon * day / obs_year_base for coupon, day in zip(coupon_list, KO_obs_dates)])
# NoKOCoupon = 0          # 未敲出票息
#
# ki_flag = False
# KI_barrier = 3325                   # 敲入价格
# ki_multiplier = 2                   # 敲入乘数
# strike = 3395                     # 执行价
# floor_rate = 0.9
#
# enhanced_strike = 3500              # 增强执行价
# enhanced_multiplier = 0.5           # 增强乘数
#
# vol = 0.2
# r = 0.03
# q = 0.03
#
# option_type = OptionType.call
#
# FixedSwapCoupons = np.zeros(len(KO_obs_dates))  # 互换的固定年化利息
# marginRate = 0.
#
# phoenix_coupons = [0.002, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001]  # 转化为每期绝对票息
# phoenix_barriers = np.array([3365, 3364, 3363, 3362, 3361, 3360, 3359, 3358])
# # phoenix_coupons = np.zeros(len(KO_obs_dates))   # 转化为每期绝对票息
# # phoenix_barriers = np.zeros(len(KO_obs_dates))
#
# # obs_price_list = np.array([3500, 3675.0, 3325.0])
# obs_price_list = None
#
# obs_date = np.array([5, 10, 15, 20, 25, 30, 35, 40])
# ko_coupons = np.array([0.00408163, 0.00816327, 0.0122449, 0.01632653, 0.02040816, 0.0244898, 0.02857143, 0.03265306])
# a = 0.05 * obs_date / 245
# ko_barriers = np.array([3535] * len(obs_date))
# obs_dates_barriers = np.arange(0, 40, 1)
#
# para_dict = {
#     'val_date': 16,
#     'end_date': 40,
#     'notional': 14000000.0,
#     'spot': 3083.0,
#     's0': 3500.0,
#     'ko_barriers': np.array([3535., 3535., 3535., 3535., 3535., 3535., 3535., 3535.]),
#     'ko_obs_dates': np.array([5, 10, 15, 20, 25, 30, 35, 40]),
#     'vol': 0.18,
#     'r': 0.03,
#     'q': 0.03,
#     'margin_rate': 0.1,
#     'ko_coupons': ko_coupons,
#     'no_ko_coupon': 0.03265306122448979,
#     'fixed_swap_coupons': np.zeros(len(ko_coupons)),
#     'ki_flag': True,
#     'ki_barrier': 3325.0,
#     'floor_rate': 0.9,
#     'strike': 3500.0,
#     'enhanced_strike': 3535.0,
#     'enhanced_multiplier': 0.5,
#     'phoenix_coupons': np.zeros(len(ko_coupons)),
#     'phoenix_barriers': np.zeros(len(ko_coupons)),
#     'option_type': 1,
#     'obs_price_list': np.array([3288., 3307., 3109.]),
#     'ki_multiplier': 2.0,
#     'year_base': 245,
#     's_steps': 800,
#     'time_steps_per_day': 1,
#     'cal_vega': True,
#     'cal_rho': True,
#     'cal_phi': True,
#     'prefix_ko': False,
#     'prefix_ki': False,
# }
# model1 = Snowball(**para_dict)
# model1.get_delta()
# print(model1.get_pv())
# print()
#
# model = Snowball(
#     val_date=val_date,
#     end_date=end_date,
#     notional=notional,
#     spot=s,
#     s0=s0,
#     ko_barriers=KO_barriers,
#     ko_obs_dates=KO_obs_dates,
#     vol=vol,
#     r=r,
#     q=q,
#     margin_rate=marginRate,
#     ko_coupons=KOCoupons,
#     no_ko_coupon=NoKOCoupon,
#     fixed_swap_coupons=FixedSwapCoupons,
#     ki_flag=ki_flag,
#     ki_barrier=KI_barrier,
#     ki_multiplier=ki_multiplier,
#     floor_rate=floor_rate,
#     strike=strike,
#     year_base=obs_year_base,
#     enhanced_strike=enhanced_strike,
#     enhanced_multiplier=enhanced_multiplier,
#     option_type=option_type,
#     phoenix_coupons=phoenix_coupons,
#     phoenix_barriers=phoenix_barriers,
#     obs_price_list=obs_price_list,  # 已观察价格序列，默认为None
#     prefix_ki=False,
#     prefix_ko=False
# )
# print('PV', model.get_pv())
# # print(model.get_delta())
# print('DELTA', model.get_delta_gamma()[0])
# print('GAMMA', model.get_delta_gamma()[1])
# print('VEGA', model.get_vega())
# print('THETA', model.get_theta())
# print('RHO', model.get_rho())
# # print('PHI', model.get_phi())
# # print('DDDT', model.get_dddt())
#
#
#
#
