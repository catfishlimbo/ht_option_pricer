import numpy as np
from ht_option_pricer.Airbag.base_double_barriers import BaseDoubleBarriersPricer
from ht_option_pricer.Airbag.mc_double_barriers import MCDoubleBarriersPricer
from ht_option_pricer.protos.protos import OptionType


def compare_pricers():
    base_params = {
        'option_type': OptionType.call,
        'val_date': 0,
        'obs_start_date': 0,
        'vol': 0.15,
        'r': 0.03,
        'q': 0.03,
        'strike': 2649,
        'ki_barrier': 2549,
        'ko_barrier': 2900,
        'ki_strike': 2649,
        'ki_participation': 1.0,
        'ko_participation': 1.0,
        'quantity': 1.0,
        'year_base': 245,
        'cal_vega': True,
        'cal_rho': True,
        'cal_phi': True,
    }
    
    spot_list = [2550, 2580, 2600, 2650, 2700, 2750, 2800]
    remaining_days_list = [40, 20, 1]
    
    greek_names = ['delta', 'gamma', 'vega', 'theta', 'rho', 'phi']
    
    # 存储所有结果
    results = []
    
    for spot in spot_list:
        for remaining_days in remaining_days_list:
            # 计算名义本金
            notional = spot * base_params['quantity']
            
            # FDM 参数
            fdm_params = base_params.copy()
            fdm_params.update({
                'spot': spot,
                'end_date': remaining_days,
                's_steps': 4000,
                'time_steps_per_day': 1,
            })
            
            # MC 参数
            mc_params = base_params.copy()
            mc_params.update({
                'spot': spot,
                'end_date': remaining_days,
                'n_paths': 200000,
                'seed': 123456,
            })
            
            # 创建定价器
            fdm_pricer = BaseDoubleBarriersPricer(**fdm_params)
            mc_pricer = MCDoubleBarriersPricer(**mc_params)
            
            # 获取 PV 和 Greeks
            fdm_pv = fdm_pricer.get_pv()
            fdm_greeks = fdm_pricer.get_greeks()
            
            mc_pv = mc_pricer.get_pv()
            mc_greeks = mc_pricer.get_greeks()
            
            # 计算差异
            pv_diff = fdm_pv - mc_pv
            pv_diff_over_notional = pv_diff / notional if notional != 0 else float('inf')
            
            greek_diffs = {name: fdm_greeks[name] - mc_greeks[name] for name in greek_names}
            
            # 存储结果
            results.append({
                'spot': spot,
                'remaining_days': remaining_days,
                'notional': notional,
                'fdm_pv': fdm_pv,
                'fdm_greeks': fdm_greeks,
                'mc_pv': mc_pv,
                'mc_greeks': mc_greeks,
                'pv_diff': pv_diff,
                'pv_diff_over_notional': pv_diff_over_notional,
                'greek_diffs': greek_diffs,
            })
    
    print("=" * 160)
    print("FDM vs MC 双障碍期权定价对比")
    print("=" * 160)
    print(f"基础参数设置：")
    print(f"  期权类型: {'看涨' if base_params['option_type'] == OptionType.call else '看跌'}")
    print(f"  执行价格: {base_params['strike']}")
    print(f"  敲入障碍: {base_params['ki_barrier']}")
    print(f"  敲出障碍: {base_params['ko_barrier']}")
    print(f"  波动率: {base_params['vol']:.2%}")
    print(f"  无风险利率: {base_params['r']:.2%}")
    print(f"  股息率: {base_params['q']:.2%}")
    print("-" * 160)
    
    # 第一部分：FDM 定价结果
    print("【第一部分：FDM 定价结果】")
    print("-" * 160)
    header = f"{'标的价格':>10} {'剩余天数':>10} {'名义本金':>12} {'PV':>12}"
    for name in greek_names:
        header += f" {name:>12}"
    print(header)
    print("-" * 160)
    
    for res in results:
        line = f"{res['spot']:>10} {res['remaining_days']:>10} {res['notional']:>12.2f} {res['fdm_pv']:>12.6f}"
        for name in greek_names:
            line += f" {res['fdm_greeks'][name]:>12.6f}"
        print(line)
    
    print("\n【第二部分：MC 定价结果】")
    print("-" * 160)
    header = f"{'标的价格':>10} {'剩余天数':>10} {'名义本金':>12} {'PV':>12}"
    for name in greek_names:
        header += f" {name:>12}"
    print(header)
    print("-" * 160)
    
    for res in results:
        line = f"{res['spot']:>10} {res['remaining_days']:>10} {res['notional']:>12.2f} {res['mc_pv']:>12.6f}"
        for name in greek_names:
            line += f" {res['mc_greeks'][name]:>12.6f}"
        print(line)
    
    print("\n【第三部分：FDM vs MC 差异】")
    print("-" * 160)
    header = f"{'标的价格':>10} {'剩余天数':>10} {'名义本金':>12} {'PV差值':>12} {'PV差值/名义本金':>18}"
    for name in greek_names:
        header += f" {f'{name}差值':>12}"
    print(header)
    print("-" * 160)
    
    for res in results:
        line = f"{res['spot']:>10} {res['remaining_days']:>10} {res['notional']:>12.2f} {res['pv_diff']:>12.6f} {res['pv_diff_over_notional']:>18.6f}"
        for name in greek_names:
            line += f" {res['greek_diffs'][name]:>12.6f}"
        print(line)
    
    print("=" * 160)


if __name__ == '__main__':
    compare_pricers()