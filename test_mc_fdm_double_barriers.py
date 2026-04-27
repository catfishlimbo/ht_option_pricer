import sys
import os
import time
import numpy as np

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ht_option_pricer.protos.protos import OptionType
from ht_option_pricer.Airbag.base_double_barriers import BaseDoubleBarriersPricer
from ht_option_pricer.Airbag.base_mc_double_barriers import BaseMCDoubleBarriers


# 配置区域 - 可根据需要修改以下参数
CONFIG = {
    # MC 随机数生成方式
    'use_sobol': True,      # 是否使用 Sobol 准随机数（True= Sobol, False= 伪随机数）
    'mc_n_paths': 200000,    # MC 模拟路径数（默认：500K）
    'n_instances': 1,        # Sobol 生成实例数（仅当 use_sobol=True 时有效）
    
    # FDM 网格参数
    'fdm_s_steps': 2000,     # FDM 价格网格步数
    'fdm_time_steps_per_day': 1,  # 每日时间步数
    
    # 测试参数
    'n_cases': 30,           # 测试案例数量（默认：30个，15个Call + 15个Put）
    'random_seed': None,     # 随机数种子（None= 不固定）
}

def generate_test_cases(seed=None):
    rng = np.random.default_rng(seed)
    cases = []

    for i in range(30):
        is_call = (i < 15)
        has_cap = (i % 2 == 0)

        spot = round(rng.uniform(2800, 3200), 2)
        vol  = rng.uniform(0.15, 0.40)
        r    = rng.uniform(0.01, 0.05)
        q    = rng.uniform(0.00, 0.03)

        strike = round(spot * rng.uniform(0.95, 1.05), 2)

        n_days = int(rng.integers(20, 151))
        val_date = 20260403
        end_date = val_date + n_days
        obs_date = val_date

        quantity = round(rng.uniform(20, 200), 1)

        if is_call:
            ki_barrier  = round(spot * rng.uniform(0.75, 0.92), 2)
            ko_barrier  = round(spot * rng.uniform(1.05, 1.20), 2)
            ki_strike   = round(ki_barrier * rng.uniform(0.95, 1.05), 2)
            cap_price   = round(spot * rng.uniform(1.15, 1.35), 2) if has_cap else None
        else:
            ki_barrier  = round(spot * rng.uniform(1.08, 1.25), 2)
            ko_barrier  = round(spot * rng.uniform(0.80, 0.95), 2)
            ki_strike   = round(ki_barrier * rng.uniform(0.95, 1.05), 2)
            cap_price   = round(spot * rng.uniform(0.65, 0.85), 2) if has_cap else None

        ki_participation = round(rng.uniform(0.8, 1.2), 2)
        ko_participation = round(rng.uniform(0.8, 1.2), 2)

        cases.append({
            'id': i + 1,
            'option_type': OptionType.call if is_call else OptionType.put,
            'type_str': 'Call' if is_call else 'Put',
            'has_cap': has_cap,
            'val_date': val_date,
            'obs_start_date': obs_date,
            'end_date': end_date,
            'spot': spot,
            'vol': round(vol, 4),
            'r': round(r, 4),
            'q': round(q, 4),
            'strike': strike,
            'ki_barrier': ki_barrier,
            'ko_barrier': ko_barrier,
            'ki_strike': ki_strike,
            'ki_participation': ki_participation,
            'ko_participation': ko_participation,
            'cap_price': cap_price,
            'quantity': quantity,
        })

    return cases

def run_single_case(case, config):
    common_kwargs = dict(
        val_date         = case['val_date'],
        obs_start_date   = case['obs_start_date'],
        end_date         = case['end_date'],
        spot             = case['spot'],
        vol              = case['vol'],
        r                = case['r'],
        q                = case['q'],
        strike           = case['strike'],
        ki_barrier       = case['ki_barrier'],
        ko_barrier       = case['ko_barrier'],
        ki_strike        = case['ki_strike'],
        ki_participation = case['ki_participation'],
        ko_participation = case['ko_participation'],
        cap_price        = case['cap_price'],
        option_type      = case['option_type'],
        quantity         = case['quantity'],
        year_base        = 245,
        cal_vega         = True,
        cal_rho          = True,
        cal_phi          = True,
    )

    # ---- FDM 定价 ----
    t0 = time.time()
    fdm = BaseDoubleBarriersPricer(
        **common_kwargs,
        s_steps=config['fdm_s_steps'],
        time_steps_per_day=config['fdm_time_steps_per_day'],
    )
    fdm_time = time.time() - t0

    fdm_pv    = fdm.get_pv()
    fdm_delta = fdm.get_delta()
    fdm_gamma = fdm.get_gamma()
    fdm_vega  = fdm.get_vega()
    fdm_rho   = fdm.get_rho()
    fdm_theta = fdm.get_theta()
    fdm_dddt  = fdm.get_dddt()
    fdm_dddv  = fdm.get_dddv()
    fdm_dddq  = fdm.get_dddq()

    t0 = time.time()
    mc = BaseMCDoubleBarriers(
        **common_kwargs,
        n_paths=config['mc_n_paths'],
        use_antithetic=True,
        seed=42,
        use_sobol=config['use_sobol'],
        n_instances=config['n_instances'],
    )
    mc_time = time.time() - t0

    mc_pv, mc_std = mc.get_pv_with_std()
    mc_delta = mc.get_delta()
    mc_gamma = mc.get_gamma()
    mc_vega  = mc.get_vega()
    mc_rho   = mc.get_rho()
    mc_theta = mc.get_theta()
    mc_dddt  = mc.get_dddt()
    mc_dddv  = mc.get_dddv()
    mc_dddq  = mc.get_dddq()

    def signed_diff(fdm_val, mc_val):
        return fdm_val - mc_val

    def abs_diff(fdm_val, mc_val):
        return abs(fdm_val - mc_val)

    def rel_err(fdm_val, mc_val):
        return abs(fdm_val - mc_val) / max(abs(mc_val), 1e-8) * 100

    def notional_ratio(abs_diff, spot, quantity):
        notional = spot * quantity
        return abs_diff / notional * 100 if notional > 0 else float('inf')

    return {
        'id': case['id'],
        'type_str': case['type_str'],
        'has_cap': case['has_cap'],
        'spot': case['spot'],
        'vol': case['vol'],
        'n_days': case['end_date'] - case['val_date'],
        'quantity': case['quantity'],
        'notional': case['spot'] * case['quantity'],
        'fdm_pv': fdm_pv,
        'mc_pv': mc_pv,
        'mc_std': mc_std,
        'pv_diff': signed_diff(fdm_pv, mc_pv),
        'pv_abs_err': abs_diff(fdm_pv, mc_pv),
        'pv_rel_err': rel_err(fdm_pv, mc_pv),
        'pv_notional_ratio': notional_ratio(abs_diff(fdm_pv, mc_pv), case['spot'], case['quantity']),  # 万分之五精度
        # Delta
        'fdm_delta': fdm_delta,
        'mc_delta': mc_delta,
        'delta_diff': signed_diff(fdm_delta, mc_delta),
        'delta_abs_err': abs_diff(fdm_delta, mc_delta),
        'delta_rel_err': rel_err(fdm_delta, mc_delta),
        # Gamma
        'fdm_gamma': fdm_gamma,
        'mc_gamma': mc_gamma,
        'gamma_diff': signed_diff(fdm_gamma, mc_gamma),
        'gamma_abs_err': abs_diff(fdm_gamma, mc_gamma),
        'gamma_rel_err': rel_err(fdm_gamma, mc_gamma),
        # Vega
        'fdm_vega': fdm_vega,
        'mc_vega': mc_vega,
        'vega_diff': signed_diff(fdm_vega, mc_vega),
        'vega_abs_err': abs_diff(fdm_vega, mc_vega),
        'vega_rel_err': rel_err(fdm_vega, mc_vega),
        # Rho
        'fdm_rho': fdm_rho,
        'mc_rho': mc_rho,
        'rho_diff': signed_diff(fdm_rho, mc_rho),
        'rho_abs_err': abs_diff(fdm_rho, mc_rho),
        'rho_rel_err': rel_err(fdm_rho, mc_rho),
        # Theta
        'fdm_theta': fdm_theta,
        'mc_theta': mc_theta,
        'theta_diff': signed_diff(fdm_theta, mc_theta),
        'theta_abs_err': abs_diff(fdm_theta, mc_theta),
        'theta_rel_err': rel_err(fdm_theta, mc_theta),
        # DDDt
        'fdm_dddt': fdm_dddt,
        'mc_dddt': mc_dddt,
        'dddt_diff': signed_diff(fdm_dddt, mc_dddt),
        'dddt_abs_err': abs_diff(fdm_dddt, mc_dddt),
        'dddt_rel_err': rel_err(fdm_dddt, mc_dddt),
        # DDDv
        'fdm_dddv': fdm_dddv,
        'mc_dddv': mc_dddv,
        'dddv_diff': signed_diff(fdm_dddv, mc_dddv),
        'dddv_abs_err': abs_diff(fdm_dddv, mc_dddv),
        'dddv_rel_err': rel_err(fdm_dddv, mc_dddv),
        # DDDq
        'fdm_dddq': fdm_dddq,
        'mc_dddq': mc_dddq,
        'dddq_diff': signed_diff(fdm_dddq, mc_dddq),
        'dddq_abs_err': abs_diff(fdm_dddq, mc_dddq),
        'dddq_rel_err': rel_err(fdm_dddq, mc_dddq),
        # 计时
        'fdm_time': fdm_time,
        'mc_time': mc_time,
        'use_sobol': config['use_sobol'],  # 记录是否使用 Sobol
        'mc_n_paths': config['mc_n_paths'],  # 记录路径数
    }


def print_summary(results):
    """打印对比结果汇总表"""
    SEP = '─' * 130

    print('\n' + '═' * 130)
    print('  双障碍期权 FDM vs MC 定价对比测试结果')
    print('═' * 130)

    sobol_str = 'Sobol 准随机数' if results[0]['use_sobol'] else '伪随机数'
    print(f'\n【测试配置】')
    print(f'  MC 方法: {sobol_str}')
    print(f'  MC 路径数: {results[0]["mc_n_paths"]:,}')
    print(f'  FDM 网格步数: {CONFIG["fdm_s_steps"]:,}')

    # ---- 表1: PV 对比（万分之五精度标准）----
    print('\n【表1】PV 定价对比（万分之五精度标准：|FDM-MC| / 名义本金 ≤ 0.05%）')
    print(SEP)
    header = (f"{'ID':>3} {'类型':>6} {'封顶':>4} {'Spot':>7} {'Vol':>5} {'天数':>4} "
              f"{'名义本金':>10} {'FDM PV':>12} {'MC PV':>12} {'MC Std':>10} "
              f"{'差值':>10} {'名义占比':>11} {'相对误差':>9} {'评级':>5}")
    print(header)
    print(SEP)

    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        notional_ratio = r['pv_notional_ratio']
        rel = r['pv_rel_err']
        if notional_ratio < 0.05:
            grade = '[AAA]'
        elif notional_ratio < 0.1:
            grade = '[AA] '
        elif notional_ratio < 0.5:
            grade = '[A]  '
        else:
            grade = '[!]  '

        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} {r['spot']:>7.1f} "
              f"{r['vol']:>5.2f} {r['n_days']:>4d} "
              f"{r['notional']:>10.2f} {r['fdm_pv']:>12.2f} {r['mc_pv']:>12.2f} {r['mc_std']:>10.2f} "
              f"{r['pv_diff']:>+10.2f} {notional_ratio:>10.4f}% {rel:>8.2f}% {grade:>5}")
    print(SEP)

    print(f'\n注：名义本金 = 现价 × 交易数量，名义占比 = |FDM-MC| / 名义本金')
    print(f'  万分之五标准：名义占比 ≤ 0.05% (万分之五)')
    print(f'  相对误差 = |FDM-MC| / |MC| (传统指标，仅供参考)')

    # ---- 表2: 希腊字母对比 - Delta ----
    print('\n【表2】希腊字母对比 - Delta（差值 = FDM - MC，相对误差以 MC 为基准）')
    print(SEP)
    header2a = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                f"{'FDM Delta':>12} {'MC Delta':>12} {'差值(FDM-MC)':>14} {'相对误差':>9}")
    print(header2a)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_delta']:>12.4f} {r['mc_delta']:>12.4f} "
              f"{r['delta_diff']:>+14.4f} {r['delta_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表3】希腊字母对比 - Gamma（差值 = FDM - MC，相对误差以 MC 为基准）')
    print(SEP)
    header2b = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                f"{'FDM Gamma':>14} {'MC Gamma':>14} {'差值(FDM-MC)':>16} {'相对误差':>9}")
    print(header2b)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_gamma']:>14.6f} {r['mc_gamma']:>14.6f} "
              f"{r['gamma_diff']:>+16.6f} {r['gamma_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表4】希腊字母对比 - Vega（差值 = FDM - MC，相对误差以 MC 为基准）')
    print(SEP)
    header2c = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                f"{'FDM Vega':>12} {'MC Vega':>12} {'差值(FDM-MC)':>14} {'相对误差':>9}")
    print(header2c)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_vega']:>12.2f} {r['mc_vega']:>12.2f} "
              f"{r['vega_diff']:>+14.2f} {r['vega_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表5】希腊字母对比 - Rho（差值 = FDM - MC，相对误差以 MC 为基准）')
    print(SEP)
    header2d = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                f"{'FDM Rho':>12} {'MC Rho':>12} {'差值(FDM-MC)':>14} {'相对误差':>9}")
    print(header2d)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_rho']:>12.2f} {r['mc_rho']:>12.2f} "
              f"{r['rho_diff']:>+14.2f} {r['rho_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表6】希腊字母对比 - Theta（差值 = FDM - MC，相对误差以 MC 为基准）')
    print(SEP)
    header2e = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                f"{'FDM Theta':>12} {'MC Theta':>12} {'差值(FDM-MC)':>14} {'相对误差':>9}")
    print(header2e)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_theta']:>12.2f} {r['mc_theta']:>12.2f} "
              f"{r['theta_diff']:>+14.2f} {r['theta_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表7】希腊字母对比 - DDDt（Delta的时间衰减，差值 = FDM - MC）')
    print(SEP)
    header_dddt = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                   f"{'FDM DDDt':>14} {'MC DDDt':>14} {'差值(FDM-MC)':>16} {'相对误差':>9}")
    print(header_dddt)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_dddt']:>14.6f} {r['mc_dddt']:>14.6f} "
              f"{r['dddt_diff']:>+16.6f} {r['dddt_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表8】希腊字母对比 - DDDv（Delta对波动率敏感性，差值 = FDM - MC）')
    print(SEP)
    header_dddv = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                   f"{'FDM DDDv':>14} {'MC DDDv':>14} {'差值(FDM-MC)':>16} {'相对误差':>9}")
    print(header_dddv)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_dddv']:>14.6f} {r['mc_dddv']:>14.6f} "
              f"{r['dddv_diff']:>+16.6f} {r['dddv_rel_err']:>8.2f}%")
    print(SEP)

    print('\n【表9】希腊字母对比 - DDDq（Delta对股息率敏感性，差值 = FDM - MC）')
    print(SEP)
    header_dddq = (f"{'ID':>3} {'类型':>6} {'封顶':>4} "
                   f"{'FDM DDDq':>14} {'MC DDDq':>14} {'差值(FDM-MC)':>16} {'相对误差':>9}")
    print(header_dddq)
    print(SEP)
    for r in results:
        cap_str = '有' if r['has_cap'] else '无'
        print(f"{r['id']:>3} {r['type_str']:>6} {cap_str:>4} "
              f"{r['fdm_dddq']:>14.6f} {r['mc_dddq']:>14.6f} "
              f"{r['dddq_diff']:>+16.6f} {r['dddq_rel_err']:>8.2f}%")
    print(SEP)

    # ---- 表10: 计算耗时对比 ----
    print('\n【表10】计算耗时对比（秒）')
    print('─' * 60)
    header3 = f"{'ID':>3} {'类型':>6} {'FDM 耗时':>10} {'MC 耗时':>10} {'速度比(MC/FDM)':>14}"
    print(header3)
    print('─' * 60)
    for r in results:
        ratio = r['mc_time'] / max(r['fdm_time'], 1e-6)
        print(f"{r['id']:>3} {r['type_str']:>6} {r['fdm_time']:>10.3f} "
              f"{r['mc_time']:>10.3f} {ratio:>13.1f}x")
    print('─' * 60)

    # ---- 统计汇总（万分之五精度标准）----
    pv_notional_ratios = [r['pv_notional_ratio'] for r in results]
    pv_errors    = [r['pv_rel_err']    for r in results]
    delta_errs   = [r['delta_rel_err'] for r in results]
    gamma_errs   = [r['gamma_rel_err'] for r in results]
    vega_errs    = [r['vega_rel_err']  for r in results]
    rho_errs     = [r['rho_rel_err']   for r in results]
    theta_errs   = [r['theta_rel_err'] for r in results]
    dddt_errs    = [r['dddt_rel_err']  for r in results]
    dddv_errs    = [r['dddv_rel_err']  for r in results]
    dddq_errs    = [r['dddq_rel_err']  for r in results]

    print(f'\n【汇总统计】（万分之五精度标准）')
    print(f'  PV 万分之五精度：均值={np.mean(pv_notional_ratios):.4f}%  最大={max(pv_notional_ratios):.4f}%  最小={min(pv_notional_ratios):.4f}%')
    print(f'  PV 相对误差  ：均值={np.mean(pv_errors):.2f}%  最大={max(pv_errors):.2f}%  最小={min(pv_errors):.2f}% (仅供参考)')
    print(f'\n  希腊字母相对误差（以 MC 为基准，仅供参考）：')
    print(f'  Delta 相对误差：均值={np.mean(delta_errs):.2f}%  最大={max(delta_errs):.2f}%  最小={min(delta_errs):.2f}%')
    print(f'  Gamma 相对误差：均值={np.mean(gamma_errs):.2f}%  最大={max(gamma_errs):.2f}%  最小={min(gamma_errs):.2f}%')
    print(f'  Vega  相对误差：均值={np.mean(vega_errs):.2f}%  最大={max(vega_errs):.2f}%  最小={min(vega_errs):.2f}%')
    print(f'  Rho   相对误差：均值={np.mean(rho_errs):.2f}%  最大={max(rho_errs):.2f}%  最小={min(rho_errs):.2f}%')
    print(f'  Theta 相对误差：均值={np.mean(theta_errs):.2f}%  最大={max(theta_errs):.2f}%  最小={min(theta_errs):.2f}%')
    print(f'  DDDt  相对误差：均值={np.mean(dddt_errs):.2f}%  最大={max(dddt_errs):.2f}%  最小={min(dddt_errs):.2f}%')
    print(f'  DDDv  相对误差：均值={np.mean(dddv_errs):.2f}%  最大={max(dddv_errs):.2f}%  最小={min(dddv_errs):.2f}%')
    print(f'  DDDq  相对误差：均值={np.mean(dddq_errs):.2f}%  最大={max(dddq_errs):.2f}%  最小={min(dddq_errs):.2f}%')

    excellent = sum(1 for e in pv_notional_ratios if e < 0.05)
    good      = sum(1 for e in pv_notional_ratios if 0.05 <= e < 0.1)
    ok        = sum(1 for e in pv_notional_ratios if 0.1 <= e < 0.5)
    warning   = sum(1 for e in pv_notional_ratios if e >= 0.5)
    print(f'  评级分布：[AAA](< 0.05%) = {excellent}个  [AA](0.05-0.1%) = {good}个  [A](0.1-0.5%) = {ok}个  [!](>= 0.5%) = {warning}个')
    print(f'\n  评级说明：[AAA] 优秀(< 0.05% 万分之五)  [AA] 良好(0.05-0.1%)  [A] 可接受(0.1-0.5%)  [!] 需关注(>= 0.5%)')
    print('═' * 130 + '\n')


def print_case_params(cases):
    """打印所有测试案例的参数"""
    print('\n' + '─' * 100)
    print('  测试案例参数详情')
    print('─' * 100)
    for c in cases:
        cap_str = f"{c['cap_price']}" if c['cap_price'] else "无"
        type_label = c['type_str']
        print(f"  案例 {c['id']:2d} [{type_label}] "
              f"Spot={c['spot']:.2f}  Strike={c['strike']:.2f}  "
              f"KI={c['ki_barrier']:.2f}  KO={c['ko_barrier']:.2f}  "
              f"KI_Strike={c['ki_strike']:.2f}  Cap={cap_str}  "
              f"Vol={c['vol']:.2f}  r={c['r']:.4f}  q={c['q']:.4f}  "
              f"Days={c['end_date']-c['val_date']}  "
              f"KI_Parti={c['ki_participation']:.2f}  KO_Parti={c['ko_participation']:.2f}  "
              f"Qty={c['quantity']:.2f}")
    print('─' * 100)


def main():
    print('\n' + '=' * 80)
    print('  双障碍期权 FDM vs MC 对比测试')
    print('=' * 80)
    print(f'\n【当前配置】')
    print(f'  use_sobol = {CONFIG["use_sobol"]} ({"Sobol 准随机数" if CONFIG["use_sobol"] else "伪随机数"})')
    print(f'  mc_n_paths = {CONFIG["mc_n_paths"]:,}')
    print(f'  n_instances = {CONFIG["n_instances"]} (仅 Sobol)')
    print(f'  fdm_s_steps = {CONFIG["fdm_s_steps"]:,}')
    print(f'  n_cases = {CONFIG["n_cases"]}')
    print(f'  random_seed = {CONFIG["random_seed"]}')
    
    print(f'\n正在生成 {CONFIG["n_cases"]} 个随机测试案例...')
    cases = generate_test_cases(seed=CONFIG["random_seed"])
    print_case_params(cases)

    sobol_str = 'Sobol 准随机数' if CONFIG['use_sobol'] else '伪随机数'
    print(f'\n开始运行对比测试（万分之五精度标准）')
    print(f'  FDM: s_steps={CONFIG["fdm_s_steps"]:,}')
    print(f'  MC: {sobol_str}, n_paths={CONFIG["mc_n_paths"]:,}')
    if CONFIG['use_sobol']:
        print(f'      n_instances={CONFIG["n_instances"]}')
    print(f'  名义本金 = 现价 × 交易数量')
    print(f'  万分之五标准：|FDM-MC| / 名义本金 ≤ 0.05%')
    print('（预计需要 1~5 分钟，请耐心等待）\n')

    results = []
    for i, case in enumerate(cases):
        print(f'  [{i+1:2d}/{CONFIG["n_cases"]}] 案例 {case["id"]} ({case["type_str"]}, '
              f'{"有封顶" if case["has_cap"] else "无封顶"})... ', end='', flush=True)
        try:
            res = run_single_case(case, CONFIG)
            results.append(res)
            # 评级标准（万分之五）
            grade = '[AAA]' if res['pv_notional_ratio'] < 0.05 else ('[AA] ' if res['pv_notional_ratio'] < 0.1 else ('[A]  ' if res['pv_notional_ratio'] < 0.5 else '[!]  '))
            print(f'FDM={res["fdm_pv"]:.4f}  MC={res["mc_pv"]:.4f}  '
                  f'名义占比={res["pv_notional_ratio"]:.4f}%  {grade}  '
                  f'耗时: FDM={res["fdm_time"]:.2f}s / MC={res["mc_time"]:.2f}s')
        except Exception as e:
            print(f'ERROR: {e}')
            import traceback
            traceback.print_exc()

    if results:
        print_summary(results)
    else:
        print('\n[错误] 所有测试案例都失败了，请检查代码。')


if __name__ == '__main__':
    main()
