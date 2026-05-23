import numpy as np
import sys
sys.path.insert(0, r'd:\huatai_pricer_quoter\ht_option_pricer-main')
from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
from ht_option_pricer.protos.protos import OptionType, DiscountMethod

def build_snowball_params(val_date, is_optimized=False, spot=313.2):
    return {
        'val_date': val_date, 'end_date': 244, 'notional': 1000000.0,
        'spot': spot, 's0': 460.0,
        'ko_barriers': np.array([460., 460., 460., 460., 460., 460.]),
        'ko_obs_dates': np.array([22, 44, 66, 88, 100, 120]),
        'vol': 0.245, 'r': 0.03, 'q': 0.109, 'margin_rate': 0,
        'ko_coupons': np.array([0.0076087, 0.01304348, 0.01956522, 0.02826087, 0.03586957, 0.04347826]),
        'no_ko_coupon': 0.0,
        'fixed_swap_coupons': np.array([0, 0, 0, 0, 0, 0]),
        'ki_flag': False, 'ki_barrier': 402.4, 'strike': 460.0,
        'phoenix_coupons': np.array([0, 0, 0, 0, 0, 0]),
        'phoenix_barriers': np.array([0, 0, 0, 0, 0, 0]),
        'option_type': OptionType.put, 'is_ki_frac': False,
        'enhanced_multiplier': 0, 'enhanced_strike': 0,
        'is_ko_frac': False, 'obs_price_list': None,
        'method': DiscountMethod.fix_amount, 'ki_multiplier': 1,
        'year_base': 245, 's_steps': 2000, 'time_steps_per_day': 1,
        'is_adjust': True, 'n': 1, 'cal_vega': True,
        'cal_rho': False, 'cal_phi': False, 'ds': 0.001,
        'is_optimized': is_optimized,
    }

print("=" * 80)
print("边界条件近似误差详细分析")
print("=" * 80)

for val_date in [10.5, 21.5, 22.5]:
    print(f"\n--- val_date = {val_date} ---")
    params = build_snowball_params(val_date=val_date, is_optimized=False)
    pricer = DiscountedSnowball(**params)

    matrix = pricer.noki_matrix
    dt_intraday = (pricer.val_int_idx - pricer.val_idx) / pricer.year_base

    print(f"  val_date_int = {pricer.val_date_int}, dt = {dt_intraday:.8f}")

    source_lower = matrix[0, 1]
    source_upper = matrix[-1, 1]
    target_lower = matrix[0, 0]
    target_upper = matrix[-1, 0]

    print(f"  源边界(col1): lower={source_lower:.4f}, upper={source_upper:.4f}")
    print(f"  目标边界(col0): lower={target_lower:.4f}, upper={target_upper:.4f}")
    print(f"  差异: lower={abs(source_lower - target_lower):.4f}, upper={abs(source_upper - target_upper):.4f}")

    # 使用源边界值计算 get_pv_t2
    pv_t2_source = pricer.get_pv_t2()

    # 使用目标边界值计算 get_pv_t2
    z_input = matrix[:, 1].copy()
    Z = z_input[1: -1].copy()
    Z[0] += pricer.a[0] * dt_intraday * target_lower
    Z[-1] += pricer.c[-1] * dt_intraday * target_upper
    intraday_pv_target_bc = pricer.thomas_solve(Z, dt_intraday)
    pv_t2_target = np.interp(pricer.spot, pricer.S_grid[1: -1], intraday_pv_target_bc)

    print(f"  get_pv_t2 (源边界值)  = {pv_t2_source:.6f}")
    print(f"  get_pv_t2 (目标边界值) = {pv_t2_target:.6f}")
    print(f"  差异 = {abs(pv_t2_source - pv_t2_target):.6f}")

    # theta 对比
    pv0 = pricer.get_pv()
    theta_source = pv_t2_source - pv0
    theta_target = pv_t2_target - pv0
    print(f"  theta (源边界值)  = {theta_source:.6f}")
    print(f"  theta (目标边界值) = {theta_target:.6f}")
    print(f"  theta 差异 = {abs(theta_source - theta_target):.6f}")

print("\n" + "=" * 80)
print("Optimized 模式 PV/Theta 不一致量化分析")
print("=" * 80)

for val_date in [10, 10.5, 21, 21.5, 22, 22.5]:
    params = build_snowball_params(val_date=val_date, is_optimized=True)
    pricer = DiscountedSnowball(**params)

    pv1 = pricer.get_pv()
    pv2 = pricer.get_pv2()
    theta = pricer.get_theta()

    params_plus1 = build_snowball_params(val_date=val_date + 1, is_optimized=True)
    pricer_plus1 = DiscountedSnowball(**params_plus1)
    pv2_next = pricer_plus1.get_pv2()
    theta2_manual = pv2_next - pv2

    pv_diff = abs(pv1 - pv2)
    theta_diff = abs(theta - theta2_manual)

    flag = " ⚠️" if theta_diff > 1 else ""
    print(f"  val_date={val_date:>5}: PV1={pv1:>12.4f}, PV2={pv2:>12.4f}, "
          f"PV_diff={pv_diff:>10.4f}, theta(noki)={theta:>12.4f}, "
          f"theta(noki2)={theta2_manual:>12.4f}, diff={theta_diff:>10.4f}{flag}")
