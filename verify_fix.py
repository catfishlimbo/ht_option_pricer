"""
验证修复后的 PV/theta 一致性
"""
import numpy as np
import sys
sys.path.insert(0, r'd:\huatai_pricer_quoter\ht_option_pricer-main')

from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
from ht_option_pricer.protos.protos import OptionType, DiscountMethod


def build_params(val_date, is_optimized=False, spot=313.2):
    return {
        'val_date': val_date,
        'end_date': 244,
        'notional': 1000000.0,
        'spot': spot,
        's0': 460.0,
        'ko_barriers': np.array([460., 460., 460., 460., 460., 460.]),
        'ko_obs_dates': np.array([22, 44, 66, 88, 100, 120]),
        'vol': 0.245,
        'r': 0.03,
        'q': 0.109,
        'margin_rate': 0,
        'ko_coupons': np.array([0.0076087, 0.01304348, 0.01956522, 0.02826087, 0.03586957, 0.04347826]),
        'no_ko_coupon': 0.0,
        'fixed_swap_coupons': np.array([0, 0, 0, 0, 0, 0]),
        'ki_flag': False,
        'ki_barrier': 402.4,
        'strike': 460.0,
        'phoenix_coupons': np.array([0, 0, 0, 0, 0, 0]),
        'phoenix_barriers': np.array([0, 0, 0, 0, 0, 0]),
        'option_type': OptionType.put,
        'is_ki_frac': False,
        'enhanced_multiplier': 0,
        'enhanced_strike': 0,
        'is_ko_frac': False,
        'obs_price_list': None,
        'method': DiscountMethod.fix_amount,
        'ki_multiplier': 1,
        'year_base': 245,
        's_steps': 2000,
        'time_steps_per_day': 1,
        'is_adjust': True,
        'n': 1,
        'cal_vega': True,
        'cal_rho': False,
        'cal_phi': False,
        'ds': 0.001,
        'is_optimized': is_optimized,
    }


def test_optimized_theta_consistency():
    print("=" * 80)
    print("修复后 PV/theta 一致性验证")
    print("=" * 80)

    val_dates = [10, 10.5, 21, 21.5, 22, 22.5, 30, 50]

    for vd in val_dates:
        print(f"\n--- val_date = {vd} ---")

        params_opt = build_params(val_date=vd, is_optimized=True)
        pricer_opt = DiscountedSnowball(**params_opt)

        pv = pricer_opt.get_pv()
        pv2 = pricer_opt.get_pv2()
        theta_old = pricer_opt.get_theta()
        theta_new = pricer_opt.get_theta2()

        result = pricer_opt.optimize_pv_greeks()
        pv_used = result[0]
        theta_used = result[4]

        print(f"  val_date1={pricer_opt.val_date:.3f}, val_date2={pricer_opt.val_date2:.3f}")
        print(f"  val_date_int={pricer_opt.val_date_int}, intraday={pricer_opt.intraday}")
        print(f"  PV(noki)  = {pv:.6f}")
        print(f"  PV(noki2) = {pv2:.6f}")
        print(f"  PV(used)  = {pv_used:.6f}")
        print(f"  theta(noki)  = {theta_old:.6f}")
        print(f"  theta(noki2) = {theta_new:.6f}")
        print(f"  theta(used)  = {theta_used:.6f}")

        pv_source = "noki_matrix2" if abs(pv_used - pv2) < 1e-6 else "noki_matrix"
        theta_source = "noki_matrix2" if abs(theta_used - theta_new) < 1e-6 else "noki_matrix"
        consistent = (pv_source == theta_source)
        status = "OK" if consistent else "MISMATCH!"
        print(f"  PV来源={pv_source}, theta来源={theta_source} → {status}")

    print("\n" + "=" * 80)
    print("手动验证: theta2 ≈ PV2(val_date2+1) - PV2(val_date2)")
    print("=" * 80)

    for vd in [10, 10.5, 21.5]:
        print(f"\n--- val_date = {vd} ---")

        params_opt = build_params(val_date=vd, is_optimized=True)
        pricer_opt = DiscountedSnowball(**params_opt)

        pv2_t0 = pricer_opt.get_pv2()
        theta2 = pricer_opt.get_theta2()

        val_date2 = pricer_opt.val_date2
        params_next = build_params(val_date=val_date2 + 1, is_optimized=False)
        pricer_next = DiscountedSnowball(**params_next)
        pv2_t1 = pricer_next.get_pv()

        manual_theta = pv2_t1 - pv2_t0
        diff = abs(theta2 - manual_theta)

        print(f"  val_date2 = {val_date2:.3f}")
        print(f"  PV2(val_date2)   = {pv2_t0:.6f}")
        print(f"  PV(val_date2+1)  = {pv2_t1:.6f}")
        print(f"  theta2 (noki2)   = {theta2:.6f}")
        print(f"  manual theta     = {manual_theta:.6f}")
        print(f"  diff             = {diff:.6f}")


if __name__ == '__main__':
    test_optimized_theta_consistency()
    print("\n验证完成")