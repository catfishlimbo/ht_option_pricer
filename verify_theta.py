"""
Theta计算逻辑验证脚本 - 使用更合理的参数
逐步拆解 base_pricer_acc.py 和 discounted_snowball 的 theta 计算逻辑，
对比整点(收盘)和浮点数(盘中)两种情况。
"""
import numpy as np
import sys
sys.path.insert(0, r'd:\huatai_pricer_quoter\ht_option_pricer-main')

from ht_option_pricer.snowball.discounted_snowball import DiscountedSnowball
from ht_option_pricer.protos.protos import OptionType, DiscountMethod


def build_snowball_params(val_date, is_optimized=False, spot=313.2):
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


def verify_theta_snowball():
    print("=" * 80)
    print("一、DiscountedSnowball Theta 计算逻辑验证")
    print("=" * 80)

    # ===== 场景1: 整点(收盘)估值 =====
    print("\n" + "-" * 60)
    print("场景1: 整点(收盘)估值 val_date=10")
    print("-" * 60)

    params_int = build_snowball_params(val_date=10, is_optimized=False)
    pricer_int = DiscountedSnowball(**params_int)

    print(f"  val_idx = {pricer_int.val_idx}")
    print(f"  intraday = {pricer_int.intraday}")
    print(f"  val_int_idx = {pricer_int.val_int_idx}")
    print(f"  val_date_int = {pricer_int.val_date_int}")
    print(f"  end_idx = {pricer_int.end_idx}")
    print(f"  expiry = {pricer_int.expiry}")
    print(f"  t_steps = {pricer_int.t_steps}")
    print(f"  dt = {pricer_int.dt:.8f}")
    print(f"  TimeStepsPerDay = {pricer_int.TimeStepsPerDay}")

    pv0_int = pricer_int.get_pv()
    pv_t2_int = pricer_int.get_pv_t2()
    theta_int = pricer_int.get_theta()

    print(f"\n  get_pv()     = {pv0_int:.6f}")
    print(f"  get_pv_t2()  = {pv_t2_int:.6f}")
    print(f"  get_theta()  = {theta_int:.6f}")
    print(f"  theta验证: pv_t2 - pv0 = {pv_t2_int - pv0_int:.6f} (应等于theta)")

    # 手动验证: 用val_date+1重新定价
    params_int_plus1 = build_snowball_params(val_date=11, is_optimized=False)
    pricer_int_plus1 = DiscountedSnowball(**params_int_plus1)
    pv_next_day = pricer_int_plus1.get_pv()
    manual_theta = pv_next_day - pv0_int
    print(f"\n  手动验证: PV(val_date=11) - PV(val_date=10) = {manual_theta:.6f}")
    print(f"  与get_theta()的差异 = {abs(manual_theta - theta_int):.6f}")

    # ===== 场景2: 浮点数(盘中)估值 =====
    print("\n" + "-" * 60)
    print("场景2: 浮点数(盘中)估值 val_date=10.5")
    print("-" * 60)

    params_float = build_snowball_params(val_date=10.5, is_optimized=False)
    pricer_float = DiscountedSnowball(**params_float)

    print(f"  val_idx = {pricer_float.val_idx}")
    print(f"  intraday = {pricer_float.intraday}")
    print(f"  val_int_idx = {pricer_float.val_int_idx}")
    print(f"  val_date_int = {pricer_float.val_date_int}")
    print(f"  end_idx = {pricer_float.end_idx}")
    print(f"  expiry = {pricer_float.expiry}")
    print(f"  t_steps = {pricer_float.t_steps}")
    print(f"  dt = {pricer_float.dt:.8f}")
    print(f"  TimeStepsPerDay = {pricer_float.TimeStepsPerDay}")

    pv0_float = pricer_float.get_pv()
    pv_t2_float = pricer_float.get_pv_t2()
    theta_float = pricer_float.get_theta()

    print(f"\n  get_pv()     = {pv0_float:.6f}")
    print(f"  get_pv_t2()  = {pv_t2_float:.6f}")
    print(f"  get_theta()  = {theta_float:.6f}")
    print(f"  theta验证: pv_t2 - pv0 = {pv_t2_float - pv0_float:.6f} (应等于theta)")

    # 手动验证: 用val_date+1重新定价
    params_float_plus1 = build_snowball_params(val_date=11.5, is_optimized=False)
    pricer_float_plus1 = DiscountedSnowball(**params_float_plus1)
    pv_next_day_float = pricer_float_plus1.get_pv()
    manual_theta_float = pv_next_day_float - pv0_float
    print(f"\n  手动验证: PV(val_date=11.5) - PV(val_date=10.5) = {manual_theta_float:.6f}")
    print(f"  与get_theta()的差异 = {abs(manual_theta_float - theta_float):.6f}")

    # ===== 场景3: 临近观察日的盘中估值 =====
    print("\n" + "-" * 60)
    print("场景3: 临近观察日的盘中估值 val_date=21.5 (观察日=22)")
    print("-" * 60)

    params_near_obs = build_snowball_params(val_date=21.5, is_optimized=False)
    pricer_near_obs = DiscountedSnowball(**params_near_obs)

    print(f"  val_idx = {pricer_near_obs.val_idx}")
    print(f"  intraday = {pricer_near_obs.intraday}")
    print(f"  val_int_idx = {pricer_near_obs.val_int_idx}")
    print(f"  val_date_int = {pricer_near_obs.val_date_int}")
    print(f"  t_steps = {pricer_near_obs.t_steps}")

    pv0_near = pricer_near_obs.get_pv()
    pv_t2_near = pricer_near_obs.get_pv_t2()
    theta_near = pricer_near_obs.get_theta()

    print(f"\n  get_pv()     = {pv0_near:.6f}")
    print(f"  get_pv_t2()  = {pv_t2_near:.6f}")
    print(f"  get_theta()  = {theta_near:.6f}")

    # 手动验证
    params_near_plus1 = build_snowball_params(val_date=22.5, is_optimized=False)
    pricer_near_plus1 = DiscountedSnowball(**params_near_plus1)
    pv_next_near = pricer_near_plus1.get_pv()
    manual_theta_near = pv_next_near - pv0_near
    print(f"\n  手动验证: PV(val_date=22.5) - PV(val_date=21.5) = {manual_theta_near:.6f}")
    print(f"  与get_theta()的差异 = {abs(manual_theta_near - theta_near):.6f}")

    # ===== 场景4: optimized模式下的PV/theta一致性 =====
    print("\n" + "-" * 60)
    print("场景4: optimized模式 PV/theta一致性检查 (val_date=10)")
    print("-" * 60)

    params_opt = build_snowball_params(val_date=10, is_optimized=True)
    pricer_opt = DiscountedSnowball(**params_opt)

    price1 = pricer_opt.get_pv()
    price2 = pricer_opt.get_pv2()
    theta_opt = pricer_opt.get_theta()

    print(f"  get_pv()  (noki_matrix)  = {price1:.6f}")
    print(f"  get_pv2() (noki_matrix2) = {price2:.6f}")
    print(f"  get_theta() (from noki_matrix) = {theta_opt:.6f}")
    print(f"  theta对应的价格: get_pv() = {price1:.6f}")
    print(f"  optimize_pv_greeks使用的价格: get_pv2() = {price2:.6f}")
    if abs(price1 - price2) > 0.01:
        print(f"  ⚠️ PV不一致! 差异 = {abs(price1 - price2):.6f}")
        print(f"  ⚠️ theta是基于noki_matrix计算的，但optimized模式使用noki_matrix2的PV")
        print(f"  ⚠️ 这意味着 theta ≠ PV2(t+1) - PV2(t)，存在PV/theta不一致问题")

    # ===== 场景5: optimized模式盘中估值 =====
    print("\n" + "-" * 60)
    print("场景5: optimized模式 浮点数(盘中)估值 val_date=10.5")
    print("-" * 60)

    params_opt_float = build_snowball_params(val_date=10.5, is_optimized=True)
    pricer_opt_float = DiscountedSnowball(**params_opt_float)

    print(f"  val_date1 (传给基类) = {pricer_opt_float.val_date}")
    print(f"  val_date2 = {pricer_opt_float.val_date2}")
    print(f"  intraday = {pricer_opt_float.intraday}")
    print(f"  val_int_idx = {pricer_opt_float.val_int_idx}")
    print(f"  val_date_int = {pricer_opt_float.val_date_int}")

    price1_f = pricer_opt_float.get_pv()
    price2_f = pricer_opt_float.get_pv2()
    theta_opt_f = pricer_opt_float.get_theta()

    print(f"\n  get_pv()  (noki_matrix, val_date1)  = {price1_f:.6f}")
    print(f"  get_pv2() (noki_matrix2, val_date2) = {price2_f:.6f}")
    print(f"  get_theta() (from noki_matrix) = {theta_opt_f:.6f}")
    if abs(price1_f - price2_f) > 0.01:
        print(f"  ⚠️ PV不一致! 差异 = {abs(price1_f - price2_f):.6f}")


def verify_intraday_boundary_issue():
    print("\n" + "=" * 80)
    print("二、Intraday边界条件问题验证")
    print("=" * 80)

    params = build_snowball_params(val_date=10.5, is_optimized=False)
    pricer = DiscountedSnowball(**params)

    matrix = pricer.noki_matrix
    dt_intraday = (pricer.val_int_idx - pricer.val_idx) / pricer.year_base

    print(f"  intraday = {pricer.intraday}")
    print(f"  val_idx = {pricer.val_idx}")
    print(f"  val_int_idx = {pricer.val_int_idx}")
    print(f"  dt_intraday = {dt_intraday:.8f}")
    print(f"  noki_matrix shape = {matrix.shape}")
    print(f"  matrix[:, 0] 边界值: lower={matrix[0, 0]:.4f}, upper={matrix[-1, 0]:.4f}")
    print(f"  matrix[:, 1] 边界值: lower={matrix[0, 1]:.4f}, upper={matrix[-1, 1]:.4f}")

    print(f"\n  get_pv_t2 使用 matrix[:, {pricer.TimeStepsPerDay}] 作为源:")
    print(f"    边界值 lower={matrix[0, pricer.TimeStepsPerDay]:.4f}, "
          f"upper={matrix[-1, pricer.TimeStepsPerDay]:.4f}")
    print(f"  这些是源时间步(t+dt_grid)的边界值，而非目标时间步(t)的边界值")
    print(f"  对于短时间步(盘中)，此近似误差较小")
    print(f"  但在观察日附近，边界条件可能不连续，误差可能较大")

    # 比较边界值差异
    lower_diff = abs(matrix[0, 0] - matrix[0, 1])
    upper_diff = abs(matrix[-1, 0] - matrix[-1, 1])
    print(f"\n  边界值差异 (col0 vs col1):")
    print(f"    lower: {lower_diff:.6f}")
    print(f"    upper: {upper_diff:.6f}")
    if lower_diff > 100 or upper_diff > 100:
        print(f"  ⚠️ 边界值差异较大，intraday近似可能引入显著误差")


def verify_theta_time_consistency():
    print("\n" + "=" * 80)
    print("三、Theta时间一致性详细验证")
    print("=" * 80)

    print("\n  验证 theta ≈ PV(val_date+1) - PV(val_date) 对不同时间点:")

    val_dates = [5, 10, 15, 20, 21, 21.3, 21.5, 21.7, 22, 30, 50]
    results = []

    for vd in val_dates:
        try:
            params = build_snowball_params(val_date=vd, is_optimized=False)
            pricer = DiscountedSnowball(**params)

            if pricer.expiry:
                continue

            pv0 = pricer.get_pv()
            theta = pricer.get_theta()

            params_plus1 = build_snowball_params(val_date=vd + 1, is_optimized=False)
            pricer_plus1 = DiscountedSnowball(**params_plus1)
            pv_next = pricer_plus1.get_pv()

            manual_theta = pv_next - pv0
            diff = abs(theta - manual_theta)
            rel_diff = diff / max(abs(theta), 1e-10)

            results.append({
                'val_date': vd,
                'PV(t)': pv0,
                'PV(t+1)': pv_next,
                'theta(FD)': theta,
                'theta(manual)': manual_theta,
                'diff': diff,
                'rel_diff': rel_diff,
                'intraday': pricer.intraday,
            })
        except Exception as e:
            print(f"  val_date={vd}: Error - {e}")

    print(f"\n  {'val_date':>10} {'intrady':>8} {'PV(t)':>14} {'PV(t+1)':>14} "
          f"{'theta(FD)':>14} {'theta(manual)':>14} {'abs_diff':>12} {'rel_diff':>10}")
    print("  " + "-" * 100)
    for r in results:
        print(f"  {r['val_date']:>10} {str(r['intraday']):>8} {r['PV(t)']:>14.4f} "
              f"{r['PV(t+1)']:>14.4f} {r['theta(FD)']:>14.4f} "
              f"{r['theta(manual)']:>14.4f} {r['diff']:>12.6f} {r['rel_diff']:>10.4f}")

    intraday_diffs = [r['diff'] for r in results if r['intraday']]
    non_intraday_diffs = [r['diff'] for r in results if not r['intraday']]

    if non_intraday_diffs:
        print(f"\n  整点估值 theta 绝对差异: mean={np.mean(non_intraday_diffs):.6f}, "
              f"max={np.max(non_intraday_diffs):.6f}")
    if intraday_diffs:
        print(f"  盘中估值 theta 绝对差异: mean={np.mean(intraday_diffs):.6f}, "
              f"max={np.max(intraday_diffs):.6f}")


def verify_get_pv_t2_intraday_step():
    print("\n" + "=" * 80)
    print("四、get_pv_t2 盘中后退步详细拆解")
    print("=" * 80)

    val_date = 10.5
    params = build_snowball_params(val_date=val_date, is_optimized=False)
    pricer = DiscountedSnowball(**params)

    print(f"\n  val_date = {val_date}")
    print(f"  val_idx = {pricer.val_idx} (日内时间偏移)")
    print(f"  val_int_idx = {pricer.val_int_idx} (向上取整后的索引)")
    print(f"  val_date_int = {pricer.val_date_int} (网格起始日期)")
    print(f"  intraday = {pricer.intraday}")

    dt_intraday = (pricer.val_int_idx - pricer.val_idx) / pricer.year_base
    print(f"\n  dt_intraday = (val_int_idx - val_idx) / year_base")
    print(f"              = ({pricer.val_int_idx} - {pricer.val_idx}) / {pricer.year_base}")
    print(f"              = {dt_intraday:.10f}")
    print(f"  这是从盘中时间到下一整点(收盘)的时间距离")

    matrix = pricer.noki_matrix
    print(f"\n  noki_matrix shape = {matrix.shape}")
    print(f"  noki_matrix[:, 0] = 网格起始日(val_date_int={pricer.val_date_int})的PV (已做intraday后退)")
    print(f"  noki_matrix[:, 1] = 网格第1步(val_date_int+1={pricer.val_date_int+1})的PV")

    # get_pv_t2的intraday后退步
    print(f"\n  get_pv_t2() 的盘中后退步:")
    print(f"    源: matrix[:, TimeStepsPerDay={pricer.TimeStepsPerDay}]")
    print(f"    dt = {dt_intraday:.10f}")
    print(f"    目标时间 = val_date + 1 = {val_date + 1}")
    print(f"    即从 val_date_int+1 的收盘 后退到 val_date+1 的盘中")

    # 手动计算intraday_value
    z_input = matrix[:, pricer.TimeStepsPerDay]
    Z = z_input[1: -1].copy()
    Z[0] += pricer.a[0] * dt_intraday * z_input[0]
    Z[-1] += pricer.c[-1] * dt_intraday * z_input[-1]
    intraday_pv_manual = pricer.thomas_solve(Z, dt_intraday)

    pv_t2_interp = np.interp(pricer.spot, pricer.S_grid[1: -1], intraday_pv_manual)
    pv_t2_method = pricer.get_pv_t2()

    print(f"\n  手动计算 get_pv_t2 = {pv_t2_interp:.6f}")
    print(f"  方法计算 get_pv_t2 = {pv_t2_method:.6f}")
    print(f"  差异 = {abs(pv_t2_interp - pv_t2_method):.10f}")

    # 验证theta
    pv0 = pricer.get_pv()
    theta = pricer.get_theta()
    print(f"\n  get_pv() = {pv0:.6f}")
    print(f"  theta = get_pv_t2 - get_pv = {theta:.6f}")
    print(f"  含义: 从当前盘中时间到次日同一盘中时间的PV变化")


def verify_base_pricer_acc_theta():
    print("\n" + "=" * 80)
    print("五、BasePricerAcc Theta 计算逻辑对比总结")
    print("=" * 80)

    print("""
  BasePricerAcc.get_theta():
    if val_idx >= end_idx:
        return 0.0
    else:
        if expiry:
            pv_t2 = 0
        else:
            pv_t2 = get_pv_t2(spot)
        today_payment = daily_payment(spot)
        return pv_t2 + today_payment - get_pv(spot)

  BasePricerSnowball.get_theta():
    if expiry:
        return 0.0
    pv_t2 = get_pv_t2(spot)
    return pv_t2 - get_pv(spot)

  关键差异:
  1. 累计期权(Acc)包含 today_payment 项 - 因为每日有累计收益派发
  2. 雪球(Snowball)没有每日支付，所以不需要 today_payment 项
  3. Acc 在 expiry 时 pv_t2=0 但仍加 today_payment，Snowball 在 expiry 时直接返回0

  两者 get_pv_t2() 的逻辑一致:
  - 整点(intraday=False): 返回 matrix[:, TimeStepsPerDay] (下一日收盘的PV)
  - 盘中(intraday=True): 从 matrix[:, TimeStepsPerDay] 后退一步
    dt = (val_int_idx - val_idx) / year_base
    结果 = 当前盘中时间 + 1天 的PV
  """)


if __name__ == '__main__':
    verify_theta_snowball()
    verify_intraday_boundary_issue()
    verify_theta_time_consistency()
    verify_get_pv_t2_intraday_step()
    verify_base_pricer_acc_theta()

    print("\n" + "=" * 80)
    print("验证完成")
    print("=" * 80)
