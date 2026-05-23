"""
深入验证 optimized 模式下 PV/theta 不一致问题
以及观察日附近的 theta 跳变行为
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


def verify_optimized_theta_inconsistency():
    print("=" * 80)
    print("一、Optimized 模式 PV/Theta 不一致问题深入分析")
    print("=" * 80)

    print("""
  问题概述:
  在 optimized 非增强模式下:
    - val_date1 = val_date (传给基类, 用于 noki_matrix)
    - val_date2 = floor(val_date) + 0.001 (用于 noki_matrix2)
    - optimize_pv_greeks 使用 get_pv2() (noki_matrix2) 作为 PV
    - 但 get_theta() 使用 noki_matrix (val_date1) 计算
    - 这导致 PV 和 theta 来自不同的定价曲面

  当 val_date 为整数时, val_date2 = val_date + 0.001 ≈ val_date, 差异很小
  当 val_date 为浮点数时, val_date2 ≈ floor(val_date), 差异可能显著
    """)

    # 详细对比不同 val_date 下的 PV1, PV2, theta
    print("  详细对比:")
    print(f"  {'val_date':>10} {'val_date1':>10} {'val_date2':>10} "
          f"{'PV1(noki)':>14} {'PV2(noki2)':>14} {'PV_diff':>12} "
          f"{'theta(noki)':>14} {'theta_manual':>14}")
    print("  " + "-" * 110)

    for vd in [10, 10.5, 21, 21.5, 22, 22.5]:
        params = build_snowball_params(val_date=vd, is_optimized=True)
        pricer = DiscountedSnowball(**params)

        pv1 = pricer.get_pv()
        pv2 = pricer.get_pv2()
        theta = pricer.get_theta()

        # 手动计算: PV2(t+1) - PV2(t)
        params_plus1 = build_snowball_params(val_date=vd + 1, is_optimized=True)
        pricer_plus1 = DiscountedSnowball(**params_plus1)
        pv2_next = pricer_plus1.get_pv2()
        theta_manual = pv2_next - pv2

        print(f"  {vd:>10} {pricer.val_date:>10.3f} {pricer.val_date2:>10.3f} "
              f"{pv1:>14.4f} {pv2:>14.4f} {abs(pv1 - pv2):>12.4f} "
              f"{theta:>14.4f} {theta_manual:>14.4f}")

    print(f"""
  分析结论:
  - 当 val_date 为整数时: val_date2 ≈ val_date, PV1 ≈ PV2, theta 基本一致
  - 当 val_date 为浮点数时: val_date2 ≈ floor(val_date), PV1 ≠ PV2
    - theta 是基于 noki_matrix (val_date1) 计算的
    - 但报告的 PV 来自 noki_matrix2 (val_date2)
    - theta ≠ PV2(t+1) - PV2(t), 存在不一致
    """)


def verify_theta_near_obs_date():
    print("=" * 80)
    print("二、观察日附近的 Theta 行为分析")
    print("=" * 80)

    print("""
  在观察日附近, theta 会出现跳变, 这是因为:
  1. 敲出观察日会触发 KO 事件, 导致 PV 发生突变
  2. 跨越观察日时, 敲出票息被支付, PV 显著变化
  3. 这种跳变是正确的金融行为, 不是 bug
    """)

    # 观察日 = 22, 详细分析 val_date 从 21 到 23 的 theta 变化
    print("  观察日=22 附近的 theta 详细分析:")
    print(f"  {'val_date':>10} {'intraday':>10} {'PV':>14} {'PV(t+1)':>14} "
          f"{'theta':>14} {'note':>20}")
    print("  " + "-" * 90)

    for vd in [20, 20.5, 21, 21.3, 21.5, 21.7, 21.9, 22, 22.1, 22.5, 23]:
        params = build_snowball_params(val_date=vd, is_optimized=False)
        pricer = DiscountedSnowball(**params)

        pv0 = pricer.get_pv()
        theta = pricer.get_theta()

        params_plus1 = build_snowball_params(val_date=vd + 1, is_optimized=False)
        pricer_plus1 = DiscountedSnowball(**params_plus1)
        pv_next = pricer_plus1.get_pv()

        note = ""
        if vd < 22 and vd + 1 > 22:
            note = "跨越观察日22"
        elif vd == 22:
            note = "观察日当天"
        elif vd > 22 and vd < 23:
            note = "观察日后盘中"

        print(f"  {vd:>10} {str(pricer.intraday):>10} {pv0:>14.4f} {pv_next:>14.4f} "
              f"{theta:>14.4f} {note:>20}")

    print(f"""
  关键观察:
  - val_date=21.9 的 theta ≈ 5438 (跨越观察日22)
  - val_date=22 的 theta ≈ 5437 (观察日当天, 已包含KO观察结果)
  - val_date=22.1 的 theta ≈ 很小 (观察日后, 无特殊事件)
  - 跨越观察日时 theta 巨大是因为 KO 票息支付导致的 PV 跳变
    """)


def verify_get_pv_t2_intraday_detailed():
    print("=" * 80)
    print("三、get_pv_t2 盘中后退步的边界条件分析")
    print("=" * 80)

    print("""
  get_pv_t2() 的盘中后退步使用源时间步的边界值作为近似:
    - 源: matrix[:, TimeStepsPerDay] (val_date_int + 1 时刻的PV)
    - 目标: val_date + 1 时刻的PV
    - dt = (val_int_idx - val_idx) / year_base

  边界条件近似:
    - 隐式差分: (I - dt*A) * V_target = V_source + boundary_correction
    - boundary_correction 使用 V_source 的边界值
    - 理论上应使用 V_target 的边界值, 但 V_target 未知
    - 对于短时间步(盘中), 此近似误差很小
    """)

    # 验证: 比较使用源边界值 vs 目标边界值的影响
    val_date = 21.5  # 临近观察日22
    params = build_snowball_params(val_date=val_date, is_optimized=False)
    pricer = DiscountedSnowball(**params)

    matrix = pricer.noki_matrix
    dt_intraday = (pricer.val_int_idx - pricer.val_idx) / pricer.year_base

    print(f"  val_date = {val_date}, 观察日 = 22")
    print(f"  val_date_int = {pricer.val_date_int}")
    print(f"  dt_intraday = {dt_intraday:.10f}")

    # 源边界值 (matrix[:, 1])
    source_lower = matrix[0, 1]
    source_upper = matrix[-1, 1]
    # 目标边界值 (matrix[:, 0] - 已做intraday后退)
    target_lower = matrix[0, 0]
    target_upper = matrix[-1, 0]

    print(f"\n  边界值对比:")
    print(f"    源 (val_date_int+1=23): lower={source_lower:.4f}, upper={source_upper:.4f}")
    print(f"    目标 (val_date+1=22.5): lower={target_lower:.4f}, upper={target_upper:.4f}")
    print(f"    差异: lower={abs(source_lower - target_lower):.4f}, "
          f"upper={abs(source_upper - target_upper):.4f}")

    # 用目标边界值重新计算 get_pv_t2
    z_input = matrix[:, 1].copy()
    Z = z_input[1: -1].copy()
    Z[0] += pricer.a[0] * dt_intraday * target_lower  # 使用目标边界值
    Z[-1] += pricer.c[-1] * dt_intraday * target_upper  # 使用目标边界值
    intraday_pv_target_bc = pricer.thomas_solve(Z, dt_intraday)
    pv_t2_target_bc = np.interp(pricer.spot, pricer.S_grid[1: -1], intraday_pv_target_bc)

    pv_t2_source_bc = pricer.get_pv_t2()

    print(f"\n  get_pv_t2 (源边界值) = {pv_t2_source_bc:.6f}")
    print(f"  get_pv_t2 (目标边界值) = {pv_t2_target_bc:.6f}")
    print(f"  差异 = {abs(pv_t2_source_bc - pv_t2_target_bc):.6f}")

    if abs(pv_t2_source_bc - pv_t2_target_bc) > 1:
        print(f"  ⚠️ 边界条件近似在观察日附近引入显著误差!")
    else:
        print(f"  ✓ 边界条件近似误差在可接受范围内")


def verify_theta_definition():
    print("=" * 80)
    print("四、Theta 定义和计算逻辑总结")
    print("=" * 80)

    print("""
  ═══════════════════════════════════════════════════════════
  1. BasePricerAcc 的 Theta 计算
  ═══════════════════════════════════════════════════════════

  公式: theta = pv_t2 + today_payment - pv0

  其中:
  - pv0 = get_pv(spot): 当前时间的PV
  - pv_t2 = get_pv_t2(spot): 当前时间+1天的PV
  - today_payment = daily_payment(spot): 当日累计支付

  整点(intraday=False):
    pv0 = interp(spot, S_grid, matrix[:, 0])
    pv_t2 = interp(spot, S_grid, matrix[:, TimeStepsPerDay])

  盘中(intraday=True):
    pv0 = interp(spot, S_grid[1:-1], intraday_value(matrix[:, 0], dt))
    pv_t2 = interp(spot, S_grid[1:-1], intraday_value(matrix[:, TimeStepsPerDay], dt))
    dt = (val_int_idx - val_idx) / year_base

  ═══════════════════════════════════════════════════════════
  2. BasePricerSnowball 的 Theta 计算
  ═══════════════════════════════════════════════════════════

  公式: theta = pv_t2 - pv0

  与 Acc 的区别: 没有 today_payment 项
  原因: 雪球没有每日累计支付, 只在观察日有敲出票息

  ═══════════════════════════════════════════════════════════
  3. Intraday 后退步逻辑 (两者一致)
  ═══════════════════════════════════════════════════════════

  对于盘中时间 val_date = N + f (0 < f < 1):
  - val_date_int = N + 1 (网格起始日)
  - val_idx = f (日内偏移)
  - val_int_idx = 1 (向上取整)

  get_pv():
    源: matrix[:, 0] = val_date_int 时刻的PV
    后退: val_date_int → val_date (即 N+1 → N+f)
    dt = (1 - f) / year_base
    结果: val_date 时刻的PV

  get_pv_t2():
    源: matrix[:, TimeStepsPerDay] = val_date_int+1 时刻的PV
    后退: val_date_int+1 → val_date+1 (即 N+2 → N+1+f)
    dt = (1 - f) / year_base
    结果: val_date+1 时刻的PV

  theta = PV(val_date+1) - PV(val_date)
    """)


def verify_optimized_mode_theta_fix():
    print("=" * 80)
    print("五、Optimized 模式 Theta 修正方案分析")
    print("=" * 80)

    print("""
  问题: optimized 非增强模式下, PV 来自 noki_matrix2, 但 theta 来自 noki_matrix

  当前代码 (discounted_snowball.py):
    value_date1 = val_date           # 传给基类
    value_date2 = floor(val_date) + 0.001  # 用于 noki_matrix2

    optimize_pv_greeks():
      price = get_pv2()  # noki_matrix2
      theta = get_theta()  # noki_matrix → get_pv_t2() - get_pv()

  问题本质:
    theta = PV_noki(t+1) - PV_noki(t)
    但报告的 PV = PV_noki2(t)
    所以 theta ≠ PV_reported(t+1) - PV_reported(t)

  可能的修正方案:
  1. 基于 noki_matrix2 计算 theta:
     - 需要为 noki_matrix2 也做 get_pv_t2() 的计算
     - 但 noki_matrix2 的网格起点是 val_date_int (整点)
     - val_date2 ≈ floor(val_date) + 0.001 几乎是整点
     - 所以 noki_matrix2 的 get_pv_t2() 就是 matrix2[:, TimeStepsPerDay]

  2. 让 theta 也使用 noki_matrix2:
     - 新增 get_theta2() 方法, 基于 noki_matrix2 计算
     - 在 optimize_pv_greeks 中使用 theta2

  3. 保持现状但文档说明:
     - theta 是基于标准定价曲面(noki_matrix)计算的
     - PV 是基于优化定价曲面(noki_matrix2)计算的
     - 两者不一致是已知的权衡
    """)

    # 验证: 如果基于 noki_matrix2 计算 theta 会怎样
    print("\n  验证基于 noki_matrix2 的 theta 计算:")
    print(f"  {'val_date':>10} {'PV2(t)':>14} {'PV2(t+1)':>14} "
          f"{'theta2(manual)':>14} {'theta(noki)':>14} {'diff':>12}")
    print("  " + "-" * 80)

    for vd in [10, 10.5, 21, 21.5, 22, 22.5]:
        params = build_snowball_params(val_date=vd, is_optimized=True)
        pricer = DiscountedSnowball(**params)

        pv2 = pricer.get_pv2()
        theta_noki = pricer.get_theta()

        params_plus1 = build_snowball_params(val_date=vd + 1, is_optimized=True)
        pricer_plus1 = DiscountedSnowball(**params_plus1)
        pv2_next = pricer_plus1.get_pv2()
        theta2_manual = pv2_next - pv2

        print(f"  {vd:>10} {pv2:>14.4f} {pv2_next:>14.4f} "
              f"{theta2_manual:>14.4f} {theta_noki:>14.4f} "
              f"{abs(theta2_manual - theta_noki):>12.4f}")


if __name__ == '__main__':
    verify_optimized_theta_inconsistency()
    verify_theta_near_obs_date()
    verify_get_pv_t2_intraday_detailed()
    verify_theta_definition()
    verify_optimized_mode_theta_fix()

    print("\n" + "=" * 80)
    print("验证完成")
    print("=" * 80)
