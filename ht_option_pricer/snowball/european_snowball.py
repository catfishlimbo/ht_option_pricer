from ht_option_pricer.base_function.base_pricer_fd_snowball import *


class EuropeanSnowball(BasePricerSnowball):

    """
    欧式雪球期权的定价模型（仅在到期日观察敲入）
        1. 欧式雪球
        2. 欧式凤凰，即DCN；派息条件：标的价格 ≥ 派息价格
        3. FCN（即派息价格 = 0，无条件派息）
        4. 若为无敲入结构，则ki_flag置为True，ki_barrier传None或不传
    """

    def __init__(
            self,
            val_date,                   # 估值日期
            end_date,                   # 到期日
            notional,                   # 名义本金
            spot,                       # 当前标的价格
            s0,                         # 标的入场价格
            ko_obs_dates,               # 敲出观察日（数组）
            ko_barriers,                # 敲出障碍边界（数组）
            vol,                        # 波动率
            r,                          # 无风险利率
            q,                          # 红利
            ko_coupons,                 # 敲出票息（数组），绝对票息，非年化
            no_ko_coupon,               # 未敲出的红利票息，绝对票息，非年化
            fixed_swap_coupons,         # 互换票息（数组），绝对票息，非年化
            ki_flag,                    # 是否已经敲入
            strike,                     # 执行价格
            floor,                      # 限亏价格
            phoenix_barriers,           # 凤凰的派息价格（数组）
            phoenix_coupons,            # 凤凰票息（数组），绝对票息，非年化
            margin_rate,                # 保证金率
            ki_barrier=None,            # 敲入价格
            ki_multiplier=-1,            # 敲入杠杆率
            enhanced_strike=0,          # 增强雪球看涨期权的执行价
            enhanced_multiplier=0,      # 增强雪球看涨期权的参与率
            year_base=245,              # 年化天数，交易日，一般定为245
            time_steps_per_day=1,       # T网格点每日切分的个数，一般定为1
            s_steps=800,                # S网格点切分的个数
            cal_vega=True,              # 是否计算Vega
            cal_rho=True,               # 是否计算Rho
            cal_phi=True,               # 是否计算Phi
            prefix_ko=True,             # 是否考虑今天的敲出观察事件
            prefix_ki=True              # 是否考虑当前价格已经敲入
    ):
        self.floor = floor
        super().__init__(
            val_date=val_date,
            end_date=end_date,
            notional=notional,
            spot=spot,
            s0=s0,
            ko_barriers=ko_barriers,
            ko_obs_dates=ko_obs_dates,
            vol=vol,
            r=r,
            q=q,
            margin_rate=margin_rate,
            ko_coupons=ko_coupons,
            no_ko_coupon=no_ko_coupon,
            fixed_swap_coupons=fixed_swap_coupons,
            ki_flag=ki_flag,
            ki_barrier=ki_barrier,
            strike=strike,
            enhanced_strike=enhanced_strike,
            enhanced_multiplier=enhanced_multiplier,
            phoenix_coupons=phoenix_coupons,
            phoenix_barriers=phoenix_barriers,
            option_type=OptionType.call,
            ki_multiplier=ki_multiplier,
            year_base=year_base,
            s_steps=s_steps,
            time_steps_per_day=time_steps_per_day,
            cal_vega=cal_vega,
            cal_rho=cal_rho,
            cal_phi=cal_phi,
            prefix_ko=prefix_ko,
            prefix_ki=prefix_ki
        )

    def ki_payment(self, spot):
        return self.ki_multiplier * (max(self.strike - spot, 0) - max(self.floor - spot, 0)) / self.s0

    def enhanced_payment(self, spot):
        return self.enhanced_multiplier * np.maximum(spot - self.enhanced_strike, 0) / self.s0

    def calculate_pv_matrix(self):

        notional = self.notional
        margin_rate = self.margin_rate
        val_date = self.val_date

        T_grid, S_grid = self.calculate_grid()
        s_steps = self.s_steps
        t_steps = self.t_steps

        left_obs_num = (self.ko_obs_dates >= val_date).sum()
        obs_dates = self.ko_obs_dates[-left_obs_num:]
        ko_barriers = self.ko_barriers[-left_obs_num:]
        ko_coupons = self.ko_coupons[-left_obs_num:]
        swap_coupons = self.fixed_swap_coupons[-left_obs_num:]
        phoenix_barriers = self.phoenix_barriers[-left_obs_num:]
        phoenix_coupons = self.phoenix_coupons[-left_obs_num:]

        next_ko_coupon = ko_coupons[0] + phoenix_coupons[0] - swap_coupons[0]
        next_ko_pay = notional * (next_ko_coupon + self.enhanced_payment(self.spot))
        no_kiko_pay = notional * (self.no_ko_coupon - swap_coupons[0])
        next_ko_info = [
            obs_dates[0] - val_date,                        # 距下一观察日的交易日天数
            ko_barriers[0],                                 # 下一观察日的敲出价格
            next_ko_coupon,                                 # 下一观察日的敲出收益（1份）
            self.enhanced_multiplier,                       # 增强参与率
            next_ko_pay,                                    # 下一观察日的敲出收益（实际）
            no_kiko_pay                                     # 不敲入不敲出到期收益（实际）
        ]
        obs_idx = (obs_dates - val_date) * self.TimeStepsPerDay

        noki_matrix = np.zeros([s_steps + 1, t_steps + 1], dtype=float)  # option value matrix,没有敲入的情况

        # 终值条件
        for j in range(0, s_steps + 1):
            if S_grid[j] >= ko_barriers[-1]:
                noki_matrix[j, t_steps] = notional * (ko_coupons[-1] - swap_coupons[-1] + margin_rate
                                                      + self.enhanced_payment(S_grid[j]))
            elif (self.ki_barrier is not None and S_grid[j] <= self.ki_barrier) or self.ki_flag:
                noki_matrix[j, t_steps] = notional * (self.ki_payment(S_grid[j]) + margin_rate - swap_coupons[-1])
            else:
                noki_matrix[j, t_steps] = notional * (self.no_ko_coupon - swap_coupons[-1] + margin_rate)

            if S_grid[j] >= self.phoenix_barriers[-1]:
                noki_matrix[j, t_steps] += notional * phoenix_coupons[-1]

        # 下边界条件
        for i in range(0, t_steps):
            noki_matrix[0, i] = (notional * (self.ki_payment(S_grid[0]) + margin_rate - swap_coupons[-1])
                                 ) * np.exp(-self.r * (T_grid[-1] - T_grid[i]))

            if min(phoenix_coupons) > 0.0:
                for k in range(0, len(obs_idx)):
                    if i <= obs_idx[k]:
                        phoenix_value = 0.0
                        for j in range(k, len(obs_idx)):
                            if S_grid[0] >= self.phoenix_barriers[j]:
                                phoenix_value += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                        noki_matrix[0, i] += phoenix_value
                        break

        # 上边界条件
        for i in range(0, t_steps):
            for k in range(0, len(obs_idx)):
                if i <= obs_idx[k] and S_grid[-1] >= ko_barriers[k]:
                    noki_matrix[-1, i] = (notional * (
                            ko_coupons[k] - swap_coupons[k] + margin_rate + phoenix_coupons[k]
                            + self.enhanced_payment(S_grid[-1] * np.exp((self.r - self.q) * (T_grid[obs_idx[k]] - T_grid[i]))))
                                          ) * np.exp(-self.r * (T_grid[obs_idx[k]] - T_grid[i]))
                    break
            if min(phoenix_coupons) > 0.0:
                for k in range(0, len(obs_idx)):
                    if i <= obs_idx[k]:
                        phoenix_value = 0.0
                        for j in range(k, len(obs_idx)):
                            if S_grid[-1] > phoenix_barriers[j]:
                                phoenix_value += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                        noki_matrix[-1, i] += phoenix_value
                        break

        self.lu_solve()

        for i in range(t_steps - 1, -1, -1):

            Z = noki_matrix[1: -1, i + 1].copy()
            Z[0] += self.a[0] * self.dt * noki_matrix[0, i]
            Z[-1] += self.c[-1] * self.dt * noki_matrix[-1, i]
            noki_matrix[1: -1, i] = self.Pinv.solve(Z)

            if i in obs_idx and (i > 0 or self.prefix_ko):
                # 敲出观察时点如果敲出，则重新赋值
                obs_id = np.where(obs_idx == i)[0][0]
                ko_ids = np.where(S_grid >= ko_barriers[obs_id])
                noki_matrix[ko_ids, i] = notional * (ko_coupons[obs_id] - swap_coupons[obs_id] + margin_rate
                                                     + self.enhanced_payment(S_grid[ko_ids]))
                if_pay_phoenix_coupon = S_grid[1:-1] >= self.phoenix_barriers[obs_id]
                digital_coupons = notional * phoenix_coupons[obs_id] * if_pay_phoenix_coupon
                noki_matrix[1:-1, i] += digital_coupons

        self.S_grid, self.T_grid = S_grid, T_grid
        return S_grid, noki_matrix, noki_matrix, next_ko_info

