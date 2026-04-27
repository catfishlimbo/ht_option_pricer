from ht_option_pricer.base_function.base_pricer_fd_snowball import *


class Snowball(BasePricerSnowball):

    """
    雪球类期权的定价模型，可支持如下结构：
        1. 普通雪球，保底雪球，降敲雪球，双降雪球，早利雪球。
        2. Trigger（绝对票息雪球）
        3. 增强型雪球: enhanced_multiplier > 0
        4. 凤凰：根据phoenix_barriers判断是否再每个敲出观察日赔付票息，phoenix_coupons>0
    """

    def __init__(
            self,
            val_date,                               # 估值日期
            end_date,                               # 到期日
            notional,                               # 名义本金
            spot,                                   # 当前标的价格
            s0,                                     # 标的入场价格
            ko_barriers,                            # 敲出障碍边界（数组）
            ko_obs_dates,                           # 敲出观察日（数组）
            vol,                                    # 波动率
            r,                                      # 无风险利率
            q,                                      # 红利
            margin_rate,                            # 保证金率
            ko_coupons,                             # 敲出票息（数组），绝对票息，非年化
            no_ko_coupon,                           # 未敲出的红利票息，绝对票息，非年化
            fixed_swap_coupons,                     # 互换票息（数组），绝对票息，非年化
            ki_flag,                                # 是否已经敲入
            ki_barrier,                             # 敲入边界
            floor_rate,                             # 保底比例，如最大亏损10%，则floor_rate=0.9
            strike,                                 # 执行价格
            phoenix_coupons,                        # 凤凰票息（数组），绝对票息，非年化
            phoenix_barriers,                       # 凤凰票息的派息价格（数组）
            option_type,                            # 期权类型
            enhanced_multiplier=0,                  # 增强部分参与率，默认=0：不计算增强部分
            enhanced_strike=0,                      # 增强部分执行价，默认=0
            is_ko_frac=False,                       # 敲出后增强收益是否按剩余期数比例折算
            obs_price_list=None,                    # 已过观察日的收盘价格序列，默认为None，不输入则不考虑已派息部分value
            ki_multiplier=1,                        # 敲入杠杆率，默认为1
            year_base=245,                          # 每年的天数，交易日算一般定为245
            s_steps=800,                            # S网格点切分的个数
            time_steps_per_day=1,                   # T网格点每日切分的个数，一般定为1
            cal_vega=True,                          # 是否计算Vega
            cal_rho=True,                           # 是否计算Rho
            cal_phi=True,                           # 是否计算Phi
            prefix_ko=True,                         # 是否考虑今天的敲出观察事件
            prefix_ki=True                          # 是否考虑当前价格已经敲入
    ):
        self.obs_price_list = obs_price_list
        self.paid_phoenix_value = 0
        self.floor_rate = floor_rate
        self.is_ko_frac = is_ko_frac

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
            option_type=option_type,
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
        return np.maximum(
            self.ki_multiplier * np.minimum(self.sign * (spot - self.strike), 0) / self.s0,
            self.floor_rate - 1
        )

    def enhanced_payment(self, spot, idx):
        if self.is_ko_frac:
            ko_frac = self.ko_fraction_array[idx]
        else:
            ko_frac = 1
        return ko_frac * self.enhanced_multiplier * np.maximum(self.sign * (spot - self.enhanced_strike), 0) / self.s0

    def calculate_pv_matrix(self):

        notional = self.notional
        margin_rate = self.margin_rate
        val_date = self.val_date

        T_grid, S_grid = self.calculate_grid()
        s_steps = self.s_steps
        t_steps = self.t_steps
        dt = self.dt

        if self.obs_price_list is not None:
            past_obs_num = len(self.obs_price_list)
            if self.option_type == OptionType.call:
                if_paid_phoenix = self.obs_price_list > self.phoenix_barriers[:past_obs_num]
            else:
                if_paid_phoenix = self.obs_price_list < self.phoenix_barriers[:past_obs_num]
            self.paid_phoenix_value = self.notional * (if_paid_phoenix * self.phoenix_coupons[:past_obs_num]).sum()

        left_obs_num = (self.ko_obs_dates >= val_date).sum()
        obs_dates = self.ko_obs_dates[-left_obs_num:]
        ko_barriers = self.ko_barriers[-left_obs_num:]
        ko_coupons = self.ko_coupons[-left_obs_num:]
        swap_coupons = self.fixed_swap_coupons[-left_obs_num:]
        phoenix_barriers = self.phoenix_barriers[-left_obs_num:]
        phoenix_coupons = self.phoenix_coupons[-left_obs_num:]

        # 敲出比例系数
        len_ko_obs_dates = len(self.ko_obs_dates)
        ko_fraction_array = (np.arange(len_ko_obs_dates, 0, -1) - 1) / len_ko_obs_dates
        self.ko_fraction_array = ko_fraction_array[-left_obs_num:]

        next_ko_coupon = ko_coupons[0] + phoenix_coupons[0] - swap_coupons[0]
        next_ko_pay = notional * (next_ko_coupon + self.enhanced_payment(self.spot, 0))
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

        ki_matrix = np.zeros([s_steps + 1, t_steps + 1], dtype=float)
        noki_matrix = np.zeros([s_steps + 1, t_steps + 1], dtype=float)  

        if self.option_type == OptionType.call:
            # 终值条件
            for j in range(0, s_steps + 1):
                if S_grid[j] >= ko_barriers[-1]:
                    ki_matrix[j, t_steps] = notional * (ko_coupons[-1] - swap_coupons[-1] + margin_rate
                                                        + self.enhanced_payment(S_grid[j], -1))
                    noki_matrix[j, t_steps] = ki_matrix[j, t_steps]
                elif S_grid[j] > self.ki_barrier:
                    ki_matrix[j, t_steps] = notional * (self.ki_payment(S_grid[j]) + margin_rate - swap_coupons[-1])
                    noki_matrix[j, t_steps] = notional * (self.no_ko_coupon - swap_coupons[-1] + margin_rate)
                else:
                    ki_matrix[j, t_steps] = notional * (self.ki_payment(S_grid[j]) + margin_rate - swap_coupons[-1])
                    noki_matrix[j, t_steps] = ki_matrix[j, t_steps]
    
                if S_grid[j] > phoenix_barriers[-1]:
                    ki_matrix[j, t_steps] += notional * phoenix_coupons[-1]
                    noki_matrix[j, t_steps] += notional * phoenix_coupons[-1]
    
            # 下边界条件
            for i in range(0, t_steps):
                ki_matrix[0, i] = (notional * (self.ki_payment(S_grid[0]) + margin_rate - swap_coupons[-1])
                                   ) * np.exp(-self.r * (T_grid[-1] - T_grid[i]))
    
                if min(phoenix_coupons) > 0.0:
                    for k in range(0, len(obs_idx)):
                        if i <= obs_idx[k]:
                            phoenix_value = 0.0
                            for j in range(k, len(obs_idx)):
                                if S_grid[0] > phoenix_barriers[j]:
                                    phoenix_value += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                            ki_matrix[0, i] += phoenix_value
                            break
            noki_matrix[0, :] = ki_matrix[0, :]
    
            # 上边界条件
            for i in range(0, t_steps):
                for k in range(0, len(obs_idx)):
                    if i <= obs_idx[k] and S_grid[-1] >= ko_barriers[k]:
                        noki_matrix[-1, i] = notional * (
                                ko_coupons[k] - swap_coupons[k] + margin_rate + phoenix_coupons[k]
                                + self.enhanced_payment(S_grid[-1] * np.exp((self.r - self.q) * (T_grid[obs_idx[k]] - T_grid[i])), k)
                        )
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
            ki_matrix[-1, :] = noki_matrix[-1, :]

        else:
            # 终值条件
            for j in range(0, s_steps + 1):
                if S_grid[j] <= ko_barriers[-1]:
                    ki_matrix[j, t_steps] = notional * (ko_coupons[-1] - swap_coupons[-1] + margin_rate
                                                        + self.enhanced_payment(S_grid[j], -1))
                    noki_matrix[j, t_steps] = ki_matrix[j, t_steps]
                elif S_grid[j] < self.ki_barrier:
                    ki_matrix[j, t_steps] = notional * (self.ki_payment(S_grid[j]) + margin_rate - swap_coupons[-1])
                    noki_matrix[j, t_steps] = notional * (self.no_ko_coupon - swap_coupons[-1] + margin_rate)
                else:
                    ki_matrix[j, t_steps] = notional * (self.ki_payment(S_grid[j]) + margin_rate - swap_coupons[-1])
                    noki_matrix[j, t_steps] = ki_matrix[j, t_steps]

                if S_grid[j] < phoenix_barriers[-1]:
                    ki_matrix[j, t_steps] += notional * phoenix_coupons[-1]
                    noki_matrix[j, t_steps] += notional * phoenix_coupons[-1]

            # 下边界条件
            for i in range(0, t_steps):
                for k in range(0, len(obs_idx)):
                    if i <= obs_idx[k] and S_grid[0] <= ko_barriers[k]:
                        noki_matrix[0, i] = notional * (
                                ko_coupons[k] - swap_coupons[k] + margin_rate
                                + self.enhanced_payment(S_grid[0] * np.exp((self.r - self.q) * (T_grid[obs_idx[k]] - T_grid[i])), k)
                        ) * np.exp(-self.r * (T_grid[obs_idx[k]] - T_grid[i]))
                        break
                if min(phoenix_coupons) > 0.0:
                    for k in range(0, len(obs_idx)):
                        if i <= obs_idx[k]:
                            phoenix_value = 0.0
                            for j in range(k, len(obs_idx)):
                                if S_grid[0] < phoenix_barriers[j]:
                                    phoenix_value += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                            noki_matrix[0, i] += phoenix_value
                            break
            ki_matrix[0, :] = noki_matrix[0, :]

            # 上边界条件
            for i in range(0, t_steps):
                ki_matrix[-1, i] = notional * (self.ki_payment(S_grid[-1]) + margin_rate - swap_coupons[-1]
                                               ) * np.exp(-self.r * (T_grid[-1] - T_grid[i]))
                if min(phoenix_coupons) > 0.0:
                    for k in range(0, len(obs_idx)):
                        if i <= obs_idx[k]:
                            phoenix_value = 0.0
                            for j in range(k, len(obs_idx)):
                                if S_grid[0] < phoenix_barriers[j]:
                                    phoenix_value += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                            ki_matrix[0, i] += phoenix_value
                            break
            noki_matrix[-1, :] = ki_matrix[-1, :]

        J = np.arange(1, s_steps, 1)
        a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1], format='csc')
        Q = sp.eye(len(S_grid) - 2)
        P = Q - dt * A
        Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

        if self.option_type == OptionType.call:
            ki_ids = np.where(S_grid <= self.ki_barrier)
        else:
            ki_ids = np.where(S_grid >= self.ki_barrier)

        for i in range(t_steps - 1, -1, -1):

            temp = noki_matrix[ki_ids, i + 1].copy()

            if (t_steps - i) % self.TimeStepsPerDay == 0:
                noki_matrix[ki_ids, i + 1] = ki_matrix[ki_ids, i + 1]

            Z_KI = ki_matrix[1: -1, i + 1].copy()
            Z_KI[0] += a[0] * dt * ki_matrix[0, i]
            Z_KI[-1] += c[-1] * dt * ki_matrix[-1, i]
            ki_matrix[1: -1, i] = Pinv.solve(Z_KI)

            Z_NoKI = noki_matrix[1: -1, i + 1].copy()
            Z_NoKI[0] += a[0] * dt * noki_matrix[0, i]
            Z_NoKI[-1] += c[-1] * dt * noki_matrix[-1, i]
            noki_matrix[1: -1, i] = Pinv.solve(Z_NoKI)

            noki_matrix[ki_ids, i + 1] = temp

            if i in obs_idx and (i > 0 or self.prefix_ko):
                # 敲出观察时点如果敲出，则重新赋值
                obs_id = np.where(obs_idx == i)[0][0]
                if self.option_type == OptionType.call:
                    ko_ids = np.where(S_grid >= ko_barriers[obs_id])
                    if_pay_phoenix_coupon = S_grid[1:-1] > phoenix_barriers[obs_id]
                else:
                    ko_ids = np.where(S_grid <= ko_barriers[obs_id])
                    if_pay_phoenix_coupon = S_grid[1:-1] < phoenix_barriers[obs_id]

                noki_matrix[ko_ids, i] = notional * (ko_coupons[obs_id] - swap_coupons[obs_id] + margin_rate
                                                     + self.enhanced_payment(S_grid[ko_ids], obs_id))
                ki_matrix[ko_ids, i] = noki_matrix[ko_ids, i]

                digital_coupons = notional * phoenix_coupons[obs_id] * if_pay_phoenix_coupon
                ki_matrix[1:-1, i] += digital_coupons
                noki_matrix[1:-1, i] += digital_coupons

        ki_matrix = ki_matrix + self.paid_phoenix_value - self.notional * self.margin_rate
        noki_matrix = noki_matrix + self.paid_phoenix_value - self.notional * self.margin_rate

        self.S_grid, self.T_grid = S_grid, T_grid
        return S_grid, ki_matrix, noki_matrix, next_ko_info


