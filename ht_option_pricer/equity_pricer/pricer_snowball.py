from ht_option_pricer.base_function.base_pricer_snowball import *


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
            val_date,                   # 估值日期
            end_date,                   # 到期日
            notional,                   # 名义本金
            spot,                       # 当前标的价格
            s0,                         # 标的入场价格
            ko_barriers,                # 敲出障碍边界（数组）
            ko_obs_dates,               # 敲出观察日（数组）
            vol,                        # 波动率
            r,                          # 无风险利率
            q,                          # 红利
            margin_rate,                # 保证金率
            ko_coupons,                 # 敲出票息（数组），该票息为绝对票息，非年化
            no_ko_coupon,               # 未敲出的红利票息， 绝对票息，非年化
            fixed_swap_coupons,         # 互换票息（数组），绝对票息，非年化
            ki_flag,                    # 是否已经敲入
            ki_barrier,                 # 敲入边界
            ki_put_multiplier,          # 敲入后的看跌期权参与率（一般为-1）
            ki_put_upper_strike,        # KIPut 上执行价
            ki_put_lower_strike,        # KIPut 下执行价
            year_base,                  # 每年的天数， 交易日算一般定为245
            enhanced_call_strike,       # 增强雪球看涨期权的执行价
            enhanced_call_multiplier,   # 增强雪球看涨期权的参与率
            phoenix_coupons,            # 凤凰票息（数组），绝对票息非年化
            phoenix_barriers,           # 凤凰票息的判断边界（数组）
            time_steps_per_day=1,       # 网格点每日切分的个数，一般定为1
            s_step_N=800,               # 网格点在价格grid上切分的个数，默认800
            cal_vega=True,              # 是否计算Vega
            cal_rho=True,               # 是否计算Rho
            cal_phi=True,               # 是否计算Phi
            prefix_ko=True,             # 是否考虑今天的敲出观察事件
            prefix_ki=True              # 是否考虑当前价格已经敲入
    ):
        super().__init__()
        self.val_date = val_date if val_date <= end_date else end_date
        self.end_date = end_date
        self.notional = notional
        self.spot = spot
        self.s0 = s0
        self.KO_barriers = ko_barriers
        self.KO_obs_dates = ko_obs_dates
        self.vol = vol
        self.r = r
        self.q = q
        self.margin_rate = margin_rate
        self.KOCoupons = ko_coupons
        self.NoKOCoupon = no_ko_coupon
        self.FixedSwapCoupons = fixed_swap_coupons
        self.obs_year_base = year_base
        self.ki_flag = ki_flag
        self.KI_barrier = ki_barrier
        self.KIPut_Multiplier = ki_put_multiplier
        self.KIPut_UpperStrike = ki_put_upper_strike
        self.KIPut_LowerStrike = ki_put_lower_strike
        self.EnhancedCallStrike = enhanced_call_strike
        self.EnhancedCallMultiplier = enhanced_call_multiplier
        self.phoenix_coupons = phoenix_coupons
        self.phoenix_barriers = phoenix_barriers
        self.TimeStepsPerDay = time_steps_per_day
        self.s_step_N = s_step_N
        self.prefix_ko = prefix_ko
        self.prefix_ki = prefix_ki

        self.Sgrid, self.ki_matrix, self.noki_matrix, self.NextKOInfo = self.calculate_pvMatrix()

        if cal_vega:
            self.PVTable_VolUp_KI, self.PVTable_VolUp_NOKI = self.calculate_pvMatrix_VolUp()
        else:
            self.PVTable_VolUp_KI, self.PVTable_VolUp_NOKI = self.ki_matrix, self.noki_matrix  # 不计算vega， vega = 0

        if cal_rho:
            self.PVTable_IRUp_KI, self.PVTable_IRUp_NOKI = self.calculate_pvMatrix_IRUp()
        else:
            self.PVTable_IRUp_KI, self.PVTable_IRUp_NOKI = self.ki_matrix, self.noki_matrix  # 不计算rho， rho = 0

        if cal_phi:
            self.PVTable_qUp_KI, self.PVTable_qUp_NOKI = self.calculate_pvMatrix_qUp()
        else:
            self.PVTable_qUp_KI, self.PVTable_qUp_NOKI = self.ki_matrix, self.noki_matrix  # 不计算rho， rho = 0

    def expiry_payment(self, spot):
        return self.KIPut_Multiplier * (max(self.KIPut_UpperStrike - spot, 0) - max(self.KIPut_LowerStrike - spot, 0)) * self.notional / self.s0

    def calculate_pvMatrix(self):

        s0 = self.s0
        notional = self.notional
        margin_rate = self.margin_rate
        enhanced_multiplier = self.EnhancedCallMultiplier
        enhanced_strike = self.EnhancedCallStrike
        val_date = self.val_date

        t_max = (self.end_date - val_date) / self.obs_year_base
        tGridsPerDay = self.TimeStepsPerDay
        t_step_M = int((self.end_date - val_date) * tGridsPerDay)  # 时间维度切分个数 observe at each trading day
        dt = t_max / t_step_M if t_step_M > 0 else 0
        T_grid = np.array([i * dt for i in range(0, t_step_M + 1, 1)])

        s_max = 2 * s0
        s_step_N = self.s_step_N  # 空间维度切分个数
        ds = s_max / s_step_N
        S_grid = np.array([j * ds for j in range(0, s_step_N + 1, 1)])

        numOfObs = (self.KO_obs_dates >= val_date).sum()
        obsDates = self.KO_obs_dates[-numOfObs:]
        koBarriers = self.KO_barriers[-numOfObs:]
        koCoupons = self.KOCoupons[-numOfObs:]
        swapCoupons = self.FixedSwapCoupons[-numOfObs:]
        phoenix_coupons = self.phoenix_coupons[-numOfObs:]
        phoenix_barriers = self.phoenix_barriers[-numOfObs:]
        next_coupon = koCoupons[0] + phoenix_coupons[0] - swapCoupons[0]
        nextKOPay = notional * (next_coupon + enhanced_multiplier * max(self.spot - enhanced_strike, 0) / s0)
        no_kiko_pay = notional * (self.NoKOCoupon - swapCoupons[0])
        nextKOInfo = [obsDates[0] - val_date, koBarriers[0], next_coupon, enhanced_multiplier, nextKOPay, no_kiko_pay]
        obs_idx = (obsDates - val_date) * tGridsPerDay

        pvMatrixKI = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)  # option value matrix,已经敲入的情况
        pvMatrixNoKI = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)  # option value matrix,没有敲入的情况

        # 终值条件
        for j in range(0, s_step_N + 1):
            if S_grid[j] >= koBarriers[-1]:
                pvMatrixKI[j, t_step_M] = notional * (koCoupons[-1] - swapCoupons[-1] + margin_rate +
                                                      enhanced_multiplier * max(S_grid[j] - enhanced_strike, 0) / s0)
                pvMatrixNoKI[j, t_step_M] = pvMatrixKI[j, t_step_M]
            elif S_grid[j] > self.KI_barrier:
                pvMatrixKI[j, t_step_M] = self.expiry_payment(S_grid[j]) + notional * (margin_rate - swapCoupons[-1])
                pvMatrixNoKI[j, t_step_M] = notional * (self.NoKOCoupon - swapCoupons[-1] + margin_rate)
            else:
                pvMatrixKI[j, t_step_M] = self.expiry_payment(S_grid[j]) + notional * (margin_rate - swapCoupons[-1])
                pvMatrixNoKI[j, t_step_M] = pvMatrixKI[j, t_step_M]

            if S_grid[j] >= phoenix_barriers[-1]:
                pvMatrixKI[j, t_step_M] += notional * phoenix_coupons[-1]
                pvMatrixNoKI[j, t_step_M] += notional * phoenix_coupons[-1]

        # 下边界条件
        for i in range(0, t_step_M):
            pvMatrixKI[0, i] = (self.expiry_payment(S_grid[0]) + notional * (margin_rate - swapCoupons[-1])
                                ) * np.exp(-self.r * (T_grid[-1] - T_grid[i]))

            if min(phoenix_coupons) > 0.0:
                for k in range(0, len(obs_idx)):
                    if i <= obs_idx[k]:
                        fixedCpnVal = 0.0
                        for j in range(k, len(obs_idx)):
                            if S_grid[0] >= phoenix_barriers[j]:
                                fixedCpnVal += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                        pvMatrixKI[0, i] += fixedCpnVal
                        break
        pvMatrixNoKI[0, :] = pvMatrixKI[0, :]

        # 上边界条件
        for i in range(0, t_step_M):
            for k in range(0, len(obs_idx)):
                if i <= obs_idx[k] and S_grid[-1] >= koBarriers[k]:
                    pvMatrixNoKI[-1, i] = (notional * (koCoupons[k] - swapCoupons[k] + margin_rate + phoenix_coupons[k] + enhanced_multiplier *
                                                       max(S_grid[-1] * np.exp((self.r - self.q) * (T_grid[obs_idx[k]] - T_grid[i]))
                                                           - self.EnhancedCallStrike, 0) / s0)
                                           ) * np.exp(-self.r * (T_grid[obs_idx[k]] - T_grid[i]))
                    break
        pvMatrixKI[-1, :] = pvMatrixNoKI[-1, :]

        # 【有限差分法】 隐式方法: theta = 1, C-N方法: theta = 0.5
        J = np.arange(1, s_step_N, 1)
        a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1], format='csc')
        Q = sp.eye(len(S_grid) - 2)
        P = Q - dt * A
        Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

        Sgrid_KiID = np.where(S_grid <= self.KI_barrier)

        for i in range(t_step_M - 1, -1, -1):

            Z_KI = pvMatrixKI[1: -1, i + 1].copy()
            Z_KI[0] += a[0] * dt * pvMatrixKI[0, i]
            Z_KI[-1] += c[-1] * dt * pvMatrixKI[-1, i]
            pvMatrixKI[1: -1, i] = Pinv.solve(Z_KI)

            Z_NoKI = pvMatrixNoKI[1: -1, i + 1].copy()
            Z_NoKI[0] += a[0] * dt * pvMatrixNoKI[0, i]
            Z_NoKI[-1] += c[-1] * dt * pvMatrixNoKI[-1, i]
            pvMatrixNoKI[1: -1, i] = Pinv.solve(Z_NoKI)

            if i in obs_idx and (i > 0 or self.prefix_ko):
                # 敲出观察时点如果敲出，则重新赋值
                obsID = np.where(obs_idx == i)[0][0]
                Sgrid_KoID = np.where(S_grid >= koBarriers[obsID])
                pvMatrixNoKI[Sgrid_KoID, i] = notional * (koCoupons[obsID] - swapCoupons[obsID] + margin_rate +
                                                          enhanced_multiplier * np.maximum(S_grid[Sgrid_KoID] - enhanced_strike, 0) / s0)
                pvMatrixKI[Sgrid_KoID, i] = pvMatrixNoKI[Sgrid_KoID, i]
                ifPayCoupon = S_grid[1:-1] >= phoenix_barriers[obsID]
                digitalCoupons = notional * phoenix_coupons[obsID] * ifPayCoupon
                pvMatrixKI[1:-1, i] += digitalCoupons
                pvMatrixNoKI[1:-1, i] += digitalCoupons

            if (t_step_M - i) % tGridsPerDay == 0:
                pvMatrixNoKI[Sgrid_KiID, i] = pvMatrixKI[Sgrid_KiID, i]

        self.S_grid, self.T_grid = S_grid, T_grid
        return S_grid, pvMatrixKI, pvMatrixNoKI, nextKOInfo


if __name__ == "__main__":
    tradingDaysPerPeriod = 20  # 观察频率
    obs_year_base = 245  # 观察日的年化系数

    endPeriod = 24  # 总期数
    lockedPeriod = 1  # 锁定期（即第一个观察期）
    lockedPeriod = max(lockedPeriod, 1)
    obs_num = endPeriod - lockedPeriod + 1

    start_date = 0  # 起始日
    end_date = tradingDaysPerPeriod * endPeriod  # 到期观察日

    val_date = start_date + 150
    s0 = 100  # 标的入场价格
    s = s0  # 标的当前价格
    notional = 2e6
    amount = notional / s0

    KO_barriers = 103 * np.ones(obs_num)
    KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(lockedPeriod, obs_num + 1)])  # 敲出观察日

    KOCoupon = 0.05  # 敲出票息
    KOCoupons = np.array([KOCoupon * (KO_obs_dates[j] - start_date) / 240 for j in range(0, obs_num)])

    NoKOCoupon = KOCoupons[-1]  # 未敲出票息
    FixedSwapCoupon = 0.0  # 互换的固定年化利息
    FixedSwapCoupons = np.array([FixedSwapCoupon * (KO_obs_dates[j] - start_date) / 240 for j in range(0, obs_num)])

    alreadyKI = False
    KI_barrier = 65
    KIPut_Multiplier = -1
    KIPut_UpperStrike = s0
    KIPut_LowerStrike = KI_barrier

    # 增强雪球参数
    enhancedCallStrike = s0
    enhancedCallMultiplier = 0.75

    # 凤凰参数
    phoenixCoupons = 0. * np.ones(obs_num)
    phoenixBarriers = 0 * np.ones(obs_num)

    vol = 0.2
    r = 0.03
    q = 0.087
    marginRate = 0.3

    model = Snowball(
        val_date=val_date,
        end_date=end_date,
        notional=notional,
        spot=s,
        s0=s0,
        ko_barriers=KO_barriers,
        ko_obs_dates=KO_obs_dates,
        vol=vol,
        r=r,
        q=q,
        margin_rate=marginRate,
        ko_coupons=KOCoupons,
        no_ko_coupon=NoKOCoupon,
        fixed_swap_coupons=FixedSwapCoupons,
        ki_flag=alreadyKI,
        ki_barrier=KI_barrier,
        ki_put_multiplier=KIPut_Multiplier,
        ki_put_upper_strike=KIPut_UpperStrike,
        ki_put_lower_strike=KIPut_LowerStrike,
        year_base=obs_year_base,
        enhanced_call_strike=enhancedCallStrike,
        enhanced_call_multiplier=enhancedCallMultiplier,
        phoenix_coupons=phoenixCoupons,
        phoenix_barriers=phoenixBarriers
    )

    print(model.get_pv())
    print(model.get_delta())
    print(model.get_delta_gamma()[0])
    print(model.get_delta_gamma()[1])
    print(model.get_vega())
    print(model.get_theta())
    print(model.get_rho())
    print(model.get_phi())
    print(model.get_dddt())
    g = model.get_greeks()
    print(model.ko_info())
