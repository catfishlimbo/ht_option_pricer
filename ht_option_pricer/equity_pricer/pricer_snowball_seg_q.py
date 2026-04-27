from ht_option_pricer.base_function.base_pricer_snowball import *


class SnowballSegmentQ(BasePricerSnowball):

    """
    雪球类期权的分段贴水定价模型，可支持如下结构：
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
            futures_price,              # 期货价格 [F1, F2, F3, F4]
            delivery_days,              # 距交割日天数 [DAY1, DAY2, DAY3, DAY4]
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
        self.q_array = None
        self.f1, self.f2, self.f3, self.f4 = futures_price
        self.delivery_days = delivery_days
        self.margin_rate = margin_rate
        self.KOCoupons = ko_coupons
        self.NoKOCoupon = no_ko_coupon
        self.FixedSwapCoupons = fixed_swap_coupons
        self.year_base = year_base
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

        self.q_origin = self.cal_q()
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

    # 处理分段贴水
    def cal_q(self, f4_price=None):
        spot = self.spot
        r = self.r
        year_base = self.year_base
        f4_price = f4_price if f4_price else self.f4
        delivery_days = self.delivery_days
        futures_price = np.array([self.f1, self.f2, self.f3, self.f4])
        day_n = 240
        future_n = spot * np.exp((r - self.q) * day_n / year_base)

        price_list = np.concatenate((np.array([spot]), np.array(futures_price)))
        day_list = np.concatenate((np.array([0]), np.array(delivery_days))).astype(int)
        q_list = r - np.diff(np.log(price_list)) / (np.diff(day_list) / year_base)
        q_n = r - np.log(future_n / f4_price) / ((day_n - delivery_days[-1]) / year_base)
        q_array = np.ones(self.end_date - self.val_date) * np.nan
        for i in range(1, len(day_list)):
            q_array[day_list[i - 1]: day_list[i]] = q_list[i - 1]
        q_array[np.where(np.isnan(q_array))] = q_n

        return q_array

    def expiry_payment(self, spot):
        return self.KIPut_Multiplier * (max(self.KIPut_UpperStrike - spot, 0) - max(self.KIPut_LowerStrike - spot, 0)) * self.notional / self.s0

    def calculate_pvMatrix(self, f4_price=None, fix_q=True):

        if fix_q:
            self.q_array = self.q_origin
        else:
            self.q_array = self.cal_q(f4_price)

        s0 = self.s0
        notional = self.notional
        margin_rate = self.margin_rate
        enhanced_multiplier = self.EnhancedCallMultiplier
        enhanced_strike = self.EnhancedCallStrike
        val_date = self.val_date
        phoenix_coupons = self.phoenix_coupons

        t_max = (self.end_date - val_date) / self.year_base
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
        nextKOPay = notional * (koCoupons[0] - swapCoupons[0] + enhanced_multiplier * max(self.spot - enhanced_strike, 0) / s0)
        no_kiko_pay = notional * (self.NoKOCoupon - swapCoupons[0])
        nextKOInfo = [obsDates[0] - val_date, koBarriers[0], koCoupons[0] - swapCoupons[0], enhanced_multiplier, nextKOPay, no_kiko_pay]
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

            if S_grid[j] >= self.phoenix_barriers[-1]:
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
                            if S_grid[0] >= self.phoenix_barriers[j]:
                                fixedCpnVal += notional * phoenix_coupons[j] * np.exp(-self.r * (T_grid[obs_idx[j]] - T_grid[i]))
                        pvMatrixKI[0, i] += fixedCpnVal
                        break
        pvMatrixNoKI[0, :] = pvMatrixKI[0, :]

        # 上边界条件
        for i in range(0, t_step_M):
            for k in range(0, len(obs_idx)):
                if i <= obs_idx[k] and S_grid[-1] >= koBarriers[k]:
                    pvMatrixNoKI[-1, i] = (notional * (koCoupons[k] - swapCoupons[k] + margin_rate + phoenix_coupons[k] + enhanced_multiplier *
                                                       max(S_grid[-1] * np.exp((self.r - self.q_array[i]) * (T_grid[obs_idx[k]] - T_grid[i]))
                                                           - self.EnhancedCallStrike, 0) / s0)
                                           ) * np.exp(-self.r * (T_grid[obs_idx[k]] - T_grid[i]))
                    break
        pvMatrixKI[-1, :] = pvMatrixNoKI[-1, :]

        """有限差分法：隐式方法:theta =1,    C-N 方法: theta = 0.5  """
        J = np.arange(1, s_step_N, 1)
        b = -(self.vol * J) ** 2 - self.r
        I = sp.eye(len(S_grid) - 2)
        theta = 1

        ki_ids = np.where(S_grid <= self.KI_barrier)
        last_q = None
        for i in range(t_step_M - 1, -1, -1):

            if self.q_array[i] != last_q:
                a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q_array[i]) * J)
                c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q_array[i]) * J)

                A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1], format='csc')
                Q = (I + (1 - theta) * dt * A).toarray()
                P = I - theta * dt * A
                Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

                last_q = self.q_array[i]

            Z_KI = np.dot(Q, pvMatrixKI[1: -1, i + 1])
            Z_KI[0] += theta * a[0] * dt * pvMatrixKI[0, i] + (1 - theta) * a[0] * dt * pvMatrixKI[0, i + 1]
            Z_KI[-1] += theta * c[-1] * dt * pvMatrixKI[-1, i] + (1 - theta) * c[-1] * dt * pvMatrixKI[-1, i + 1]
            pvMatrixKI[1: -1, i] = Pinv.solve(Z_KI)

            Z_NoKI = np.dot(Q, pvMatrixNoKI[1: -1, i + 1])
            Z_NoKI[0] += theta * a[0] * dt * pvMatrixNoKI[0, i] + (1 - theta) * a[0] * dt * pvMatrixNoKI[0, i + 1]
            Z_NoKI[-1] += theta * c[-1] * dt * pvMatrixNoKI[-1, i] + (1 - theta) * c[-1] * dt * pvMatrixNoKI[-1, i + 1]
            pvMatrixNoKI[1: -1, i] = Pinv.solve(Z_NoKI)

            # 敲出观察时点如果敲出，则重新赋值
            if i in obs_idx and (i > 0 or self.prefix_ko):
                obsID = np.where(obs_idx == i)[0][0]
                ko_ids = np.where(S_grid >= koBarriers[obsID])
                pvMatrixNoKI[ko_ids, i] = notional * (koCoupons[obsID] - swapCoupons[obsID] + margin_rate +
                                                      enhanced_multiplier * np.maximum(S_grid[ko_ids] - enhanced_strike, 0) / s0)
                pvMatrixKI[ko_ids, i] = pvMatrixNoKI[ko_ids, i]
                ifPayCoupon = S_grid[1:-1] >= self.phoenix_barriers[obsID]
                digitalCoupons = notional * phoenix_coupons[obsID] * ifPayCoupon
                pvMatrixKI[1:-1, i] += digitalCoupons
                pvMatrixNoKI[1:-1, i] += digitalCoupons

            if (t_step_M - i) % tGridsPerDay == 0:
                pvMatrixNoKI[ki_ids, i] = pvMatrixKI[ki_ids, i]

        return S_grid, pvMatrixKI[:, 0:2], pvMatrixNoKI[:, 0:2], nextKOInfo

    def calculate_pvMatrix_qUp(self):
        q0 = self.q
        self.q = q0 + self.dq               # 变动千1计算关于q的导数
        matrix_q_ki, matrix_q_noki = self.calculate_pvMatrix(fix_q=False)[1: 3]
        self.q = q0
        return matrix_q_ki, matrix_q_noki

    def get_pv(self, spot=None, use_ki=False, f4_price=None, fix_q=True):
        Sgrid, ki_matrix, noki_matrix, nextKOInfo = self.calculate_pvMatrix(f4_price, fix_q)
        spot = self.spot if spot is None else spot
        nextKODay = nextKOInfo[0]
        if nextKODay == 0 and self.prefix_ko and spot >= nextKOInfo[1]:
            return self.s0 * self.margin_rate + nextKOInfo[4]
        else:
            # 当前合约 1)已经敲入状态，2) 未敲入，但prefix_ki=True且现价已敲入；返回KI MATRIX
            if self.ki_flag or (self.prefix_ki and (spot <= self.KI_barrier)) or use_ki:
                return np.interp(spot, Sgrid, ki_matrix[:, 0])
            else:
                return np.interp(spot, Sgrid, noki_matrix[:, 0])

    def get_delta_n(self, n):
        ds = self.spot * self.ds
        futures_price_origin = getattr(self, n)
        f4_price = futures_price_origin if n == 'f4' else None
        setattr(self, n, futures_price_origin + ds)
        pv_up = self.get_pv(f4_price=f4_price, fix_q=False)
        setattr(self, n, futures_price_origin - ds)
        pv_down = self.get_pv(f4_price=f4_price, fix_q=False)
        delta_fn = (pv_up - pv_down) / (2 * ds)
        setattr(self, n, futures_price_origin)
        return delta_fn

    def get_seg_delta(self):
        d1, d2, d3, d4 = [self.get_delta_n(f) for f in ['f1', 'f2', 'f3', 'f4']]
        d_total = d1 + d2 + d3 + d4
        return d_total, d1, d2, d3, d4


if __name__ == "__main__":

    tradingDaysPerPeriod = 20  # 观察频率
    obs_year_base = 240  # 年化天数

    val_date = 0
    endPeriod = obs_num = 24  # 总期数
    lockedPeriod = 1  # 锁定期（即第一个观察期）

    s0 = 5675.81  # 标的入场价格
    s = s0  # 标的当前价格
    notional = 3e6

    ko_barrier = s0
    KOCoupon = 0.1152  # 敲出票息
    alreadyKI = False
    prefix_ki = False
    KI_barrier = s0 * 0.8
    KIPut_Multiplier = -1
    KIPut_UpperStrike = s0
    KIPut_LowerStrike = 0

    # 增强雪球参数
    enhancedCallStrike = s0
    enhancedCallMultiplier = 0.

    # 凤凰参数
    phoenixCoupons = 0.0 * np.ones(obs_num)
    phoenixBarriers = 0 * np.ones(obs_num)

    vol = 0.155
    r = 0.03
    q = 0.103
    marginRate = 0.

    futures = (5664.8, 5635.8, 5606.4, 5519)
    days = np.array((10, 26, 45, 110))

    lockedPeriod = max(lockedPeriod, 1)
    # obs_num = endPeriod - lockedPeriod + 1
    if lockedPeriod == 1:
        lock_barriers = np.array([])
    else:
        lock_barriers = np.array([100 * s0] * (lockedPeriod - 1))
    KO_barriers = np.append(lock_barriers, ko_barrier * np.ones(obs_num - lockedPeriod + 1))

    KO_obs_dates = np.arange(1, endPeriod + 1) * tradingDaysPerPeriod
    end_date = KO_obs_dates[-1]  # 到期观察日

    KOCoupons = KOCoupon * KO_obs_dates / obs_year_base
    NoKOCoupon = KOCoupons[-1]  # 未敲出票息
    FixedSwapCoupon = 0.0  # 互换的固定年化利息
    FixedSwapCoupons = np.array([FixedSwapCoupon * KO_obs_dates[j] / obs_year_base for j in range(0, obs_num)])
    amount = notional / s0

    model = SnowballSegmentQ(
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
        futures_price=futures,
        delivery_days=days,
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

    multiplier = 200
    print('----- 分段贴水 -----')
    print(f"PV is: {model.get_pv()}")
    print(f"Delta: {model.get_delta() / multiplier}")
    print('分段DELTA(手)：', [d / multiplier for d in model.get_seg_delta()])
    print(model.get_greeks())
