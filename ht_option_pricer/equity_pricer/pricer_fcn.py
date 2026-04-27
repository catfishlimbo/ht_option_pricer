import numpy as np
import scipy.sparse as sp
from ht_option_pricer.base_function.base_pricer_fd import *


# FCN 到期结算，支持一下类型：
# 1. 带敲入的FCN
# 2. 不带敲入的FCN

class FCN(BasePricerFD):

    def __init__(
            self,
            val_date,                   # 估值日期
            end_date,                   # 到期日
            spot,                       # 当前标的价格
            s0,                         # 标的入场价格
            ko_barriers,                # 敲出障碍边界（数组）
            ko_obs_dates,               # 敲出观察日（数组）
            vol,                        # 波动率
            r,                          # 无风险利率
            q,                          # 股息率
            margin_rate,                # 保证金率
            ko_coupons,                 # 敲出票息（数组），该票息为绝对票息，非年化
            no_ko_coupon,               # 未敲出的红利票息， 绝对票息，非年化
            already_ki,                 # 是否已经敲入
            ki_barrier,                 # 敲入边界
            ki_put_multiplier,          # 敲入后的看跌期权参与率（一般为-1）
            ki_put_upper_strike,        # KIPut 上执行价
            ki_put_lower_strike,        # KIPut 下执行价
            year_base,                  # 每年的天数， 交易日算一般定为245
            enhanced_call_strike,       # 增强雪球看涨期权的执行价
            enhanced_call_multiplier,   # 增强雪球看涨期权的参与率
            time_steps_per_day=1,       # 网格点每日切分的个数，一般定为1
            s_step_N=800,               # 网格点价格维度切分的个数
            cal_vega=True,              # 是否计算Vega
            cal_rho=True,               # 是否计算Rho
            cal_phi=True,               # 是否计算Phi
            isPrefixing=True
    ):
        if val_date > end_date:
            raise ValueError('Check: val_date is beyond end_date!')

        super().__init__()
        self.val_date = val_date
        self.end_date = end_date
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
        self.obs_year_base = year_base
        self.alreadyKI = already_ki
        self.KI_barrier = ki_barrier
        self.KIPut_Multiplier = ki_put_multiplier
        self.KIPut_UpperStrike = ki_put_upper_strike
        self.KIPut_LowerStrike = ki_put_lower_strike
        self.EnhancedCallStrike = enhanced_call_strike
        self.EnhancedCallMultiplier = enhanced_call_multiplier
        self.TimeStepsPerDay = time_steps_per_day
        self.s_step_N = s_step_N
        self.isPrefixing = isPrefixing

        sgrid, PVTable, nextKOInfo = self.calculate_pvMatrix()
        self.Sgrid = sgrid
        self.PVTable = PVTable
        self.NextKOInfo = nextKOInfo
        if cal_vega:
            self.PVTable_VolUp = self.calculate_pvMatrix_VolUp()
        else:
            self.PVTable_VolUp = PVTable

        if cal_rho:
            self.PVTable_IRUp = self.calculate_pvMatrix_IRUp()
        else:
            self.PVTable_IRUp = PVTable

        if cal_phi:
            self.PVTable_qUp = self.calculate_pvMatrix_qUp()
        else:
            self.PVTable_qUp = PVTable

    def expiry_payment(self, spot):
        return self.KIPut_Multiplier * (max(self.KIPut_UpperStrike - spot, 0) - max(
            self.KIPut_LowerStrike - spot, 0))

    def calculate_pvMatrix(self):

        val_date = self.val_date

        t_max = (self.end_date - val_date) / self.obs_year_base
        tGridsPerDay = self.TimeStepsPerDay
        t_step_M = int((self.end_date - val_date) * tGridsPerDay)  # 时间维度切分个数 observe at each trading day
        dt = t_max / t_step_M if t_step_M > 0 else 0
        T_grid = np.array([i * dt for i in range(0, t_step_M + 1, 1)])

        s_max = 2 * self.s0
        s_step_N = self.s_step_N  # 空间维度切分个数
        ds = s_max / s_step_N
        S_grid = np.array([j * ds for j in range(0, s_step_N + 1, 1)])

        numOfObs = (self.KO_obs_dates >= val_date).sum()
        obsDates = self.KO_obs_dates[-numOfObs:]
        koBarriers = self.KO_barriers[-numOfObs:]
        koCoupons = self.KOCoupons[-numOfObs:]
        nextKOPay = self.s0 * (koCoupons[0]) + max(self.spot - self.EnhancedCallStrike, 0) * self.EnhancedCallMultiplier
        nextKOInfo = [obsDates[0] - self.val_date, koBarriers[0], koCoupons[0], self.EnhancedCallMultiplier, nextKOPay]
        obs_idx = (obsDates - val_date) * tGridsPerDay

        pvMatrixKI = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)  # option value matrix,已经敲入的情况
        pvMatrixNoKI = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)  # option value matrix,没有敲入的情况

        # 终值条件
        for j in range(0, s_step_N + 1):
            if S_grid[j] >= koBarriers[-1]:
                pvMatrixKI[j, t_step_M] = self.s0 * (koCoupons[-1] + self.margin_rate) + \
                                          self.EnhancedCallMultiplier * max(S_grid[j] - self.EnhancedCallStrike, 0)
                pvMatrixNoKI[j, t_step_M] = pvMatrixKI[j, t_step_M]
            elif S_grid[j] > self.KI_barrier:
                pvMatrixKI[j, t_step_M] = self.expiry_payment(S_grid[j]) + self.s0 * (self.NoKOCoupon + self.margin_rate)
                pvMatrixNoKI[j, t_step_M] = self.s0 * (self.NoKOCoupon + self.margin_rate)
            else:
                pvMatrixKI[j, t_step_M] = self.expiry_payment(S_grid[j]) + self.s0 * (self.NoKOCoupon + self.margin_rate)
                pvMatrixNoKI[j, t_step_M] = pvMatrixKI[j, t_step_M]

        # 下边界条件
        for i in range(0, t_step_M):
            pvMatrixKI[0, i] = (self.expiry_payment(S_grid[0]) + self.s0 * (
                    self.NoKOCoupon + self.margin_rate)) * np.exp(-self.r * (T_grid[-1] - T_grid[i]))
        pvMatrixNoKI[0, :] = pvMatrixKI[0, :]

        # 上边界条件
        for i in range(0, t_step_M):
            for k in range(0, len(obs_idx) + 1):
                if i <= obs_idx[k] and S_grid[-1] >= koBarriers[k]:
                    pvMatrixKI[-1, i] = (self.s0 * (
                            koCoupons[k] + self.margin_rate) + self.EnhancedCallMultiplier * max(
                        S_grid[-1] * np.exp(
                            (self.r - self.q) * (T_grid[obs_idx[k]] - T_grid[i])) - self.EnhancedCallStrike,
                        0)) * np.exp(-self.r * (T_grid[obs_idx[k]] - T_grid[i]))
                    break
        pvMatrixNoKI[-1, :] = pvMatrixKI[-1, :]

        if self.val_date >= self.end_date:
            if self.alreadyKI:
                return S_grid, pvMatrixKI, nextKOInfo
            else:
                return S_grid, pvMatrixNoKI, nextKOInfo

        # 【有限差分法】 隐式方法: theta = 1, C-N方法: theta = 0.5
        J = np.arange(1, s_step_N, 1)
        a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1], format='csc')
        Q = sp.eye(len(S_grid) - 2)
        P = Q - dt * A
        Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

        for i in range(t_step_M - 1, -1, -1):

            Z_KI = pvMatrixKI[1: -1, i + 1]
            Z_KI[0] += a[0] * dt * pvMatrixKI[0, i]
            Z_KI[-1] += c[-1] * dt * pvMatrixKI[-1, i]
            pvMatrixKI[1: -1, i] = Pinv.solve(Z_KI)

            Z_NoKI = pvMatrixNoKI[1: -1, i + 1]
            Z_NoKI[0] += a[0] * dt * pvMatrixNoKI[0, i]
            Z_NoKI[-1] += c[-1] * dt * pvMatrixNoKI[-1, i]
            pvMatrixNoKI[1: -1, i] = Pinv.solve(Z_NoKI)

            if i in obs_idx and (i > 0 or self.isPrefixing):
                # 敲出观察时点如果敲出，则重新赋值
                obsID = np.where(obs_idx == i)[0][0]
                Sgrid_KoID = np.where(S_grid >= koBarriers[obsID])
                pvMatrixNoKI[Sgrid_KoID, i] = self.s0 * (
                        koCoupons[obsID] + self.margin_rate) + self.EnhancedCallMultiplier * np.maximum(
                    S_grid[Sgrid_KoID] - self.EnhancedCallStrike, 0)

                pvMatrixKI[Sgrid_KoID, i] = pvMatrixNoKI[Sgrid_KoID, i]

            if (t_step_M - i) % tGridsPerDay == 0:
                Sgrid_KiID = np.where(S_grid <= self.KI_barrier)
                pvMatrixNoKI[Sgrid_KiID, i] = pvMatrixKI[Sgrid_KiID, i]

        self.S_grid, self.T_grid = S_grid, T_grid
        if self.alreadyKI:
            return S_grid, pvMatrixKI, nextKOInfo
        else:
            return S_grid, pvMatrixNoKI, nextKOInfo

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        # nextKOInfo =  [距离最近观察日天数， 最近的敲出价格， 敲出票息， 增强参与率， 敲出赔付]
        nextKOInfo = self.NextKOInfo
        nextKODay = nextKOInfo[0]
        if nextKODay == 0 and self.isPrefixing and spot >= nextKOInfo[1]:
            return self.s0 * self.margin_rate + nextKOInfo[4]
        else:
            return np.interp(spot, self.Sgrid, self.PVTable[:, 0])


if __name__ == "__main__":
    tradingDaysPerPeriod = 20  # 观察频率
    obs_year_base = 240  # 观察日的年化系数

    endPeriod = 24  # 总期数
    lockedPeriod = 0  # 锁定期（即第一个观察期）
    lockedPeriod = max(lockedPeriod, 1)
    numOfObs = endPeriod - lockedPeriod + 1

    start_date = 0  # 起始日
    end_date = tradingDaysPerPeriod * endPeriod  # 到期观察日

    value_date = start_date
    s0 = 100  # 标的入场价格
    s = s0  # 标的当前价格
    notional = 100
    amount = notional / s0

    KO_barriers = 103 * np.ones(numOfObs)
    KO_obs_dates = np.array([tradingDaysPerPeriod * j for j in range(lockedPeriod, numOfObs + 1)])  # 敲出观察日

    vol = 0.22  # 波动率
    r = 0.03  # 无风险利率
    q = 0.11  # 红利 dividend
    marginRate = 0  # 保证金率
    KOCoupon = 0.1  # 敲出票息
    KOCoupons = np.array([KOCoupon * (KO_obs_dates[j] - start_date) / 240 for j in range(0, numOfObs)])
    NoKOCoupon = KOCoupons[-1]  # 未敲出票息

    alreadyKI = False
    KI_barrier = 75
    KIPut_Multiplier = -1
    KIPut_UpperStrike = 95
    KIPut_LowerStrike = 0

    # 增强雪球参数
    enhancedCallStrike = s0
    enhancedCallMultiplier = 0

    model = FCN(
             value_date,
             end_date,
             s,
             s0,
             KO_barriers,
             KO_obs_dates,
             vol,
             r,
             q,
             marginRate,
             KOCoupons,
             NoKOCoupon,
             alreadyKI,
             KI_barrier,
             KIPut_Multiplier,
             KIPut_UpperStrike,
             KIPut_LowerStrike,
             obs_year_base,
             enhancedCallStrike,
             enhancedCallMultiplier
             )

    pv = model.get_pv()
    greeks = model.get_greeks()
    print(pv)
    print(greeks)


