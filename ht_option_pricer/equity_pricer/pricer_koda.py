from ht_option_pricer.base_function.base_pricer_fd import *


class KODA(BasePricerFD):

    """
        带保股期的看涨累计期权：KODA
        考虑当日是否已经转股结算的估值
        已经累到个股票头寸盈亏一并计入该期权
    """

    def __init__(
            self,
            spot,               # 标的现价
            vol,                # 波动率
            r,                  # 无风险利率
            q,                  # 股息率
            strike,             # 执行价格
            barrier1,           # 障碍价格
            rebate1,            # 敲出收益1
            multiplier1,        # option leg1: barrier乘数
            multiplier2,        # option leg2: vanilla乘数
            val_date,           # 估值日
            acc_start_date,     # 累计观察起始日期
            last_guard_date,    # 最后一个有保障累计头寸的日期（保股期）
            end_date,           # 到期日
            year_base,          # 年化天数，一般=245
            acc_amount,         # 已转股份数
            closed_amount,      # 已平仓份数
            is_settled,         # 今日是否已转股
            is_ko_stop=True,    # True: 敲出后整个合约终止；False: 敲出后继续观察
            already_ko=False,
            cal_vega=True,
            cal_rho=True,
            cal_phi=True
    ):
        super().__init__()
        self.spot = spot
        self.vol = vol
        self.r = r
        self.q = q
        self.strike1 = strike
        self.barrier1 = barrier1
        self.strike2 = strike
        self.rebate1 = rebate1
        self.multiplier1 = multiplier1
        self.multiplier2 = multiplier2
        self.val_date = val_date
        self.accStartDate = acc_start_date
        self.lastGuarAccDate = last_guard_date
        self.end_date = end_date
        self.year_base = year_base
        self.isKOStop = is_ko_stop
        self.alreadyKO = already_ko
        self.accumulatedAmount = acc_amount
        self.closedAmount = closed_amount
        self.isSettledToday = is_settled

        self.TimeStepsPerDay = 1

        sgrid, PVTable = self.calculate_pvMatrix()
        self.Sgrid = sgrid
        self.PVTable = PVTable
        if cal_vega:
            self.PVTable_VolUp = self.calculate_pvMatrix_VolUp()
        else:
            self.PVTable_VolUp = PVTable  # 不计算vega， vega = 0

        if cal_rho:
            self.PVTable_IRUp = self.calculate_pvMatrix_IRUp()
        else:
            self.PVTable_IRUp = PVTable  # 不计算rho， rho = 0

        if cal_phi:
            self.PVTable_qUp = self.calculate_pvMatrix_qUp()
        else:
            self.PVTable_qUp = PVTable  # 不计算phi， phi = 0

    # 每日对应的赔付
    def payOff(self, spot, guaranteed=False):
        if spot > self.barrier1 and not guaranteed:
            return self.rebate1
        else:
            return self.multiplier1 * max(spot - self.strike1, 0) + self.multiplier2 * max(self.strike2 - spot, 0)

    def calculate_pvMatrix(self):

        if self.val_date > self.end_date:
            raise ValueError('Valuation date can not be later than end date!')

        s_max = 2 * self.strike1
        s_step_N = 800  # 空间维度切分个数

        if self.alreadyKO:
            t_step_M = self.lastGuarAccDate - self.val_date
        else:
            t_step_M = self.end_date - self.val_date

        t_max = t_step_M / self.year_base

        ds = s_max / s_step_N
        dt = t_max / t_step_M if t_step_M > 0 else 0

        S_grid = np.array([j * ds for j in range(0, s_step_N + 1, 1)])
        if t_step_M < 0:
            return S_grid, np.zeros([s_step_N + 1, self.TimeStepsPerDay + 1])
        else:
            T_grid = np.array([i * dt for i in range(0, t_step_M + 1, 1)])

        firstAccDate = max(self.val_date, self.accStartDate)
        accStartId = firstAccDate - self.val_date
        guarAccDates = np.arange(firstAccDate, self.lastGuarAccDate + 1, 1)
        guarAccDatesIdx = guarAccDates - self.val_date

        pvMatrixNoKO = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)
        # 终值条件:
        if t_step_M in guarAccDatesIdx:
            for j in range(0, s_step_N + 1):
                pvMatrixNoKO[j, t_step_M] = self.payOff(S_grid[j], guaranteed=True)
        else:
            for j in range(0, s_step_N + 1):
                pvMatrixNoKO[j, t_step_M] = self.payOff(S_grid[j], guaranteed=False)

        # 下边界条件
        for i in range(0, t_step_M + 1):
            temp = 0
            for j in range(max(i, accStartId), t_step_M + 1):
                temp += self.payOff(S_grid[0] * np.exp((self.r - self.q) * (T_grid[j] - T_grid[i]))) * np.exp(
                    -self.r * (T_grid[j] - T_grid[i]))
            pvMatrixNoKO[0, i] = temp

        # 上边界条件
        for i in range(0, t_step_M + 1):
            temp = 0
            for j in range(max(i, accStartId), t_step_M + 1):
                if j in guarAccDatesIdx:
                    dailyPay = self.payOff(S_grid[-1] * np.exp((self.r - self.q) * (T_grid[j] - T_grid[i])),
                                           guaranteed=True)
                else:
                    dailyPay = self.payOff(S_grid[-1] * np.exp((self.r - self.q) * (T_grid[j] - T_grid[i])),
                                           guaranteed=False)
                temp += dailyPay * np.exp(-self.r * (T_grid[j] - T_grid[i]))
            pvMatrixNoKO[-1, i] = temp

        pvMatrixKO = copy.deepcopy(pvMatrixNoKO)

        if guarAccDatesIdx.size > 0 and t_step_M > guarAccDatesIdx[-1]:
            pvMatrixKO[:, -1] = 0.0
            pvMatrixKO[:, guarAccDatesIdx[-1] + 1:] = 0.0

        if t_step_M <= 0:
            pvMatrix = pvMatrixNoKO
        else:

            """有限差分法：隐式方法:theta =1,    C-N 方法: theta = 0.5  """
            J = np.arange(1, s_step_N, 1)
            a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
            b = -(self.vol * J) ** 2 - self.r
            c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

            theta = 1
            A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1]).toarray()
            I = np.eye(len(S_grid) - 2)
            Q = I + (1 - theta) * dt * A
            P = I - theta * dt * A
            Pinv = np.linalg.inv(P)

            for i in range(t_step_M - 1, -1, -1):
                Z_NoKO = np.dot(Q, pvMatrixNoKO[1: -1, i + 1])
                Z_NoKO[0] += theta * a[0] * dt * pvMatrixNoKO[0, i] + (1 - theta) * a[0] * dt * pvMatrixNoKO[0, i + 1]
                Z_NoKO[-1] += theta * c[-1] * dt * pvMatrixNoKO[-1, i] + (1 - theta) * c[-1] * dt * pvMatrixNoKO[
                    -1, i + 1]

                pvMatrixNoKO[1: -1, i] = np.dot(Pinv, Z_NoKO)

                if i in guarAccDatesIdx:
                    Z_KO = np.dot(Q, pvMatrixKO[1: -1, i + 1])
                    Z_KO[0] += theta * a[0] * dt * pvMatrixKO[0, i] + (1 - theta) * a[0] * dt * pvMatrixKO[0, i + 1]
                    Z_KO[-1] += theta * c[-1] * dt * pvMatrixKO[-1, i] + (1 - theta) * c[-1] * dt * pvMatrixKO[
                        -1, i + 1]
                    pvMatrixKO[1: -1, i] = np.dot(Pinv, Z_KO)

                    for j in range(1, s_step_N):
                        pvMatrixKO[j, i] += self.payOff(S_grid[j], guaranteed=True)
                        if S_grid[j] < self.barrier1:
                            pvMatrixNoKO[j, i] += self.payOff(S_grid[j], guaranteed=True)
                        else:
                            pvMatrixNoKO[j, i] = pvMatrixKO[j, i]
                else:
                    for j in range(1, s_step_N):
                        if self.isKOStop and S_grid[j] >= self.barrier1:
                            pvMatrixNoKO[j, i] = self.rebate1
                        else:
                            pvMatrixNoKO[j, i] += self.payOff(S_grid[j], guaranteed=False)

            pvMatrix = pvMatrixNoKO

        # 加上转股后远期持仓部分的盈亏
        forwardPNLMatrix = (S_grid - self.strike1) * (self.accumulatedAmount - self.closedAmount)
        if t_step_M <= 0:
            pvMatrix[:, 0] += forwardPNLMatrix
        else:
            pvMatrix[:, 0] += forwardPNLMatrix
            pvMatrix[:, 1] += forwardPNLMatrix

        # 当天已经转股结算的扣除当天已经转股部分盈亏
        if self.isSettledToday:
            pnlSettledToday = np.zeros(s_step_N + 1, dtype=float)
            if 0 in guarAccDatesIdx:
                for j in range(0, s_step_N + 1):
                    pnlSettledToday[j] = self.payOff(S_grid[j], guaranteed=True)
            else:
                for j in range(0, s_step_N + 1):
                    pnlSettledToday[j] = self.payOff(S_grid[j], guaranteed=False)
            pvMatrix[:, 0] -= pnlSettledToday

        if t_step_M <= 0:
            return S_grid, pvMatrix
        else:
            return S_grid, pvMatrix[:, 0:2]

    def get_theta(self, spot=None):
        spot = self.spot if spot is None else spot
        if self.val_date >= self.end_date:
            return 0.0
        else:
            pvTomorrow = np.interp(spot, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            if not self.isSettledToday:
                if self.val_date <= self.lastGuarAccDate:
                    paymentToday = self.payOff(spot, guaranteed=True)
                else:
                    paymentToday = self.payOff(spot, guaranteed=False)
            else:
                paymentToday = 0
            return pvTomorrow + paymentToday - self.get_pv(spot)

    def get_greeks(self, spot=None):
        spot = self.spot if spot is None else spot
        greeks = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0, 'rho': 0, 'phi': 0, 'dddt': 0}

        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pv = self.get_pv(spot)
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        greeks['delta'] = (pvUp - pvDown) / (2 * ds)

        greeks['gamma'] = (pvUp + pvDown - 2 * pv) / (ds * ds)

        greeks['vega'] = np.interp(spot, self.Sgrid, self.PVTable_VolUp[:, 0]) - pv

        if self.val_date >= self.end_date:
            greeks['theta'] = 0.0
        else:
            pvTomorrow = np.interp(spot, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            if not self.isSettledToday:
                if self.val_date <= self.lastGuarAccDate:
                    paymentToday = self.payOff(spot, guaranteed=True)
                else:
                    paymentToday = self.payOff(spot, guaranteed=False)
            else:
                paymentToday = 0
            greeks['theta'] = pvTomorrow + paymentToday - self.get_pv(spot)

        greeks['rho'] = np.interp(spot, self.Sgrid, self.PVTable_IRUp[:, 0]) - pv

        greeks['phi'] = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - pv

        return greeks

    # 维持保证金的计算
    def get_margin(self, marginRate, spot=None, clientLongShortFlag="buy"):
        spot = self.spot if spot is None else spot
        if clientLongShortFlag == "buy":
            return -self.get_pv(spot * (1 - marginRate))
        else:
            return self.get_pv(spot * (1 + marginRate))


if __name__ == '__main__':
    '''
    参数说明：
    - 参与率1为障碍期权参与率
    - 参与率2为vanilla put参与率
    long: 参与率>0, short: 参与率<0
    '''
    spot = 100
    model = KODA(
        spot=spot,
        vol=0.34,
        r=0.03,
        q=0,
        strike=83,
        barrier1=103,
        rebate1=0,
        multiplier1=1,
        multiplier2=-2,
        val_date=0,
        acc_start_date=0,
        last_guard_date=20,
        end_date=245,
        year_base=245,
        acc_amount=0,
        closed_amount=0,
        is_settled=True
    )
    pv = model.get_pv()
    greeks = model.get_greeks()
    t = model.get_theta()
