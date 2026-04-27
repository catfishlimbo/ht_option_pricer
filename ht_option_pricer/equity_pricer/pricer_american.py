import numpy as np
import scipy.sparse as sp
from ht_option_pricer.base_function.base_pricer_fd import BasePricerFD


class American(BasePricerFD):

    def __init__(
            self,
            val_date,       # 估值日
            end_date,       # 到期日
            option_type,    # 期权类型：'c'/'p'
            spot,           # 标的现价
            strike,         # 执行价
            r,              # 无风险利率
            q,              # 股息率
            vol,            # 波动率
            cal_vega=True,  # 构建模型时是否计算vega
            cal_rho=True,   # 构建模型时是否计算rho
            cal_phi=True,   # 构建模型时是否计算phi
            year_base=245   # 年化天数，交易日
    ):
        super().__init__()
        self.option_type = option_type
        self.val_date = val_date
        self.end_date = end_date
        self.spot = spot
        self.strike = strike
        self.r = r
        self.q = q
        self.vol = vol
        self.year_base = year_base
        self.s_step_N = 800
        self.step_per_day = 1
        sgrid, PVTable = self.calculate_pvMatrix()
        self.Sgrid = sgrid
        self.PVTable = PVTable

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

    def calculate_pvMatrix(self):
        val_date = self.val_date
        end_date = self.end_date
        spot = self.spot
        strike = self.strike
        r = self.r
        q = self.q
        vol = self.vol
        obs_year_base = self.year_base
        option_type = self.option_type
        s_step_N = self.s_step_N

        s_max = 2 * max(spot, strike)
        ds = s_max / s_step_N
        t_max = (end_date - val_date) / obs_year_base
        t_step_M = int((end_date - val_date) * self.step_per_day)
        dt = t_max / t_step_M if t_step_M > 0 else 0
        S_grid = np.array([j * ds for j in range(0, s_step_N + 1, 1)])

        """有限差分法：隐式方法:theta =1,    C-N 方法: theta = 0.5  """
        J = np.arange(1, s_step_N, 1)
        a = 0.5 * ((vol * J) ** 2 - (r - q) * J)
        b = -(vol * J) ** 2 - r
        c = 0.5 * ((vol * J) ** 2 + (r - q) * J)

        theta = 1
        A = sp.diags([a[1:], b, c[:-1]], [-1, 0, 1]).toarray()
        I = np.eye(len(S_grid) - 2)
        Q = I + (1 - theta) * dt * A
        P = I - theta * dt * A
        Pinv = np.linalg.inv(P)

        pvMatrix = np.zeros([s_step_N + 1, t_step_M + 1], dtype=float)
        if option_type == 'c':
            pvMatrix[1: -1, t_step_M] = np.maximum(np.array(S_grid[1:-1]) - strike, 0)
        else:
            pvMatrix[1: -1, t_step_M] = np.maximum(strike - np.array(S_grid[1:-1]), 0)
        for i in range(t_step_M - 1, -1, -1):
            Z_KI = np.dot(Q, pvMatrix[1: -1, i + 1])
            Z_KI[0] += theta * a[0] * dt * pvMatrix[0, i] + (1 - theta) * a[0] * dt * pvMatrix[0, i + 1]
            Z_KI[-1] += theta * c[-1] * dt * pvMatrix[-1, i] + (1 - theta) * c[-1] * dt * pvMatrix[-1, i + 1]
            if option_type == 'c':
                pvMatrix[1: -1, i] = np.maximum(np.dot(Pinv, Z_KI), np.maximum(np.array(S_grid[1:-1]) - strike, 0))
            else:
                pvMatrix[1: -1, i] = np.maximum(np.dot(Pinv, Z_KI), np.maximum(np.array(strike - S_grid[1:-1]), 0))
        return S_grid, pvMatrix[:, 0:2]

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.PVTable[:, 0])


if __name__ == '__main__':
    model = American(
        option_type='c',
        spot=100,
        strike=100,
        r=0.08,
        q=0.12,
        val_date=220,
        end_date=245,
        vol=0.2,
    )
    pv = model.get_pv()
    greeks = model.get_greeks()
