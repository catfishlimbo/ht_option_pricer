import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix
from ht_option_pricer.protos.protos import *


class BasePricerAcc:

    def __init__(
            self,
            val_date,                               # 估值日期
            end_date,                               # 到期日
            spot,                                   # 当前标的价格
            vol,                                    # 波动率
            r,                                      # 无风险利率
            q,                                      # 红利
            year_base=245,                          # 每年的天数， 交易日算一般定为245
            s_steps=800,                            # S网格点切分的个数
            time_steps_per_day=1,                   # T网格点每日切分的个数，一般定为1
            cal_vega=True,                          # 是否计算Vega
            cal_rho=True,                           # 是否计算Rho
            cal_phi=True,                           # 是否计算Phi
    ):

        self.val_date = val_date if val_date <= end_date else end_date
        self.end_date = end_date
        self.spot = spot
        self.vol = vol
        self.r = r
        self.q = q

        self.year_base = year_base
        self.TimeStepsPerDay = time_steps_per_day
        self.s_steps = s_steps

        self.ds = 0.01
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001

        self.Sgrid, self.pv_matrix = self.calculate_pv_matrix()

        if cal_vega:
            self.pv_matrix_vol_up = self.calculate_pv_matrix_vol_up()
        else:
            self.pv_matrix_vol_up = self.pv_matrix

        if cal_rho:
            self.pv_matrix_r_up = self.calculate_pv_matrix_r_up()
        else:
            self.pv_matrix_r_up = self.pv_matrix

        if cal_phi:
            self.pv_matrix_q_up = self.calculate_pv_matrix_q_up()
        else:
            self.pv_matrix_q_up = self.pv_matrix

    def calculate_grid(self):

        t_max = (self.end_date - self.val_date) / self.year_base
        self.t_steps = int((self.end_date - self.val_date) * self.TimeStepsPerDay)
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0
        self.T_grid = np.array([i * self.dt for i in range(0, self.t_steps + 1, 1)])

        sigma3 = np.exp((self.r - self.q - 0.5 * self.vol ** 2) * t_max + 3 * self.vol * np.sqrt(t_max))
        if hasattr(self, 'barrier') and hasattr(self, 'strike'):
            s_max = max(2, sigma3) * max(self.barrier, self.strike, self.spot)
        else:
            s_max = max(2, sigma3) * self.spot
        s_steps = self.s_steps
        ds = s_max / s_steps
        self.S_grid = np.array([j * ds for j in range(0, s_steps + 1, 1)])

    def lu_solve(self):
        J = np.arange(1, self.s_steps, 1)
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        A = sp.diags([self.a[1:], b, self.c[:-1]], [-1, 0, 1], format='csc')
        Q = sp.eye(len(self.S_grid) - 2)
        P = Q - self.dt * A
        self.Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

    def calculate_pv_matrix_vol_up(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        pv_matrix_vol_up = self.calculate_pv_matrix()[1]
        self.vol = vol0
        return pv_matrix_vol_up

    def calculate_pv_matrix_r_up(self):
        r0 = self.r
        self.r = r0 + self.dr
        pv_matrix_r_up = self.calculate_pv_matrix()[1]
        self.r = r0
        return pv_matrix_r_up

    def calculate_pv_matrix_q_up(self):
        q0 = self.q
        self.q = q0 + self.dq
        pv_matrix_q_up = self.calculate_pv_matrix()[1]
        self.q = q0
        return pv_matrix_q_up

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.pv_matrix[:, 0])

    def get_delta(self, spot=None, bump=None):
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        pv_spot2 = self.get_pv(spot + ds)
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)
        return delta

    def get_gamma(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        pv = self.get_pv(spot)
        pv_spot2 = self.get_pv(spot + ds)
        pv_spot1 = self.get_pv(spot - ds)
        gamma = (pv_spot2 + pv_spot1 - 2 * pv) / (ds * ds)
        return gamma

    def get_delta_gamma(self, spot=None, bump=None):
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        pv = self.get_pv(spot)
        pv_spot2 = self.get_pv(spot + ds)
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)
        gamma = (pv_spot2 + pv_spot1 - 2 * pv) / (ds * ds)
        return delta, gamma

    def get_vega(self, spot=None):
        spot = spot if spot else self.spot
        pv_v2 = np.interp(spot, self.Sgrid, self.pv_matrix_vol_up[:, 0])
        return pv_v2 - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.val_date >= self.end_date:
            return 0.0
        else:
            pv_t2 = np.interp(spot, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            today_payment = self.daily_payment(spot)
            return pv_t2 + today_payment - self.get_pv(spot)

    def get_rho(self, spot=None):
        spot = spot if spot else self.spot
        pv_r2 = np.interp(spot, self.Sgrid, self.pv_matrix_r_up[:, 0])
        return pv_r2 - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        pv_q2 = np.interp(spot, self.Sgrid, self.pv_matrix_q_up[:, 0])
        return pv_q2 - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        pv_spot2 = self.get_pv(spot + ds)
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        if self.val_date >= self.end_date:
            delta_t2 = 0
        else:
            pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)

        return delta_t2 - delta

    def get_dddq(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot1 = spot - ds
        spot2 = spot + ds
        pv_spot2 = self.get_pv(spot2)
        pv_spot1 = self.get_pv(spot1)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        pv_spot2_q2 = np.interp(spot2, self.Sgrid, self.pv_matrix_q_up[:, 0])
        pv_spot1_q2 = np.interp(spot1, self.Sgrid, self.pv_matrix_q_up[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        return delta_q2 - delta

    def get_greeks(self, spot=None):
        spot = self.spot if spot is None else spot
        greeks = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0, 'rho': 0, 'phi': 0, 'dddt': 0, 'dddq': 0}

        ds = spot * self.ds
        pv0 = self.get_pv(spot)
        pv_up = self.get_pv(spot + ds)
        pv_down = self.get_pv(spot - ds)
        greeks['delta'] = delta = (pv_up - pv_down) / (2 * ds)
        greeks['gamma'] = (pv_up + pv_down - 2 * pv0) / (ds * ds)

        if self.val_date >= self.end_date:
            theta = 0.0
            delta_t2 = 0.0
        else:
            pv_t2 = np.interp(spot, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.pv_matrix[:, self.TimeStepsPerDay])
            today_payment = self.daily_payment(spot)
            theta = pv_t2 + today_payment - self.get_pv(spot)
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)
        greeks['theta'] = theta
        greeks['dddt'] = delta_t2 - delta

        pv_v2 = np.interp(spot, self.Sgrid, self.pv_matrix_vol_up[:, 0])
        pv_r2 = np.interp(spot, self.Sgrid, self.pv_matrix_r_up[:, 0])
        pv_q2 = np.interp(spot, self.Sgrid, self.pv_matrix_q_up[:, 0])
        pv_spot2_q2 = np.interp(spot + ds, self.Sgrid, self.pv_matrix_q_up[:, 0])
        pv_spot1_q2 = np.interp(spot - ds, self.Sgrid, self.pv_matrix_q_up[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        greeks['vega'] = pv_v2 - pv0
        greeks['rho'] = pv_r2 - pv0
        greeks['phi'] = pv_q2 - pv0
        greeks['dddq'] = delta_q2 - delta

        return greeks

    def get_gap(self):
        pvMatrix_TMP = self.pv_matrix.copy()

        pvMatrix_Sgap = pvMatrix_TMP[:-1, :] - pvMatrix_TMP[1:, :]
        pvMatrix_Tgap = pvMatrix_TMP[:, 1:] - pvMatrix_TMP[:, :-1]

        # min是gap
        pvMatrix_Sgap_max, pvMatrix_Sgap_min = pvMatrix_Sgap.max(), pvMatrix_Sgap.min()
        pvMatrix_Tgap_max, pvMatrix_Tgap_min = pvMatrix_Tgap.max(), pvMatrix_Tgap.min()

        Sgap_dict = {'Value': pvMatrix_Sgap_min, 'Sidx': self.S_grid[:-1][np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[0]][0], 'Tidx': self.T_grid[np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[1]][0]}
        Tgap_dict = {'Value': pvMatrix_Tgap_min, 'Sidx': self.S_grid[np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[0]][0], 'Tidx': self.T_grid[1:][np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[1]][0]}

        return {'Sgap': Sgap_dict, 'Tgap': Tgap_dict}

