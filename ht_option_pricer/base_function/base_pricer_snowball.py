import numpy as np
from scipy.stats import norm
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix
try:
    from statistics import NormalDist
except ImportError:
    from ht_option_pricer.base_function.normal_dist import NormalDist


class BasePricerSnowball:

    def __init__(self):
        self.spot = None
        self.r = None
        self.q = None
        self.vol = None
        self.val_date = None
        self.end_date = None

        self.ds = 0.01
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001
        self.TimeStepsPerDay = 1

    def calculate_pvMatrix_VolUp(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        matrix_vol_ki, matrix_vol_noki = self.calculate_pvMatrix()[1: 3]
        self.vol = vol0
        return matrix_vol_ki, matrix_vol_noki

    def calculate_pvMatrix_IRUp(self):
        r0 = self.r
        self.r = r0 + self.dr
        matrix_r_ki, matrix_r_noki = self.calculate_pvMatrix()[1: 3]
        self.r = r0
        return matrix_r_ki, matrix_r_noki

    def calculate_pvMatrix_qUp(self):
        q0 = self.q
        self.q = q0 + self.dq  # 变动千1计算关于q的导数
        matrix_q_ki, matrix_q_noki = self.calculate_pvMatrix()[1: 3]
        self.q = q0
        return matrix_q_ki, matrix_q_noki

    def get_use_ki(self, spot):
        return self.ki_flag or (self.prefix_ki and (spot <= self.KI_barrier))

    def get_pv(self, spot=None, use_ki=False):
        spot = self.spot if spot is None else spot
        # nextKOInfo =  [距离最近观察日天数，最近的敲出价格，敲出票息，增强参与率，敲出赔付]
        nextKOInfo = self.NextKOInfo
        nextKODay = nextKOInfo[0]
        if nextKODay == 0 and self.prefix_ko and spot >= nextKOInfo[1]:
            return self.notional * self.margin_rate + nextKOInfo[4]
        elif (self.val_date == self.end_date) and (not use_ki) and (self.KI_barrier < spot <= self.KO_barriers[-1]):
            phoenix_coupon = self.phoenix_coupons[-1] if spot >= self.phoenix_barriers[-1] else 0
            return self.notional * (self.NoKOCoupon - self.FixedSwapCoupons[-1] + phoenix_coupon + self.margin_rate)
        else:
            # 当前合约 1)已经敲入状态，2) 未敲入，但prefix_ki=True且现价已敲入；返回KI MATRIX
            if self.get_use_ki(spot) or use_ki:
                return np.interp(spot, self.Sgrid, self.ki_matrix[:, 0])
            else:
                return np.interp(spot, self.Sgrid, self.noki_matrix[:, 0])

    def get_delta(self, spot=None, bump=None):
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        pv_spot2 = self.get_pv(spot + ds, self.get_use_ki(spot))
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
        pv_spot2 = self.get_pv(spot + ds, self.get_use_ki(spot))
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)
        gamma = (pv_spot2 + pv_spot1 - 2 * pv) / (ds * ds)
        return delta, gamma

    def get_vega(self, spot=None):
        spot = spot if spot else self.spot
        if self.get_use_ki(spot):
            pv_v2 = np.interp(spot, self.Sgrid, self.PVTable_VolUp_KI[:, 0])
        else:
            pv_v2 = np.interp(spot, self.Sgrid, self.PVTable_VolUp_NOKI[:, 0])
        return pv_v2 - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.val_date >= self.end_date:
            return 0.0
        else:
            if self.get_use_ki(spot):
                pv_t2 = np.interp(spot, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
            else:
                pv_t2 = np.interp(spot, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
            return pv_t2 - self.get_pv(spot)

    def get_rho(self, spot=None):
        spot = spot if spot else self.spot
        if self.get_use_ki(spot):
            pv_r2 = np.interp(spot, self.Sgrid, self.PVTable_IRUp_KI[:, 0])
        else:
            pv_r2 = np.interp(spot, self.Sgrid, self.PVTable_IRUp_NOKI[:, 0])
        return pv_r2 - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        if self.get_use_ki(spot):
            pv_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp_KI[:, 0])
        else:
            pv_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
        return pv_q2 - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        use_ki = self.get_use_ki(spot)
        pv_spot2 = self.get_pv(spot + ds, use_ki)
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        if self.val_date >= self.end_date:
            delta_t2 = 0
        else:
            if use_ki:
                pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
                pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
            else:
                pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
                pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)

        return delta_t2 - delta

    def get_dddq(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot1 = spot - ds
        spot2 = spot + ds
        use_ki = self.get_use_ki(spot)
        pv_spot2 = self.get_pv(spot2, use_ki)
        pv_spot1 = self.get_pv(spot1)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        if use_ki:
            pv_spot2_q2 = np.interp(spot2, self.Sgrid, self.PVTable_qUp_KI[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.Sgrid, self.PVTable_qUp_KI[:, 0])
        else:
            pv_spot2_q2 = np.interp(spot2, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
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

        use_ki = self.get_use_ki(spot)
        if self.val_date >= self.end_date:
            theta = 0.0
            delta_t2 = 0.0
        else:
            if use_ki:
                pv_t2 = np.interp(spot, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
                pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
                pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.ki_matrix[:, self.TimeStepsPerDay])
            else:
                pv_t2 = np.interp(spot, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
                pv_spot2_t2 = np.interp(spot + ds, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
                pv_spot1_t2 = np.interp(spot - ds, self.Sgrid, self.noki_matrix[:, self.TimeStepsPerDay])
            theta = pv_t2 - self.get_pv(spot)
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)
        greeks['theta'] = theta
        greeks['dddt'] = delta_t2 - delta

        if use_ki:
            pv_v2 = np.interp(spot, self.Sgrid, self.PVTable_VolUp_KI[:, 0])
            pv_r2 = np.interp(spot, self.Sgrid, self.PVTable_IRUp_KI[:, 0])
            pv_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp_KI[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.Sgrid, self.PVTable_qUp_KI[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.Sgrid, self.PVTable_qUp_KI[:, 0])
        else:
            pv_v2 = np.interp(spot, self.Sgrid, self.PVTable_VolUp_NOKI[:, 0])
            pv_r2 = np.interp(spot, self.Sgrid, self.PVTable_IRUp_NOKI[:, 0])
            pv_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.Sgrid, self.PVTable_qUp_NOKI[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        greeks['vega'] = pv_v2 - pv0
        greeks['rho'] = pv_r2 - pv0
        greeks['phi'] = pv_q2 - pv0
        greeks['dddq'] = delta_q2 - delta

        return greeks

    def ko_info(self):
        if self.val_date < self.end_date:
            spot = self.spot
            vol = self.vol
            q = 0.03
            eta = -1
            dt = 1 / 12
            beta = 0.5826
            val_idx = (self.KO_obs_dates > self.val_date).argmax(axis=0)
            guar_idx = (self.KO_barriers < 100 * self.s0).argmax(axis=0)
            idx = max(val_idx, guar_idx)
            ko_barrier = self.KO_barriers[-(len(self.KO_obs_dates) - idx):].mean()
            term = (self.end_date - max(self.val_date, self.KO_obs_dates[guar_idx])) / self.obs_year_base
            if ko_barrier >= spot:
                new_barrier = ko_barrier * np.exp(beta * vol * np.sqrt(dt))
            else:
                new_barrier = ko_barrier * np.exp(-beta * vol * np.sqrt(dt))
            mu = (self.r - q - vol ** 2 / 2) / vol ** 2
            lamda = np.sqrt(mu ** 2 + 2 * self.r / vol ** 2)
            z = np.log(new_barrier / spot) / (vol * np.sqrt(term)) + lamda * vol * np.sqrt(term)
            f = (new_barrier / spot) ** (mu + lamda) * norm.cdf(eta * z) + (new_barrier / spot) ** (
                        mu - lamda) * norm.cdf(
                eta * z - 2 * eta * lamda * vol * np.sqrt(term))
            ko_prob = min(f, 1)

            obs_index_adj = [(x - self.val_date) for x in self.KO_obs_dates]
            obs_index_adj = np.array([x for x in obs_index_adj if x > 0])
            # obs_index_adj = np.array([x for x in obs_index_adj if x >= 0])
            # obs_index_adj[0] = max(obs_index_adj[0], 1)
            new_ko_barriers = self.KO_barriers[-len(obs_index_adj):]
            drift = self.r - q - self.vol ** 2 / 2
            obs_day_diff = np.insert(np.diff(obs_index_adj), 0, obs_index_adj[0])
            dts = obs_day_diff / self.obs_year_base
            n_path = 1000
            obs = len(obs_index_adj)
            s_matrix = np.zeros((obs + 1, n_path))
            s_matrix[0, :] = spot
            p = np.zeros((obs, n_path))
            ko_term = np.zeros((1, n_path))
            noko_prob = np.ones((1, n_path))
            for i in range(obs):
                p[i, :] = norm.cdf((np.log(new_ko_barriers[i] / s_matrix[i, :]) - drift * dts[i]) /
                                   (vol * np.sqrt(dts[i])))
                p_z = np.random.rand(n_path) * p[i, :]
                z = np.array([NormalDist(mu=0, sigma=1).inv_cdf(x) for x in p_z])
                s_matrix[i + 1, :] = s_matrix[i, :] * np.exp(drift * dts[i] + vol * np.sqrt(dts[i]) * z)
                ko_term = ko_term + noko_prob * (1 - p[i, :]) * obs_index_adj[i] / self.obs_year_base
                noko_prob = noko_prob * p[i, :]
            term_prob = noko_prob * obs_index_adj[-1] / self.obs_year_base
            ko_days = (ko_term + term_prob).sum() / n_path * self.obs_year_base
        else:
            ko_prob = 1 if self.spot >= self.KO_barriers[-1] else 0
            ko_days = 0
        return ko_prob, ko_days

    def get_gap(self):
        # 当前合约 1)已经敲入状态，2) 未敲入，但prefix_ki=True且现价已敲入；返回KI MATRIX
        if self.get_use_ki(self.spot):
            pvMatrix_TMP = self.ki_matrix.copy()
        else:
            pvMatrix_TMP = self.noki_matrix.copy()

        pvMatrix_Sgap = pvMatrix_TMP[:-1, :] - pvMatrix_TMP[1:, :]
        pvMatrix_Tgap = pvMatrix_TMP[:, 1:] - pvMatrix_TMP[:, :-1]

        # min是gap
        pvMatrix_Sgap_max, pvMatrix_Sgap_min = pvMatrix_Sgap.max(), pvMatrix_Sgap.min()
        pvMatrix_Tgap_max, pvMatrix_Tgap_min = pvMatrix_Tgap.max(), pvMatrix_Tgap.min()

        # pvMatrix_Sgap_idx = (pvMatrix_Sgap_min, self.S_grid[:-1][np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[0]][0], self.T_grid[np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[1]][0])
        # pvMatrix_Tgap_idx = (pvMatrix_Tgap_min, self.S_grid[np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[0]][0], self.T_grid[1:][np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[1]][0])

        Sgap_dict = {'Value': pvMatrix_Sgap_min, 'Sidx': self.S_grid[:-1][np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[0]][0], 'Tidx': self.T_grid[np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[1]][0]}
        Tgap_dict = {'Value': pvMatrix_Tgap_min, 'Sidx': self.S_grid[np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[0]][0], 'Tidx': self.T_grid[1:][np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[1]][0]}

        return {'Sgap': Sgap_dict, 'Tgap': Tgap_dict}
