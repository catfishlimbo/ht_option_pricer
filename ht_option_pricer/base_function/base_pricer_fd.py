import numpy as np
from scipy.stats import norm
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix
import copy
try:
    from statistics import NormalDist
except ImportError:
    from ht_option_pricer.base_function.normal_dist import NormalDist


class BasePricerFD:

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
        pvMatrix_VolUp = self.calculate_pvMatrix()[1]
        self.vol = vol0
        return pvMatrix_VolUp

    def calculate_pvMatrix_IRUp(self):
        r0 = self.r
        self.r = r0 + self.dr
        pvMatrix_IRlUp = self.calculate_pvMatrix()[1]
        self.r = r0
        return pvMatrix_IRlUp

    def calculate_pvMatrix_qUp(self):
        q0 = self.q
        self.q = q0 + self.dq  # 变动千1计算关于q的导数
        pvMatrix_qlUp = self.calculate_pvMatrix()[1]
        self.q = q0
        return pvMatrix_qlUp

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.PVTable[:, 0])

    def get_delta(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        delta = (pvUp - pvDown) / (2 * ds)
        return delta

    def get_gamma(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pv = self.get_pv(spot)
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        gamma = (pvUp + pvDown - 2 * pv) / (ds * ds)
        return gamma

    def get_delta_gamma(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pv = self.get_pv(spot)
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        delta = (pvUp - pvDown) / (2 * ds)
        gamma = (pvUp + pvDown - 2 * pv) / (ds * ds)
        return delta, gamma

    def get_vega(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.PVTable_VolUp[:, 0]) - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = self.spot if spot is None else spot
        if self.val_date >= self.end_date:
            return 0.0
        else:
            pvTomorrow = np.interp(spot, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            return pvTomorrow - self.get_pv(spot)

    def get_rho(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.PVTable_IRUp[:, 0]) - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        deltaToday = (pvUp - pvDown) / (2 * ds)
        if self.val_date == self.end_date:
            return -deltaToday
        else:
            pvTomorrowUp = np.interp(spot + ds, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            pvTomorrowDown = np.interp(spot - ds, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            deltaTomorrow = (pvTomorrowUp - pvTomorrowDown) / (2 * ds)
            return deltaTomorrow - deltaToday

    def get_dddq(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        delta_q0 = (pvUp - pvDown) / (2 * ds)

        pv_spot2_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - self.get_pv(pvUp)
        pv_spot1_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - self.get_pv(pvDown)
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        return delta_q2 - delta_q0

    def get_greeks(self, spot=None):
        spot = self.spot if spot is None else spot
        greeks = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0, 'rho': 0, 'phi': 0, 'dddt': 0, 'dddq': 0}

        ds = spot * self.ds
        pv = self.get_pv(spot)
        pvUp = self.get_pv(spot + ds)
        pvDown = self.get_pv(spot - ds)
        greeks['delta'] = (pvUp - pvDown) / (2 * ds)

        greeks['gamma'] = (pvUp + pvDown - 2 * pv) / (ds * ds)

        greeks['vega'] = np.interp(spot, self.Sgrid, self.PVTable_VolUp[:, 0]) - pv

        if self.val_date >= self.end_date:
            greeks['theta'] = 0
        else:
            pvTomorrow = np.interp(spot, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            greeks['theta'] = pvTomorrow - pv

        greeks['rho'] = np.interp(spot, self.Sgrid, self.PVTable_IRUp[:, 0]) - pv

        greeks['phi'] = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - pv

        if self.val_date == self.end_date:
            greeks['dddt'] = -greeks['delta']
        else:
            pvTomorrowUp = np.interp(spot + ds, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            pvTomorrowDown = np.interp(spot - ds, self.Sgrid, self.PVTable[:, self.TimeStepsPerDay])
            deltaTomorrow = (pvTomorrowUp - pvTomorrowDown) / (2 * ds)
            greeks['dddt'] = deltaTomorrow - greeks['delta']

        pv_spot2_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - self.get_pv(pvUp)
        pv_spot1_q2 = np.interp(spot, self.Sgrid, self.PVTable_qUp[:, 0]) - self.get_pv(pvDown)
        greeks['dddq'] = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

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
            f = (new_barrier / spot) ** (mu + lamda) * norm.cdf(eta * z) + (new_barrier / spot) ** (mu - lamda) * norm.cdf(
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
