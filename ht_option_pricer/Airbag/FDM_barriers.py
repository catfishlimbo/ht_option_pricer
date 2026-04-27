import numpy as np
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgttrf, dgttrs
from critical_point_grid import CriticalPointGrid

class OptionType:
    call = 1
    put = 2

class BaseDoubleBarriersPricer:

    def __init__(
        self,
        val_date, obs_start_date, end_date,
        spot, vol, r, q,
        strike, ki_barrier, ko_barrier,
        ki_strike=None, ki_participation=1.0, ko_participation=1.0,
        cap_price=None, option_type=OptionType.call,
        year_base=245, s_steps=8000, time_steps_per_day=1,
        cal_vega=True, cal_rho=False, cal_phi=False, quantity=1.0
    ):
        # 1. 日期与时间索引
        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.end_idx = end_date - val_date_int
        self.obs_idx = max(int(obs_start_date) - int(np.ceil(val_date)), 0)
        self.expiry = (self.val_int_idx == self.end_idx)

        # 2. 基础参数
        self.spot = spot
        self.vol = vol
        self.r = r
        self.q = q
        self.strike = strike
        self.ki_barrier = ki_barrier
        self.ko_barrier = ko_barrier
        self.ki_strike = ki_strike if ki_strike is not None else ki_barrier
        self.ki_participation = ki_participation
        self.ko_participation = ko_participation
        self.cap_price = cap_price
        self.option_type = option_type
        self.year_base = year_base
        self.TimeStepsPerDay = time_steps_per_day
        self.s_steps = s_steps
        self.quantity = quantity
        self.ds = 0.005
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001
        self.cal_rho = cal_rho
        self.cal_phi = cal_phi
        self.sign = 1 if self.option_type == OptionType.call else -1

        # ===================== 核心执行顺序 =====================
        self.__calculate_grid()
        self.__calculate_barrier_indices()
        self.pv_matrix, self.ki_matrix, self.ko_matrix = self.calculate_pv_matrix()

        if cal_vega:
            self.pv_matrix_vol_up, self.ki_matrix_vol_up, self.ko_matrix_vol_up = self.__calculate_pv_matrix_vol_up()
        else:
            self.pv_matrix_vol_up, self.ki_matrix_vol_up, self.ko_matrix_vol_up = self.pv_matrix, self.ki_matrix, self.ko_matrix
        if cal_rho:
            self.pv_matrix_r_up = self.__calculate_pv_matrix_r_up()
        else:
            self.pv_matrix_r_up = self.pv_matrix
        if cal_phi:
            self.pv_matrix_q_up = self.__calculate_pv_matrix_q_up()
        else:
            self.pv_matrix_q_up = self.pv_matrix

    def __calculate_grid(self):
        t_max = (self.end_idx - self.val_int_idx) / self.year_base
        self.t_steps = int((self.end_idx - self.val_int_idx) * self.TimeStepsPerDay)
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0.0
        self.T_grid = np.arange(0, self.t_steps + 1) * self.dt
        self._t_max = t_max

        sigma3 = np.exp((self.r - self.q - 0.5 * self.vol ** 2) * t_max + 3 * self.vol * np.sqrt(max(t_max, 1e-8)))
        s_max = max(2.0, sigma3) * max(self.strike, self.spot)

        
        n_ki = max(int(self.s_steps * self.ki_barrier / s_max), 100)
        grid_left = np.linspace(0.0, self.ki_barrier, n_ki, endpoint=False)
        grid_right = np.linspace(self.ki_barrier, s_max, self.s_steps - n_ki + 1, endpoint=True)
        self.S_grid = np.concatenate([grid_left, grid_right])
        
        self.delta_s = (self.S_grid[-1] - self.S_grid[0]) / (len(self.S_grid) - 1)
        self.s_steps = len(self.S_grid) - 1
        self.ki_grid_idx = n_ki  # ki_barrier 精确对应索引
        self.ko_grid_idx = np.argmin(np.abs(self.S_grid - self.ko_barrier))

    def __calculate_barrier_indices(self):
        S = self.S_grid
        if self.option_type == OptionType.call:
            ki_raw = np.where(S <= self.ki_barrier)[0]
            ko_raw = np.where(S >= self.ko_barrier)[0]
        else:
            ki_raw = np.where(S >= self.ki_barrier)[0]
            ko_raw = np.where(S <= self.ko_barrier)[0]
        self.ki_ids = ki_raw[(ki_raw > 0) & (ki_raw < len(S) - 1)]
        self.ko_ids = ko_raw[(ko_raw > 0) & (ko_raw < len(S) - 1)]
        all_ids = np.arange(len(S))
        excluded = np.union1d(self.ki_ids, self.ko_ids)
        self.middle_ids = np.setdiff1d(all_ids, excluded)
        self.middle_ids = self.middle_ids[(self.middle_ids > 0) & (self.middle_ids < len(S) - 1)]

    def __calc_forward_grid(self, tau):
        fwd_raw = self.S_grid * np.exp(-self.q * tau) - self.ki_strike * np.exp(-self.r * tau)
        return self.sign * fwd_raw * self.ki_participation * self.quantity

    def __ko_payoff_grid(self, spot_arr):
        payoff = self.sign * (self.ko_barrier - self.strike) * self.ko_participation * self.quantity
        return np.full_like(spot_arr, payoff, dtype=float)

    def __expiry_payoff_grid(self, spot_arr):
        
        spot_arr = np.asarray(spot_arr)
        base_payoff = self.sign * (spot_arr- self.strike) * self.ko_participation * self.quantity
        if self.sign > 0:
            return np.where(spot_arr > self.strike, base_payoff, 0.0)
        return np.where(spot_arr < self.strike, base_payoff, 0.0)

    def __calc_ki_pv(self, s, tau):
        fwd_raw = s * np.exp(-self.q * tau) - self.ki_strike * np.exp(-self.r * tau)
        return self.sign * fwd_raw * self.ki_participation * self.quantity

    def __calc_ko_pv(self, s):
        return float(self.__ko_payoff_grid(np.array([s]))[0])

    def set_matrix(self):
        pv_matrix = np.zeros([self.s_steps + 1, self.t_steps + 1], dtype=float)
        ki_matrix = np.zeros([self.s_steps + 1, self.t_steps + 1], dtype=float)
        ko_matrix = np.zeros([self.s_steps + 1, self.t_steps + 1], dtype=float)

        pv_matrix[:, self.t_steps] = self.__expiry_payoff_grid(self.S_grid)
        ki_matrix[:, self.t_steps] = self.__calc_forward_grid(tau=0.0)
        ko_matrix[:, self.t_steps] = self.__ko_payoff_grid(self.S_grid)

        s_ki = self.S_grid[self.ki_grid_idx]
        s_ko = self.S_grid[self.ko_grid_idx]
        ko_bc = self.__calc_ko_pv(s_ko)

        for i in range(self.t_steps):
            tau = self._t_max - self.T_grid[i]
            ki_bc = self.__calc_ki_pv(s_ki, tau)
            pv_matrix[self.ki_grid_idx, i] = ki_bc
            pv_matrix[self.ko_grid_idx, i] = ko_bc
            ki_full = self.__calc_forward_grid(tau)
            ki_matrix[0, i]  = ki_full[0]
            ki_matrix[-1, i] = ki_full[-1]
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)
        return pv_matrix, ki_matrix, ko_matrix

    def __setup_implicit_matrix(self):
        N = self.s_steps - 1
        J = self.S_grid[1:-1] / self.delta_s
        self._a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        self._b = -(self.vol * J) ** 2 - self.r
        self._c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        self._ab = np.zeros((3, N))
        self._ab[0, 1:] = -self.dt * self._c[:-1]
        self._ab[1, :]  = 1.0 - self.dt * self._b
        self._ab[2, :-1] = -self.dt * self._a[1:]

        dl, d, du = self._ab[2, :-1].copy(), self._ab[1, :].copy(), self._ab[0, 1:].copy()
        self._gt_dl, self._gt_d, self._gt_du, self._gt_du2, self._gt_piv, self._gt_info = \
            dgttrf(dl, d, du, overwrite_dl=True, overwrite_d=True, overwrite_du=True)

    def __solve_implicit_step(self, v_next, bc_lower, bc_upper, dt_override=None):
        dt = dt_override if dt_override is not None else self.dt
        rhs = v_next.copy()
        rhs[0]  += dt * self._a[0] * bc_lower
        rhs[-1] += dt * self._c[-1] * bc_upper

        if self.dt == dt and getattr(self, '_gt_info', 1) == 0:
            v_curr, info = dgttrs(self._gt_dl, self._gt_d, self._gt_du,
                                  self._gt_du2, self._gt_piv, rhs, overwrite_b=1)
            if info == 0: return v_curr

        ab = self._ab
        if dt != self.dt:
            ab = np.zeros((3, len(v_next)))
            ab[0, 1:] = -dt * self._c[:-1]
            ab[1, :]  = 1.0 - dt * self._b
            ab[2, :-1] = -dt * self._a[1:]
        return solve_banded((1, 1), ab, rhs, overwrite_b=True)

    def __get_bc(self, tau):
        s_ki = self.S_grid[self.ki_grid_idx]
        ki_bc = self.__calc_ki_pv(s_ki, tau)
        if self.ki_grid_idx == 0:
            return ki_bc, self._ko_bc_val, 0.0, self._ko_bc_val
        return self._ko_bc_val, ki_bc, self._ko_bc_val, 0.0

    def calculate_pv_matrix(self):
        pv_matrix, ki_matrix, ko_matrix = self.set_matrix()
        self.__setup_implicit_matrix()
        self._ko_bc_val = self.__calc_ko_pv(self.S_grid[self.ko_grid_idx])

        # 关键修复：仅每日收盘对应的时间步施加障碍条件，匹配离散观察条款
        for i in range(self.t_steps - 1, self.obs_idx - 1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__solve_implicit_step(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_matrix[:, i] = self.__calc_forward_grid(tau)
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

            if (self.t_steps - i) % self.TimeStepsPerDay == 0:
                if len(self.ki_ids) > 0:
                        pv_matrix[self.ki_ids, i] = ki_matrix[self.ki_ids, i]
                if len(self.ko_ids) > 0:
                        ko_pay = self.__ko_payoff_grid(self.S_grid[self.ko_ids])
                        pv_matrix[self.ko_ids, i] = ko_pay
                        ko_matrix[self.ko_ids, i] = ko_pay

        for i in range(self.obs_idx - 1, -1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__solve_implicit_step(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_matrix[:, i] = self.__calc_forward_grid(tau)
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

        if self.intraday:
            dt_intra = (self.val_int_idx - self.val_idx) / self.year_base
            tau_intra = max(self._t_max - dt_intra, 0.0)
            pv_lower, pv_upper, _, _ = self.__get_bc(tau_intra)
            pv_matrix[1:-1, 0] = self.__solve_implicit_step(pv_matrix[1:-1, 0], pv_lower, pv_upper, dt_intra)
            ki_matrix[:, 0] = self.__calc_forward_grid(tau_intra)
            ko_matrix[:, 0] = self.__ko_payoff_grid(self.S_grid)

        return pv_matrix, ki_matrix, ko_matrix

    def __calculate_pv_matrix_vol_up(self):
        v0 = self.vol; self.vol = v0 + self.dv
        res = self.calculate_pv_matrix()
        self.vol = v0; return res

    def __calculate_pv_matrix_r_up(self):
        r0 = self.r; self.r = r0 + self.dr
        res = self.calculate_pv_matrix()[0]
        self.r = r0; return res

    def __calculate_pv_matrix_q_up(self):
        q0 = self.q; self.q = q0 + self.dq
        res = self.calculate_pv_matrix()[0]
        self.q = q0; return res

    def _check_barrier_hit(self, spot):
        intraday_ok = round(self.val_int_idx - self.val_idx, 2) <= 0.01
        spot_arr = np.asarray(spot)
        if self.option_type == OptionType.call:
            return (spot_arr <= self.ki_barrier) & intraday_ok, (spot_arr > self.ko_barrier) & intraday_ok
        return (spot_arr >= self.ki_barrier) & intraday_ok, (spot_arr < self.ko_barrier) & intraday_ok

    def is_ki_ko(self, spot):
        return self.sign * (spot - self.ki_barrier) <= 0 or self.sign * (spot - self.ko_barrier) > 0

    def _interp(self, spot, pv_arr):
        return np.interp(np.atleast_1d(spot), self.S_grid, pv_arr)

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        ki_flag, ko_flag = self._check_barrier_hit(spot_arr)
        pv_normal = self._interp(spot_arr, self.pv_matrix[:, 0])
        pv_ki     = self._interp(spot_arr, self.ki_matrix[:, 0])
        pv_ko     = self.__ko_payoff_grid(spot_arr)
        result = np.where(ko_flag, pv_ko, np.where(ki_flag, pv_ki, pv_normal))
        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_t2(self, spot=None, ki_ko_flag=False):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        t2_col = self.TimeStepsPerDay
        if ki_ko_flag: return np.zeros_like(spot_arr) if np.isscalar(spot) else 0.0
        if self.intraday:
            dt_intra = (self.val_int_idx - self.val_idx) / self.year_base
            intraday_pv = self.__solve_implicit_step(self.pv_matrix[1:-1, t2_col],
                                                     self.pv_matrix[0, t2_col],
                                                     self.pv_matrix[-1, t2_col], dt_intra)
            pv_normal = np.interp(spot_arr, self.S_grid[1:-1], intraday_pv)
        else:
            pv_normal = self._interp(spot_arr, self.pv_matrix[:, t2_col])
        return float(pv_normal[0]) if np.isscalar(spot) else pv_normal

    def get_pv_v2(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        ki_flag, ko_flag = self._check_barrier_hit(spot_arr)
        pv_normal = self._interp(spot_arr, self.pv_matrix_vol_up[:, 0])
        pv_ki     = self._interp(spot_arr, self.ki_matrix_vol_up[:, 0])
        pv_ko     = self.__ko_payoff_grid(spot_arr)
        result = np.where(ko_flag, pv_ko, np.where(ki_flag, pv_ki, pv_normal))
        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_r2(self, spot=None): return float(self._interp(self.spot if spot is None else spot, self.pv_matrix_r_up[:, 0]))
    def get_pv_q2(self, spot=None): return float(self._interp(self.spot if spot is None else spot, self.pv_matrix_q_up[:, 0]))

    def get_delta(self, spot=None, bump=None):
        spot = spot if spot else self.spot; bump = bump if bump is not None else self.ds
        ds = spot * bump
        return (self.get_pv(spot + ds) - self.get_pv(spot - ds)) / (2 * ds)
    def get_gamma(self, spot=None):
        spot = spot if spot else self.spot; ds = spot * self.ds
        return (self.get_pv(spot + ds) + self.get_pv(spot - ds) - 2 * self.get_pv(spot)) / (ds * ds)
    def get_vega(self, spot=None): return self.get_pv_v2(spot) - self.get_pv(spot)
    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.val_idx >= self.end_idx: return 0.0
        pv_t2 = 0.0 if self.expiry else self.get_pv_t2(spot, self.is_ki_ko(spot))
        return pv_t2 - self.get_pv(spot)
    def get_rho(self, spot=None): return self.get_pv_r2(spot) - self.get_pv(spot)
    def get_phi(self, spot=None): return self.get_pv_q2(spot) - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot; ds = spot * self.ds
        delta_now = self.get_delta(spot)
        if self.expiry: return -delta_now
        ki_ko = self.is_ki_ko(spot)
        return (self.get_pv_t2(spot + ds, ki_ko) - self.get_pv_t2(spot - ds, ki_ko)) / (2 * ds) - delta_now

    def get_dddv(self, spot=None):
        spot = spot if spot else self.spot; ds = spot * self.ds
        d1 = (self.get_pv(spot + ds) - self.get_pv(spot - ds)) / (2 * ds)
        d2 = (self.get_pv_v2(spot + ds) - self.get_pv_v2(spot - ds)) / (2 * ds)
        return d2 - d1
    def get_dddq(self, spot=None):
        spot = spot if spot else self.spot; ds = spot * self.ds
        d1 = (self.get_pv(spot + ds) - self.get_pv(spot - ds)) / (2 * ds)
        d2 = (self.get_pv_q2(spot + ds) - self.get_pv_q2(spot - ds)) / (2 * ds)
        return d2 - d1

    def get_greeks(self, spot=None):
        spot = self.spot if spot is None else spot
        ds = spot * self.ds
        pvs = self.get_pv(np.array([spot - ds, spot, spot + ds]))
        pv0, pv_dn, pv_up = float(pvs[1]), float(pvs[0]), float(pvs[2])
        return {
            'delta': (pv_up - pv_dn) / (2 * ds), 'gamma': (pv_up + pv_dn - 2 * pv0) / (ds * ds),
            'vega': self.get_vega(spot), 'theta': self.get_theta(spot),
            'rho': self.get_rho(spot) if self.cal_rho else 0.0, 'phi': self.get_phi(spot) if self.cal_phi else 0.0,
            'dddt': self.get_dddt(spot), 'dddv': self.get_dddv(spot), 'dddq': self.get_dddq(spot)
        }

    def get_forward_position(self, spot=None):
        spot = self.spot if spot is None else spot
        ki_flag, _ = self._check_barrier_hit(spot)
        return {'enabled': ki_flag, 'cost': self.ki_strike if ki_flag else None,
                'quantity': self.quantity * self.ki_participation if ki_flag else None,
                'direction': 'long' if self.option_type == OptionType.call else 'short'} if ki_flag else \
               {'enabled': False, 'cost': None, 'quantity': None, 'direction': None}
