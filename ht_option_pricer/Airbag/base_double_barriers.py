import numpy as np
from math import sqrt, exp
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgttrf, dgttrs
from ht_option_pricer.protos.protos import *
from ht_option_pricer.base_function.critical_point_grid import CriticalPointGrid


class BaseDoubleBarriersPricer:

    t_steps: int
    dt: float
    delta_s: float
    T_grid: np.ndarray
    S_grid: np.ndarray
    ki_ids: np.ndarray
    ko_ids: np.ndarray
    middle_ids: np.ndarray
    a: np.ndarray
    c: np.ndarray

    def __init__(
            self,
            val_date,                       # 估值日（支持浮点，小数部分表示日内时间）
            obs_start_date,                 # 观察起始日
            end_date,                       # 到期日
            spot,                           # 当前标的价格
            vol,                            # 波动率
            r,                              # 无风险利率
            q,                              # 股息率/红利
            strike,                         # 未敲入执行价
            ki_barrier,                     # 敲入障碍价
            ko_barrier,                     # 敲出障碍价
            ki_strike=None,                 # 敲入执行价（远期建仓价，默认=ki_barrier）
            ki_participation=1.0,           # 敲入参与率
            ko_participation=1.0,           # 未敲入参与率（敲出时使用）
            option_type=OptionType.call,    # 期权类型
            year_base=245,                  # 每年交易日天数
            s_steps=4000,                   # S网格点数
            time_steps_per_day=2,           # 每日时间步数
            cal_vega=True,                  # 是否计算Vega
            cal_rho=True,                  # 是否计算Rho
            cal_phi=True,                  # 是否计算Phi
            quantity=1.0,                   # 交易数量
    ):

        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.end_idx = end_date - val_date_int
        self.obs_idx = max(int(obs_start_date) - int(np.ceil(val_date)), 0)
        self.expiry = (self.val_int_idx == self.end_idx)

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

        config_map = {
            OptionType.call: (1, 0, -1),
            OptionType.put:  (-1, -1, 0),
        }
        if self.option_type not in config_map:
            raise ValueError(f'Wrong Option Type: {self.option_type}')
        self.sign, self.ki_grid_idx, self.ko_grid_idx = config_map[self.option_type]

        self.__calculate_grid()
        self.__calculate_barrier_indices()
        self.pv_matrix, self.ki_matrix, self.ko_matrix = self.calculate_pv_matrix()

        if cal_vega:
            self.pv_matrix_vol_up, self.ki_matrix_vol_up, self.ko_matrix_vol_up = \
                self.__calculate_pv_matrix_vol_up()
        else:
            self.pv_matrix_vol_up = self.pv_matrix
            self.ki_matrix_vol_up = self.ki_matrix
            self.ko_matrix_vol_up = self.ko_matrix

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
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0
        self.T_grid = np.array([i * self.dt for i in range(0, self.t_steps + 1, 1)])
        self._t_max = t_max

        sigma3 = np.exp(
            (self.r - self.q - 0.5 * self.vol ** 2) * t_max
            + 3 * self.vol * np.sqrt(max(t_max, 1e-8))
        )
        s_max = max(2, sigma3) * max(self.strike, self.spot)

        critical_points = [self.ki_barrier, self.ko_barrier]
        valid_points = [p for p in critical_points if p is not None and 0 < p < s_max]
        valid_points = sorted(set(valid_points))

        if len(valid_points) >= 2:
            critical_point1 = valid_points[0]
            critical_point2 = valid_points[1]
        elif len(valid_points) == 1:
            critical_point1 = valid_points[0]
            critical_point2 = None
        else:
            critical_point1 = self.strike
            critical_point2 = None

        critical_point_grid = CriticalPointGrid(
            max_point=s_max,
            critical_point1=critical_point1,
            critical_point2=critical_point2,
            steps=self.s_steps
        )
        self.S_grid = critical_point_grid.set_grid()
        self.delta_s = critical_point_grid.interval
        self.s_steps = critical_point_grid.steps

    def __calculate_barrier_indices(self):

        #计算 ki_ids、ko_ids、middle_ids 的网格索引
        S = self.S_grid
        all_ids = np.arange(len(S))

        if self.option_type == OptionType.call:
            ki_raw = np.where(S <= self.ki_barrier)[0]
            ko_raw = np.where(S >= self.ko_barrier)[0]
        else:
            ki_raw = np.where(S >= self.ki_barrier)[0]
            ko_raw = np.where(S <= self.ko_barrier)[0]

        # 排除首尾边界点（边界通过 set_matrix 单独赋值）
        self.ki_ids = ki_raw[(ki_raw > 0) & (ki_raw < len(S) - 1)]
        self.ko_ids = ko_raw[(ko_raw > 0) & (ko_raw < len(S) - 1)]

        # 中间区域（既非 ki 也非 ko）
        excluded = np.union1d(self.ki_ids, self.ko_ids)
        self.middle_ids = np.setdiff1d(all_ids, excluded)
        # middle_ids 中也排除边界点，边界单独处理
        self.middle_ids = self.middle_ids[(self.middle_ids > 0) & (self.middle_ids < len(S) - 1)]

    def __calc_forward_grid(self, tau):
        """
          Call 多头 (sign=+1): PV = +(S*exp(-q*tau) - ki_strike*exp(-r*tau)) * ki_parti * qty
          Put  空头 (sign=-1): PV = (ki_strike*exp(-r*tau) - S*exp(-q*tau)) * ki_parti * qty
        """
        fwd_raw = self.S_grid * np.exp(-self.q * tau) - self.ki_strike * np.exp(-self.r * tau)
        return self.sign * fwd_raw * self.ki_participation * self.quantity

    def __ko_payoff_grid(self, spot_arr):
        """
        敲出收益：先发生敲出事件时的结算金额
        Call (sign=+1):  (ko_barrier - strike) * ko_participation * qty
        Put  (sign=-1):  (strike - ko_barrier) * ko_participation * qty
        """
        payoff = self.sign * (self.ko_barrier - self.strike) * self.ko_participation * self.quantity
        return np.full_like(spot_arr, payoff, dtype=float)

    def __expiry_payoff_grid(self, spot_arr):
        """
        到期收益：未发生敲入敲出事件时的结算金额
        Call:  max(S - strike, 0) * ko_participation * qty
        Put:   max(strike - S, 0) * ko_participation * qty
        """
        spot_arr = np.asarray(spot_arr)
        if self.sign > 0:
            return np.maximum(spot_arr - self.strike, 0.0) * self.ko_participation * self.quantity
        else:
            return np.maximum(self.strike - spot_arr, 0.0) * self.ko_participation * self.quantity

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
        ko_full = self.__ko_payoff_grid(self.S_grid)

        for i in range(self.t_steps):
                tau = self._t_max - self.T_grid[i]
                ki_bc = self.__calc_ki_pv(s_ki, tau)
                pv_matrix[self.ki_grid_idx, i] = ki_bc
                pv_matrix[self.ko_grid_idx, i] = ko_bc
                ki_full = self.__calc_forward_grid(tau)
                ki_matrix[0, i]  = ki_full[0]
                ki_matrix[-1, i] = ki_full[-1]
                ko_matrix[0, i] = ko_full[0]
                ko_matrix[-1, i] = ko_full[-1]

        return pv_matrix, ki_matrix, ko_matrix

    def __thomas_matrix(self):

        J = self.S_grid[1:-1] / self.delta_s
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        N = len(self.S_grid) - 2
        self.ab = np.zeros((3, N))
        self.ab[0, 1:] = -self.dt * self.c[:-1]   # 上对角（solve_banded 第0行）
        self.ab[1, :]  = 1 - self.dt * b           # 主对角
        self.ab[2, :-1] = -self.dt * self.a[1:]   # 下对角

        # LU 分解（用于加速后续重复求解）
        dl = self.ab[2, :-1].copy()
        d  = self.ab[1, :].copy()
        du = self.ab[0, 1:].copy()
        dl, d, du, du2, piv, info = dgttrf(
            dl, d, du, overwrite_dl=True, overwrite_d=True, overwrite_du=True
        )
        self._gt_dl   = dl
        self._gt_d    = d
        self._gt_du   = du
        self._gt_du2  = du2
        self._gt_piv  = piv
        self._gt_info = info

    def __thomas_solve(self, Z_input, Z_0, Z_1, dt=None):

        if dt is None or abs(dt - self.dt) <= 1e-9:
            Z = Z_input.copy()
            Z[0]  += self.a[0]  * self.dt * Z_0
            Z[-1] += self.c[-1] * self.dt * Z_1

            if getattr(self, '_gt_info', 1) == 0:
                x, info = dgttrs(
                    self._gt_dl, self._gt_d, self._gt_du, self._gt_du2,
                    self._gt_piv, Z, overwrite_b=1
                )
                if info == 0:
                    return x
            return solve_banded((1, 1), self.ab, Z, overwrite_b=True)

        N = len(self.S_grid) - 2
        ab_dt = np.zeros((3, N))
        J  = self.S_grid[1:-1] / self.delta_s
        a  = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b  = -(self.vol * J) ** 2 - self.r
        c  = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)
        ab_dt[0, 1:]  = -dt * c[:-1]
        ab_dt[1, :]   = 1 - dt * b
        ab_dt[2, :-1] = -dt * a[1:]

        Z = Z_input.copy()
        Z[0]  += a[0]  * dt * Z_0
        Z[-1] += c[-1] * dt * Z_1
        return solve_banded((1, 1), ab_dt, Z, overwrite_b=True)

    def __get_bc(self, tau):

        s_ki = self.S_grid[self.ki_grid_idx]
        ki_bc = self.__calc_ki_pv(s_ki, tau)

        # 构建 pv/ko 的 [Z_0, Z_1]（左端=index0, 右端=index-1）
        if self.ki_grid_idx == 0:
            pv_lower, pv_upper = ki_bc, self._ko_bc
            ko_lower, ko_upper = 0.0,  self._ko_bc
        else:
            pv_lower, pv_upper = self._ko_bc, ki_bc
            ko_lower, ko_upper = self._ko_bc, 0.0

        return pv_lower, pv_upper, ko_lower, ko_upper

    def calculate_pv_matrix(self):

        pv_matrix, ki_matrix, ko_matrix = self.set_matrix()
        self.__thomas_matrix()
        self._ko_bc = self.__calc_ko_pv(self.S_grid[self.ko_grid_idx])

        for i in range(self.t_steps - 1, self.obs_idx - 1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__thomas_solve(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_forward = self.__calc_forward_grid(tau)
            ki_matrix[:, i] = ki_forward
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

            if (self.t_steps - i) % self.TimeStepsPerDay == 0:
                if len(self.ki_ids) > 0:
                    pv_matrix[self.ki_ids, i] = ki_forward[self.ki_ids]

                if len(self.ko_ids) > 0:
                    ko_pay = self.__ko_payoff_grid(self.S_grid[self.ko_ids])
                    pv_matrix[self.ko_ids, i] = ko_pay

        for i in range(self.obs_idx - 1, -1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__thomas_solve(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_matrix[:, i] = self.__calc_forward_grid(tau)
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

        # 日内修正（intraday）：val_date 含小数时，额外推进一个小数天
        if self.intraday:
            dt_intra = (self.val_int_idx - self.val_idx) / self.year_base
            tau_intra = max(self._t_max + dt_intra, 0.0)
            pv_lower, pv_upper, _, _ = self.__get_bc(tau_intra)
            pv_matrix[1:-1, 0] = self.__thomas_solve(pv_matrix[1:-1, 0], pv_lower, pv_upper, dt_intra)
            ki_matrix[:, 0] = self.__calc_forward_grid(tau_intra)
            ko_matrix[:, 0] = self.__ko_payoff_grid(self.S_grid)

        return pv_matrix, ki_matrix, ko_matrix

    def __calculate_pv_matrix_vol_up(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        result = self.calculate_pv_matrix()
        self.vol = vol0
        return result

    def __calculate_pv_matrix_r_up(self):
        r0 = self.r
        self.r = r0 + self.dr
        result = self.calculate_pv_matrix()[0]
        self.r = r0
        return result

    def __calculate_pv_matrix_q_up(self):
        q0 = self.q
        self.q = q0 + self.dq
        result = self.calculate_pv_matrix()[0]
        self.q = q0
        return result

    def _check_barrier_hit(self, spot):
        time_condition = round(self.val_int_idx - self.val_idx, 2) <= 0.01
        if self.option_type == OptionType.call:
            ki_flag = (spot <= self.ki_barrier) & time_condition
            ko_flag = (spot >= self.ko_barrier) & time_condition
        else:
            ki_flag = (spot >= self.ki_barrier) & time_condition
            ko_flag = (spot <= self.ko_barrier) & time_condition
        return ki_flag, ko_flag

    def is_ki_ko(self, spot):
        return self.sign * (spot - self.ki_barrier) <= 0 or self.sign * (spot - self.ko_barrier) > 0

    def _interp(self, spot, pv_arr):
        return np.interp(spot, self.S_grid, pv_arr)

    def get_pv(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))

        ki_flag, ko_flag = self._check_barrier_hit(spot_arr)
        pv_normal = self._interp(spot_arr, self.pv_matrix[:, 0])
        pv_ki     = self._interp(spot_arr, self.ki_matrix[:, 0])
        pv_ko     = self.__ko_payoff_grid(spot_arr)

        result = np.where(ki_flag, pv_ki, pv_normal)
        result = np.where(ko_flag, pv_ko, result)

        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_t2(self, spot=None, ki_ko_flag=False):

        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))

        t2_col = self.TimeStepsPerDay

        if ki_ko_flag:
            result = np.zeros_like(spot_arr, dtype=float)
        else:
            if self.intraday:
                dt_intra = (self.val_int_idx - self.val_idx) / self.year_base
                intraday_pv = self.__thomas_solve(
                    self.pv_matrix[1:-1, t2_col],
                    self.pv_matrix[0, t2_col],
                    self.pv_matrix[-1, t2_col],
                    dt_intra
                )
                pv_normal = np.interp(spot_arr, self.S_grid[1:-1], intraday_pv)
            else:
                pv_normal = self._interp(spot_arr, self.pv_matrix[:, t2_col])

            result = pv_normal

        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_v2(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        ki_flag, ko_flag = self._check_barrier_hit(spot_arr)

        pv_normal = self._interp(spot_arr, self.pv_matrix_vol_up[:, 0])
        pv_ki     = self._interp(spot_arr, self.ki_matrix_vol_up[:, 0])
        pv_ko     = self.__ko_payoff_grid(spot_arr)

        result = np.where(ki_flag, pv_ki, pv_normal)
        result = np.where(ko_flag, pv_ko, result)

        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_r2(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        result = self._interp(spot_arr, self.pv_matrix_r_up[:, 0])
        return float(result[0]) if np.isscalar(spot) else result

    def get_pv_q2(self, spot=None):
        spot = self.spot if spot is None else spot
        spot_arr = np.atleast_1d(np.asarray(spot, dtype=float))
        result = self._interp(spot_arr, self.pv_matrix_q_up[:, 0])
        return float(result[0]) if np.isscalar(spot) else result

    def get_delta(self, spot=None, bump=None):
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        pv_up   = self.get_pv(spot + ds)
        pv_down = self.get_pv(spot - ds)
        return (pv_up - pv_down) / (2 * ds)

    def get_gamma(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        pv0    = self.get_pv(spot)
        pv_up  = self.get_pv(spot + ds)
        pv_down= self.get_pv(spot - ds)
        return (pv_up + pv_down - 2 * pv0) / (ds * ds)

    def get_vega(self, spot=None):
        spot = spot if spot else self.spot
        return self.get_pv_v2(spot) - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.val_idx >= self.end_idx:
            return 0.0
        if self.expiry:
            pv_t2 = 0.0
        else:
            ki_ko_flag = self.is_ki_ko(spot)
            pv_t2 = self.get_pv_t2(spot, ki_ko_flag)
        return pv_t2 - self.get_pv(spot)

    def get_rho(self, spot=None):
        spot = spot if spot else self.spot
        return self.get_pv_r2(spot) - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        return self.get_pv_q2(spot) - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot_up = spot + ds
        spot_dn = spot - ds

        # 今日 Delta
        delta_now = self.get_delta(spot)

        # 明日 Delta
        ki_ko_flag = self.is_ki_ko(spot)
        if self.expiry:
            delta_t2 = 0.0
        else:
            pv_up_t2 = self.get_pv_t2(spot_up, ki_ko_flag)
            pv_dn_t2 = self.get_pv_t2(spot_dn, ki_ko_flag)
            delta_t2 = (pv_up_t2 - pv_dn_t2) / (2 * ds)

        return delta_t2 - delta_now

    def get_dddv(self, spot=None):

        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot_up = spot + ds
        spot_dn = spot - ds

        # 当前 vol 的 Delta
        pv_up_now = self.get_pv(spot_up)
        pv_dn_now = self.get_pv(spot_dn)
        delta_now = (pv_up_now - pv_dn_now) / (2 * ds)

        # vol+dv 的 Delta
        pv_up_v2 = self.get_pv_v2(spot_up)
        pv_dn_v2 = self.get_pv_v2(spot_dn)
        delta_v2 = (pv_up_v2 - pv_dn_v2) / (2 * ds)

        return delta_v2 - delta_now

    def get_dddq(self, spot=None):

        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot_up = spot + ds
        spot_dn = spot - ds

        # 当前 q 的 Delta
        pv_up_now = self.get_pv(spot_up)
        pv_dn_now = self.get_pv(spot_dn)
        delta_now = (pv_up_now - pv_dn_now) / (2 * ds)

        # q+dq 的 Delta
        pv_up_q2 = self.get_pv_q2(spot_up)
        pv_dn_q2 = self.get_pv_q2(spot_dn)
        delta_q2 = (pv_up_q2 - pv_dn_q2) / (2 * ds)

        return delta_q2 - delta_now

    def get_greeks(self, spot=None):

        spot = self.spot if spot is None else spot
        greeks = {'delta': 0.0, 'gamma': 0.0, 'vega': 0.0,
                  'theta': 0.0, 'rho': 0.0, 'phi': 0.0,
                  'dddt': 0.0, 'dddv': 0.0, 'dddq': 0.0}

        ds = spot * self.ds
        spots_3 = np.array([spot, spot - ds, spot + ds])

        ki_flag, ko_flag = self._check_barrier_hit(spot)
        ki_ko_flag = self.is_ki_ko(spot)

        # --- Delta & Gamma ---
        pvs = self.get_pv(spots_3)
        pv0, pv_down, pv_up = float(pvs[0]), float(pvs[1]), float(pvs[2])
        greeks['delta'] = delta = (pv_up - pv_down) / (2 * ds)
        greeks['gamma'] = (pv_up + pv_down - 2 * pv0) / (ds * ds)

        # --- Theta & DDDt ---
        if self.val_idx >= self.end_idx:
            greeks['theta'] = 0.0
            greeks['dddt']  = 0.0
        else:
            if self.expiry:
                pv_t2 = 0.0
                delta_t2 = 0.0
            else:
                pv_t2      = float(self.get_pv_t2(spot, ki_ko_flag))
                pv_up_t2   = float(self.get_pv_t2(spot + ds, ki_ko_flag))
                pv_dn_t2   = float(self.get_pv_t2(spot - ds, ki_ko_flag))
                delta_t2   = (pv_up_t2 - pv_dn_t2) / (2 * ds)
            greeks['theta'] = pv_t2 - pv0
            greeks['dddt']  = delta_t2 - delta

        # --- Vega & DDDv ---
        v2_pvs = self.get_pv_v2(spots_3)
        pv_v2, pv_dn_v2, pv_up_v2 = float(v2_pvs[0]), float(v2_pvs[1]), float(v2_pvs[2])
        delta_v2 = (pv_up_v2 - pv_dn_v2) / (2 * ds)
        greeks['vega'] = pv_v2 - pv0
        greeks['dddv'] = delta_v2 - delta

        # --- Rho ---
        if self.cal_rho:
            greeks['rho'] = float(self.get_pv_r2(spot)) - pv0
        else:
            greeks['rho'] = 0.0

        # --- Phi & DDDq ---
        if self.cal_phi:
            q2_pvs = self.get_pv_q2(spots_3)
            pv_q2, pv_dn_q2, pv_up_q2 = float(q2_pvs[0]), float(q2_pvs[1]), float(q2_pvs[2])
            delta_q2 = (pv_up_q2 - pv_dn_q2) / (2 * ds)
            greeks['phi']  = pv_q2 - pv0
            greeks['dddq'] = delta_q2 - delta
        else:
            greeks['phi']  = 0.0
            greeks['dddq'] = 0.0

        return greeks

    def get_forward_position(self, spot=None):
        spot = self.spot if spot is None else spot
        ki_flag, _ = self._check_barrier_hit(spot)
        if not ki_flag:
            return {'enabled': False, 'cost': None, 'quantity': None, 'direction': None}
        direction = 'long' if self.option_type == OptionType.call else 'short'
        return {
            'enabled': True,
            'cost': self.ki_strike,
            'quantity': self.quantity * self.ki_participation,
            'direction': direction,
        }

if __name__ == '__main__':
    # 基础参数配置
    base_params = {
        'option_type': OptionType.put,
        'val_date': 0,
        'obs_start_date': 0,
        'vol': 0.15,
        'r': 0.03,
        'q': 0.03,
        'strike': 2649,
        'ki_barrier': 2780,
        'ko_barrier': 2549,
        'ki_strike': 2649,
        'ki_participation': 1.0,
        'ko_participation': 0.6,
        'quantity': 1.0,
        's_steps': 4000,
        'time_steps_per_day': 4,
        'cal_vega': True,
        'cal_rho': True,
        'cal_phi': True,
        'year_base': 245,
    }
    
    # 批量测试参数 - 根据图片中的标的价格和剩余天数
    spot_list = [2600, 2650, 2700, 2750]
    remaining_days_list = [40, 20, 1]
    
    # 输出表头
    print(f"{'标的价格(S)':>12} {'剩余天数':>10} {'PV':>12} {'Delta':>12} {'Gamma':>12} {'Vega':>12} {'Theta':>12} {'Rho':>12}")
    print("-" * 100)
    
    # 批量计算
    for spot in spot_list:
        for remaining_days in remaining_days_list:
            params = base_params.copy()
            params['spot'] = spot
            params['end_date'] = remaining_days  # 剩余天数即为到期日（从估值日0开始）
            
            pricer = BaseDoubleBarriersPricer(**params)
            pv = pricer.get_pv()
            greeks = pricer.get_greeks()
            
            print(f"{spot:>12} {remaining_days:>10} {pv:>12.6f} {greeks['delta']:>12.6f} {greeks['gamma']:>12.6f} {greeks['vega']:>12.6f} {greeks['theta']:>12.6f} {greeks['rho']:>12.6f}")