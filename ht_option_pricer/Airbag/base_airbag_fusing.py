import numpy as np
import re
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgttrf, dgttrs
from ht_option_pricer.protos.protos import OptionType


class BaseAirbagFusingPricer:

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

    @staticmethod
    def __critical_point_grid(max_point, critical_point1, critical_point2, steps):
        success = False
        if critical_point2:
            critical_segment = round(abs(critical_point1 - critical_point2), 8)
            segment_num = max(int(critical_segment / max_point * steps), 2)
            interval = 0.0
            min_point = 0.0
            for i in range(int(segment_num * 0.9), segment_num * 2):
                interval = critical_segment / i
                match = re.search(r'\.(\d+)$', str(interval))
                if match and len(match.group(1)) <= 6:
                    success = True
                    break
            if success:
                steps = int(max_point / interval)
                left_point = min(critical_point1, critical_point2)
                left_num = int(left_point / max_point * steps)
                min_point = round(left_point - left_num * interval, 8)
                return np.arange(steps + 1) * interval + min_point, interval, steps

        segment_num = max(int(critical_point1 / max_point * steps) - 1, 1)
        interval = round(critical_point1 / segment_num, 4)
        min_point = critical_point1 - segment_num * interval
        return np.arange(steps + 1) * interval + min_point, interval, steps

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
            time_steps_per_day=1,           # 每日时间步数
            cal_vega=True,                  # 是否计算Vega
            cal_rho=True,                   # 是否计算Rho
            cal_phi=True,                   # 是否计算Phi
            quantity=1.0,                   # 交易数量
            grid_method='fixed',         # 网格生成方法，可选fixed或者critical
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
        self.grid_method = grid_method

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
        self.sign = config_map[self.option_type][0]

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
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0.0
        self.T_grid = np.arange(0, self.t_steps + 1) * self.dt
        self._t_max = t_max

        sigma3 = np.exp(
            (self.r - self.q - 0.5 * self.vol ** 2) * t_max
            + 3 * self.vol * np.sqrt(max(t_max, 1e-8))
        )
        s_max = max(2.0, sigma3) * max(self.strike, self.spot)

        if self.grid_method == 'critical':
            self.__calculate_critical_point_grid(s_max)
        elif self.grid_method == 'fixed':
            self.__calculate_fixed_grid(s_max)
        else:
            raise ValueError("grid_method must be 'critical' or 'fixed'")

        self.ki_grid_idx = int(np.argmin(np.abs(self.S_grid - self.ki_barrier)))
        self.ko_grid_idx = int(np.argmin(np.abs(self.S_grid - self.ko_barrier)))

    def __calculate_critical_point_grid(self, s_max):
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

        self.S_grid, self.delta_s, self.s_steps = self.__critical_point_grid(
            s_max, critical_point1, critical_point2, self.s_steps
        )

    def __calculate_fixed_grid(self, s_max):
        critical_points = sorted({
            p for p in (self.ki_barrier, self.ko_barrier)
            if p is not None and 0.0 < p < s_max
        })

        if len(critical_points) >= 2:
            p1, p2 = critical_points[:2]
            lengths = np.array([p1, p2 - p1, s_max - p2], dtype=float)
            intervals = np.maximum(np.rint(self.s_steps * lengths / s_max).astype(int), 2)
            diff = self.s_steps - int(intervals.sum())
            intervals[np.argmax(intervals)] += diff
            intervals = np.maximum(intervals, 2)

            n1, n2, n3 = intervals.astype(int)
            while n1 + n2 + n3 != self.s_steps:
                if n1 + n2 + n3 > self.s_steps:
                    idx = int(np.argmax([n1, n2, n3]))
                    if idx == 0 and n1 > 2:
                        n1 -= 1
                    elif idx == 1 and n2 > 2:
                        n2 -= 1
                    elif idx == 2 and n3 > 2:
                        n3 -= 1
                    else:
                        break
                else:
                    idx = int(np.argmax(lengths))
                    if idx == 0:
                        n1 += 1
                    elif idx == 1:
                        n2 += 1
                    else:
                        n3 += 1

            grid_left = np.linspace(0.0, p1, n1, endpoint=False)
            grid_middle = np.linspace(p1, p2, n2, endpoint=False)
            grid_right = np.linspace(p2, s_max, n3 + 1, endpoint=True)
            self.S_grid = np.concatenate([grid_left, grid_middle, grid_right])
        elif len(critical_points) == 1:
            p1 = critical_points[0]
            n1 = max(int(self.s_steps * p1 / s_max), 2)
            n1 = min(n1, self.s_steps - 2)
            grid_left = np.linspace(0.0, p1, n1, endpoint=False)
            grid_right = np.linspace(p1, s_max, self.s_steps - n1 + 1, endpoint=True)
            self.S_grid = np.concatenate([grid_left, grid_right])
        else:
            self.S_grid = np.linspace(0.0, s_max, self.s_steps + 1)

        self.delta_s = (self.S_grid[-1] - self.S_grid[0]) / (len(self.S_grid) - 1)
        self.s_steps = len(self.S_grid) - 1

    def __calculate_barrier_indices(self):

        S = self.S_grid
        all_ids = np.arange(len(S))

        if self.option_type == OptionType.call:
            ki_raw = np.where(S <= self.ki_barrier)[0]
            ko_raw = np.where(S >= self.ko_barrier)[0]
        else:
            ki_raw = np.where(S >= self.ki_barrier)[0]
            ko_raw = np.where(S <= self.ko_barrier)[0]

        self.ki_ids = ki_raw[(ki_raw > 0) & (ki_raw < len(S) - 1)]
        self.ko_ids = ko_raw[(ko_raw > 0) & (ko_raw < len(S) - 1)]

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
        if self.sign > 0:
            return np.maximum(spot_arr - self.strike, 0.0) * self.ko_participation * self.quantity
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
            ki_matrix[0, i] = ki_full[0]
            ki_matrix[-1, i] = ki_full[-1]
            ko_matrix[0, i] = ko_full[0]
            ko_matrix[-1, i] = ko_full[-1]

        return pv_matrix, ki_matrix, ko_matrix

    def __thomas_matrix(self):
        S = self.S_grid
        Si = S[1:-1]
        hm = Si - S[:-2]
        hp = S[2:] - Si

        d1_l = -hp / (hm * (hm + hp))
        d1_c = (hp - hm) / (hm * hp)
        d1_u = hm / (hp * (hm + hp))

        d2_l = 2.0 / (hm * (hm + hp))
        d2_c = -2.0 / (hm * hp)
        d2_u = 2.0 / (hp * (hm + hp))

        diff = 0.5 * self.vol ** 2 * Si ** 2
        drift = (self.r - self.q) * Si

        self.a = diff * d2_l + drift * d1_l
        self.b = diff * d2_c + drift * d1_c - self.r
        self.c = diff * d2_u + drift * d1_u

        N = len(S) - 2
        self.ab = np.zeros((3, N))
        self.ab[0, 1:] = -self.dt * self.c[:-1]
        self.ab[1, :] = 1.0 - self.dt * self.b
        self.ab[2, :-1] = -self.dt * self.a[1:]

        dl = self.ab[2, :-1].copy()
        d = self.ab[1, :].copy()
        du = self.ab[0, 1:].copy()
        self._gt_dl, self._gt_d, self._gt_du, self._gt_du2, self._gt_piv, self._gt_info = dgttrf(
            dl, d, du, overwrite_dl=True, overwrite_d=True, overwrite_du=True
        )

    def __thomas_solve(self, Z_input, Z_0, Z_1, dt=None):
        step = self.dt if dt is None else dt
        Z = Z_input.copy()
        Z[0] += self.a[0] * step * Z_0
        Z[-1] += self.c[-1] * step * Z_1

        if abs(step - self.dt) <= 1e-12 and getattr(self, '_gt_info', 1) == 0:
            x, info = dgttrs(
                self._gt_dl, self._gt_d, self._gt_du, self._gt_du2,
                self._gt_piv, Z, overwrite_b=1
            )
            if info == 0:
                return x

        ab = self.ab
        if abs(step - self.dt) > 1e-12:
            ab = np.zeros((3, len(Z_input)))
            ab[0, 1:] = -step * self.c[:-1]
            ab[1, :] = 1.0 - step * self.b
            ab[2, :-1] = -step * self.a[1:]
        return solve_banded((1, 1), ab, Z, overwrite_b=True)

    def __get_bc(self, tau):
        lower_s = self.S_grid[0]
        upper_s = self.S_grid[-1]
        lower_ki = self.__calc_ki_pv(lower_s, tau)
        upper_ki = self.__calc_ki_pv(upper_s, tau)
        ko_val = self._ko_bc

        if self.option_type == OptionType.call:
            return lower_ki, ko_val, lower_ki, ko_val
        return ko_val, upper_ki, ko_val, upper_ki

    def __apply_observation_condition(self, pv_matrix, ki_matrix, ko_matrix, col, tau):
        ki_matrix[:, col] = self.__calc_forward_grid(tau)
        ko_matrix[:, col] = self.__ko_payoff_grid(self.S_grid)
        if len(self.ki_ids) > 0:
            pv_matrix[self.ki_ids, col] = ki_matrix[self.ki_ids, col]
        if len(self.ko_ids) > 0:
            ko_pay = self.__ko_payoff_grid(self.S_grid[self.ko_ids])
            pv_matrix[self.ko_ids, col] = ko_pay
            ko_matrix[self.ko_ids, col] = ko_pay

    def calculate_pv_matrix(self):
        pv_matrix, ki_matrix, ko_matrix = self.set_matrix()
        self.__thomas_matrix()
        self._ko_bc = self.__calc_ko_pv(self.S_grid[self.ko_grid_idx])

        if self.obs_idx <= self.t_steps:
            self.__apply_observation_condition(pv_matrix, ki_matrix, ko_matrix, self.t_steps, 0.0)

        for i in range(self.t_steps - 1, self.obs_idx - 1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__thomas_solve(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_matrix[:, i] = self.__calc_forward_grid(tau)
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

            if (self.t_steps - i) % self.TimeStepsPerDay == 0:
                self.__apply_observation_condition(pv_matrix, ki_matrix, ko_matrix, i, tau)

        for i in range(self.obs_idx - 1, -1, -1):
            tau = self._t_max - self.T_grid[i]
            pv_lower, pv_upper, _, _ = self.__get_bc(tau)
            pv_matrix[1:-1, i] = self.__thomas_solve(pv_matrix[1:-1, i + 1], pv_lower, pv_upper)
            ki_matrix[:, i] = self.__calc_forward_grid(tau)
            ko_matrix[:, i] = self.__ko_payoff_grid(self.S_grid)

        if self.intraday:
            dt_intra = (self.val_int_idx - self.val_idx) / self.year_base
            tau_intra = max(self._t_max - dt_intra, 0.0)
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
        return self.sign * (spot - self.ki_barrier) <= 0 or self.sign * (spot - self.ko_barrier) >= 0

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
    import pandas as pd
    base_params = {
        'option_type': OptionType.call,
        'val_date': 0,
        'obs_start_date': 0,
        'vol': 0.09,
        'r': 0.03,
        'q': 0.03,
        'strike': 3497,
        'ki_barrier': 3419.83,
        'ko_barrier': 4546.1,
        'ki_strike': 3497,
        'ki_participation': 1.0,
        'ko_participation': 0.8,
        'quantity': 1,
        's_steps': 2000,
        'time_steps_per_day': 4,
        'cal_vega': True,
        'cal_rho': True,
        'cal_phi': True,
        'year_base': 245,
    }

    spot_list = [3497]
    # spot_list = np.linspace(2850, 3650, 81).tolist()
    remaining_days_list = [19]

    print(f"{'标的价格(S)':>12} {'剩余天数':>10} {'PV':>12} {'Delta':>12} {'Gamma':>12} {'Vega':>12} {'Theta':>12} {'Rho':>12}")
    print("-" * 100)
    result_list = []
    for spot in spot_list:
        for remaining_days in remaining_days_list:
            params = base_params.copy()
            params['spot'] = spot
            params['end_date'] = remaining_days
            
            pricer = BaseAirbagFusingPricer(**params)
            pv = pricer.get_pv()
            greeks = pricer.get_greeks()
            
            print(f"{spot:>12} {remaining_days:>10} {pv:>12.6f} {greeks['delta']:>12.6f} {greeks['gamma']:>12.6f} {greeks['vega']:>12.6f} {greeks['theta']:>12.6f} {greeks['rho']:>12.6f}")

            result_list.append({
                "标的价格": spot,
                "剩余天数": remaining_days,
                "期权PV": pv,
                "Delta": greeks['delta'],
                "Gamma": greeks['gamma'],
                "Vega": greeks['vega'],
                "Theta": greeks['theta'],
                "Rho": greeks['rho'],
            })
    # df = pd.DataFrame(result_list)
    # df.to_csv(r"D:\模型验证\正向熔断气囊greeks分析.csv")
