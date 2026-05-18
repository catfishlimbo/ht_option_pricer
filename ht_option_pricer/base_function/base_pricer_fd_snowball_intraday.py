import numpy as np
import pandas as pd
from ht_option_pricer.protos.protos import *
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgttrf, dgttrs


class BasePricerSnowball:

    def __init__(
            self,
            val_date,                               # 估值日期
            end_date,                               # 到期日
            notional,                               # 名义本金
            spot,                                   # 当前标的价格
            s0,                                     # 标的入场价格
            ko_barriers,                            # 敲出障碍边界（数组）
            ko_obs_dates,                           # 敲出观察日（数组）
            vol,                                    # 波动率
            r,                                      # 无风险利率
            q,                                      # 红利
            margin_rate,                            # 保证金率
            ko_coupons,                             # 敲出票息（数组），该票息为绝对票息，非年化
            no_ko_coupon,                           # 未敲出的红利票息， 绝对票息，非年化
            fixed_swap_coupons,                     # 互换票息（数组），绝对票息，非年化
            ki_flag,                                # 是否已经敲入
            ki_barrier,                             # 敲入边界
            strike,                                 # 执行价格
            enhanced_strike,                        # 增强雪球看涨期权的执行价
            enhanced_multiplier,                    # 增强雪球看涨期权的参与率
            phoenix_coupons,                        # 凤凰票息（数组），绝对票息非年化
            phoenix_barriers,                       # 凤凰票息的判断边界（数组）
            option_type,                            # 期权类型
            ki_multiplier,                          # 敲入杠杆率，默认为1
            year_base,                              # 每年的天数， 交易日算一般定为245
            s_steps,                                # S网格点切分的个数
            time_steps_per_day,                     # T网格点每日切分的个数，一般定为1
            ds,                                     # 计算希腊字母时差分的ds
            is_adjust,                              # 是否计算强制调整的pv和delta
            n,                                      # 计算平滑pv和delta所用的倍数n
            is_optimized,                           # 是否优化pv和Delta的计算逻辑
            cal_vega=True,                          # 是否计算Vega
            cal_rho=True,                           # 是否计算Rho
            cal_phi=True,                           # 是否计算Phi
    ):

        self.is_optimized = is_optimized

        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.val_date_int = val_date_int + self.val_int_idx
        self.end_idx = end_date - val_date_int
        self.expiry = (self.val_int_idx == self.end_idx)
        self.end_date = end_date
        if not self.expiry:
            self.val_date = val_date
        else:
            self.val_date = self.end_date

        self.ko_obs_dates = ko_obs_dates

        # 奇异需求(20250403)：强行将除end date外的收盘估值按照次日开盘估值进行计算。
        # 如val_date = 2，则实际按照val_date = 2.00001计算，即第三日刚开盘的时点
        # if not self.expiry:
        #     self.val_date = val_date if (val_date - int(val_date) > 0) else val_date + 0.00001
        #     self.val_date_int = int(self.val_date)
        # else:
        #     self.val_date = self.end_date
        #     self.val_date_int = self.end_date

        self.option_type = option_type
        if self.option_type == OptionType.call:
            self.sign = 1
        elif self.option_type == OptionType.put:
            self.sign = -1
        else:
            raise Exception('Wrong Option Type!')

        self.notional = notional
        self.spot = spot
        self.s0 = s0
        self.vol = vol
        self.r = r
        self.q = q
        self.margin_rate = margin_rate
        self.phoenix_barriers = phoenix_barriers
        self.phoenix_coupons = phoenix_coupons
        self.no_ko_coupon = no_ko_coupon
        self.year_base = year_base
        self.ki_flag = ki_flag
        self.ki_barrier = ki_barrier
        self.ki_multiplier = ki_multiplier
        self.strike = strike
        self.enhanced_strike = enhanced_strike
        self.enhanced_multiplier = enhanced_multiplier
        self.TimeStepsPerDay = time_steps_per_day
        self.s_steps = s_steps
        self.n = n

        self.left_obs_num = (self.ko_obs_dates >= self.val_date_int).sum()
        self.ko_barriers = ko_barriers[-self.left_obs_num:]
        self.ko_coupons = ko_coupons[-self.left_obs_num:]
        self.swap_coupons = fixed_swap_coupons[-self.left_obs_num:]

        self.ds = ds
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001

        self.calculate_grid()
        self.ki_matrix, self.noki_matrix, self.noki_matrix2 = self.calculate_pv_matrix()

        if cal_vega:
            self.ki_matrix_vol_up, self.noki_matrix_vol_up = self.calculate_pv_matrix_vol_up()
        else:
            self.ki_matrix_vol_up, self.noki_matrix_vol_up = self.ki_matrix, self.noki_matrix  # 不计算vega， vega = 0

        if cal_rho:
            self.ki_matrix_r_up, self.noki_matrix_r_up = self.calculate_pv_matrix_r_up()
        else:
            self.ki_matrix_r_up, self.noki_matrix_r_up = self.ki_matrix, self.noki_matrix  # 不计算rho， rho = 0

        if cal_phi:
            self.ki_matrix_q_up, self.noki_matrix_q_up = self.calculate_pv_matrix_q_up()
        else:
            self.ki_matrix_q_up, self.noki_matrix_q_up = self.ki_matrix, self.noki_matrix  # 不计算phi， phi = 0

        if is_adjust:
            self.adjust_para(n=self.n)

    def calculate_grid(self):
        t_max = (self.end_idx - self.val_int_idx) / self.year_base
        self.t_steps = int((self.end_idx - self.val_int_idx) * self.TimeStepsPerDay)
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0
        self.T_grid = np.array([i * self.dt for i in range(0, self.t_steps + 1, 1)])

        sigma3 = np.exp((self.r - self.q - 0.5 * self.vol ** 2) * t_max + 3 * self.vol * np.sqrt(t_max))
        s_max = max(2, sigma3) * max(self.spot, self.s0)
        s_min = 0
        self.ds_grid = (s_max - s_min) / self.s_steps
        self.S_grid = np.array([s_min + j * self.ds_grid for j in range(0, self.s_steps + 1, 1)])

    def lu_solve(self):
        J = self.S_grid[1: -1] / self.ds_grid
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        self.A = sp.diags([self.a[1:], b, self.c[:-1]], [-1, 0, 1], format='csc')
        self.Q = sp.eye(len(self.S_grid) - 2)
        P = self.Q - self.dt * self.A
        self.Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

    def thomas_solve_init(self):
        J = self.S_grid[1: -1] / self.ds_grid
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        self.A = sp.diags([self.a[1:], b, self.c[:-1]], [-1, 0, 1], format='csc')
        self.Q = sp.eye(len(self.S_grid) - 2)

        N = len(self.S_grid) - 2
        self.ab = np.zeros((3, N))
        self.ab[0, 1:] = -self.dt * self.c[:-1]
        self.ab[1, :] = 1 - self.dt * b
        self.ab[2, :-1] = -self.dt * self.a[1:]

        dl = self.ab[2, :-1].copy()
        d = self.ab[1, :].copy()
        du = self.ab[0, 1:].copy()
        dl, d, du, du2, piv, info = dgttrf(dl, d, du, overwrite_dl=True, overwrite_d=True, overwrite_du=True)
        self._gt_dl = dl
        self._gt_d = d
        self._gt_du = du
        self._gt_du2 = du2
        self._gt_piv = piv
        self._gt_info = info

    def thomas_solve(self, z_input, dt=None):
        if dt is None or abs(dt - self.dt) <= 1e-9:
            if getattr(self, '_gt_info', 1) == 0:
                x, info = dgttrs(self._gt_dl, self._gt_d, self._gt_du, self._gt_du2, self._gt_piv, z_input, trans='N', overwrite_b=True)
                if info == 0:
                    return x
            return solve_banded((1, 1), self.ab, z_input, overwrite_b=True)

        if dt is not None and (abs(dt - self.dt) > 1e-9 or not hasattr(self, 'ab')):
            J = self.S_grid[1: -1] / self.ds_grid
            a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
            b = -(self.vol * J) ** 2 - self.r
            c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)
            
            N = len(self.S_grid) - 2
            ab = np.zeros((3, N))
            ab[0, 1:] = -dt * c[:-1]
            ab[1, :] = 1 - dt * b
            ab[2, :-1] = -dt * a[1:]
        else:
            ab = self.ab
            
        return solve_banded((1, 1), ab, z_input, overwrite_b=True)

    def intraday_value(self, z_input, dt):
        Z = z_input[1: -1].copy()
        Z[0] += self.a[0] * dt * z_input[0]
        Z[-1] += self.c[-1] * dt * z_input[-1]
        return self.thomas_solve(Z, dt)

    def calculate_pv_matrix_vol_up(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        matrix_vol_ki, matrix_vol_noki = self.calculate_pv_matrix()[:2]
        self.vol = vol0
        return matrix_vol_ki, matrix_vol_noki

    def calculate_pv_matrix_r_up(self):
        r0 = self.r
        self.r = r0 + self.dr
        matrix_r_ki, matrix_r_noki = self.calculate_pv_matrix()[:2]
        self.r = r0
        return matrix_r_ki, matrix_r_noki

    def calculate_pv_matrix_q_up(self):
        q0 = self.q
        self.q = q0 + self.dq  # 变动千1计算关于q的导数
        matrix_q_ki, matrix_q_noki = self.calculate_pv_matrix()[:2]
        self.q = q0
        return matrix_q_ki, matrix_q_noki

    def get_pv(self, spot=None, ki_flag=False):
        spot = self.spot if spot is None else spot
        if self.ki_flag or ki_flag:
            return np.interp(spot, self.S_grid, self.ki_matrix[:, 0])
        else:
            return np.interp(spot, self.S_grid, self.noki_matrix[:, 0])

    def get_pv_t2(self, spot=None, ki_flag=False):
        spot = self.spot if spot is None else spot
        if self.expiry:
            return np.zeros_like(spot, dtype=float) if hasattr(spot, '__len__') else 0.0

        matrix = self.ki_matrix if (self.ki_flag or ki_flag) else self.noki_matrix

        if self.intraday:
            dt = (self.val_int_idx - self.val_idx) / self.year_base
            intraday_pv = self.intraday_value(matrix[:, self.TimeStepsPerDay], dt)
            return np.interp(spot, self.S_grid[1: -1], intraday_pv)
        else:
            return np.interp(spot, self.S_grid, matrix[:, self.TimeStepsPerDay])

    def get_delta(self, spot=None, ds=None):
        spot = spot if spot else self.spot
        ds_ = spot * (ds if ds else self.ds)
        pv_spot2 = self.get_pv(spot + ds_)
        pv_spot1 = self.get_pv(spot - ds_)
        delta = (pv_spot2 - pv_spot1) / (2 * ds_)
        return delta

    def get_gamma(self, spot=None, ds=None):
        spot = spot if spot else self.spot
        ds_ = spot * (ds if ds else self.ds)
        pv = self.get_pv(spot)
        pv_spot2 = self.get_pv(spot + ds_)
        pv_spot1 = self.get_pv(spot - ds_)
        gamma = (pv_spot2 + pv_spot1 - 2 * pv) / (ds_ ** 2)
        return gamma

    def get_delta_gamma(self, spot=None, ds=None):
        spot = spot if spot else self.spot
        ds_ = spot * (ds if ds else self.ds)
        pv = self.get_pv(spot)
        pv_spot2 = self.get_pv(spot + ds_)
        pv_spot1 = self.get_pv(spot - ds_)
        delta = (pv_spot2 - pv_spot1) / (2 * ds_)
        gamma = (pv_spot2 + pv_spot1 - 2 * pv) / (ds_ ** 2)
        return delta, gamma

    def get_vega(self, spot=None):
        spot = spot if spot else self.spot
        if self.ki_flag:
            pv_v2 = np.interp(spot, self.S_grid, self.ki_matrix_vol_up[:, 0])
        else:
            pv_v2 = np.interp(spot, self.S_grid, self.noki_matrix_vol_up[:, 0])
        return pv_v2 - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.expiry:
            return 0.0
        pv_t2 = self.get_pv_t2(spot)
        return pv_t2 - self.get_pv(spot)

    def get_theta2(self, spot=None, ki_flag=False):
        spot = spot if spot else self.spot
        if self.expiry:
            return 0.0

        matrix = self.ki_matrix if (self.ki_flag or ki_flag) else self.noki_matrix2

        if self.val_date2 != int(self.val_date2):
            if self.val_date2 > self.val_date_int:
                dt = (self.val_date_int + 1 - self.val_date2) / self.year_base
                target_col = 2 * self.TimeStepsPerDay
            elif self.val_date2 < self.val_date_int:
                dt = (self.val_date_int - self.val_date2) / self.year_base
                target_col = self.TimeStepsPerDay
            if target_col >= matrix.shape[1]:
                pv_t2 = np.zeros_like(spot, dtype=float) if hasattr(spot, '__len__') else 0.0
            else:
                intraday_pv = self.intraday_value(matrix[:, target_col], dt)
                pv_t2 = np.interp(spot, self.S_grid[1: -1], intraday_pv)
        else:
            target_col = self.TimeStepsPerDay
            if target_col >= matrix.shape[1]:
                pv_t2 = np.zeros_like(spot, dtype=float) if hasattr(spot, '__len__') else 0.0
            else:
                pv_t2 = np.interp(spot, self.S_grid, matrix[:, target_col])

        return pv_t2 - self.get_pv2(spot)

    def get_rho(self, spot=None):
        spot = spot if spot else self.spot
        if self.ki_flag:
            pv_r2 = np.interp(spot, self.S_grid, self.ki_matrix_r_up[:, 0])
        else:
            pv_r2 = np.interp(spot, self.S_grid, self.noki_matrix_r_up[:, 0])
        return pv_r2 - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        if self.ki_flag:
            pv_q2 = np.interp(spot, self.S_grid, self.ki_matrix_q_up[:, 0])
        else:
            pv_q2 = np.interp(spot, self.S_grid, self.noki_matrix_q_up[:, 0])
        return pv_q2 - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        pv_spot2 = self.get_pv(spot + ds)
        pv_spot1 = self.get_pv(spot - ds)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        if self.expiry:
            delta_t2 = 0
        else:
            pv_spot2_t2 = self.get_pv_t2(spot + ds)
            pv_spot1_t2 = self.get_pv_t2(spot - ds)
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

        if self.ki_flag:
            pv_spot2_q2 = np.interp(spot2, self.S_grid, self.ki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.S_grid, self.ki_matrix_q_up[:, 0])
        else:
            pv_spot2_q2 = np.interp(spot2, self.S_grid, self.noki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.S_grid, self.noki_matrix_q_up[:, 0])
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

        if self.expiry:
            theta = 0.0
            delta_t2 = 0.0
        else:
            pv_t2 = self.get_pv_t2(spot)
            pv_spot2_t2 = self.get_pv_t2(spot + ds)
            pv_spot1_t2 = self.get_pv_t2(spot - ds)
            theta = pv_t2 - pv0
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)
            
        greeks['theta'] = theta
        greeks['dddt'] = delta_t2 - delta

        if self.ki_flag:
            pv_v2 = np.interp(spot, self.S_grid, self.ki_matrix_vol_up[:, 0])
            pv_r2 = np.interp(spot, self.S_grid, self.ki_matrix_r_up[:, 0])
            pv_q2 = np.interp(spot, self.S_grid, self.ki_matrix_q_up[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.S_grid, self.ki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.S_grid, self.ki_matrix_q_up[:, 0])
        else:
            pv_v2 = np.interp(spot, self.S_grid, self.noki_matrix_vol_up[:, 0])
            pv_r2 = np.interp(spot, self.S_grid, self.noki_matrix_r_up[:, 0])
            pv_q2 = np.interp(spot, self.S_grid, self.noki_matrix_q_up[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.S_grid, self.noki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.S_grid, self.noki_matrix_q_up[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        greeks['vega'] = pv_v2 - pv0
        greeks['rho'] = pv_r2 - pv0
        greeks['phi'] = pv_q2 - pv0
        greeks['dddq'] = delta_q2 - delta

        return greeks
    
    def adjust_para(self, n):

        self.lower_limit = self.ki_barrier - n * self.s0 * self.vol / np.sqrt(self.year_base)
        self.upper_limit = self.ki_barrier + n * self.s0 * self.vol / np.sqrt(self.year_base)
        # print(self.lower_limit, self.upper_limit)

        df = pd.DataFrame({'spot': self.S_grid, 'pv': self.noki_matrix[:, 0]})
        idx = df.loc[(df['spot'] >= self.lower_limit) & (df['spot'] <= self.ki_barrier), 'pv'].idxmin()
        self.spot_lower = df.loc[idx, 'spot']
        self.pv_lower = df.loc[idx, 'pv']

        idx_ki = np.where(df['spot'] >= self.ki_barrier)[0][0]
        temp_array = np.where(
            df.loc[(df['spot'] >= self.ki_barrier) & (df['spot'] <= self.upper_limit), 'pv'] - self.pv_lower < 0
        )[0]
        if len(temp_array) == 0:
            self.spot_upper = self.spot_lower
        else:
            idx_upper = np.where(
                df.loc[(df['spot'] >= self.ki_barrier) & (df['spot'] <= self.upper_limit), 'pv'] - self.pv_lower < 0
            )[0][0] + idx_ki
            self.spot_upper = df.loc[idx_upper, 'spot']

    def get_adjust_pv(self, spot=None, n=1):

        spot = self.spot if spot is None else spot

        if self.ki_flag:
            return np.interp(spot, self.S_grid, self.ki_matrix[:, 0])

        else:
            if n != self.n:
                self.adjust_para(n=n)
            if (spot >= self.spot_lower) & (spot <= self.spot_upper):
                return self.pv_lower
            else:
                return np.interp(spot, self.S_grid, self.noki_matrix[:, 0])

    def get_adjust_delta(self, spot=None, n=1, t_limit=0.01, ds=None):

        """
        入参说明：
        -    spot:  标的价格
        -       n:  选取平滑区间的倍数。KI ± s0 * N * daily_vol
        - t_limit:  标志剩余日内时间。当剩余日内时间 ≤ t_limit时，将spot突破敲入价的delta强制矫正为线性
        -      ds:  spot差分间距
        """

        spot = spot if spot else self.spot
        ds = ds if ds else self.ds

        if n != self.n:
            self.adjust_para(n=n)
        delta_origin = self.get_delta(spot=spot, ds=ds)

        if (spot >= self.lower_limit) and (spot <= self.upper_limit):
            delta_res = min(delta_origin, self.get_delta(self.lower_limit))
        else:
            delta_res = delta_origin

        # 剩余日内时间不足t_limit时，将spot突破敲入价的delta强制矫正为线性
        if (t_limit != 0) and \
                (round(self.val_date_int + 1 - self.val_date, 5) <= t_limit) and \
                (self.sign * (spot - self.ki_barrier) <= 0):
            spot = spot if spot else self.spot
            ds_ = spot * self.ds
            pv_spot2 = self.get_pv(spot + ds_, ki_flag=True)
            pv_spot1 = self.get_pv(spot - ds_, ki_flag=True)
            delta_res = (pv_spot2 - pv_spot1) / (2 * ds_)

        # 当天为观察日且spot超过敲出价，立即矫正为线性
        elif (self.next_ko_info[0] == 0) and (self.sign * (spot - self.next_ko_info[1]) >= 0):
            delta_res = self.get_delta(spot=self.next_ko_info[1] * (1 + self.sign * 0.3))

        else:
            pass

        return delta_res

    def get_pv2(self, spot=None):
        spot = self.spot if spot is None else spot
        if self.ki_flag:
            return np.interp(spot, self.S_grid, self.ki_matrix[:, 0])
        else:
            return np.interp(spot, self.S_grid, self.noki_matrix2[:, 0])

    def get_delta2(self, spot=None, ds=None):
        spot = spot if spot else self.spot
        ds_ = spot * (ds if ds else self.ds)
        pv_spot2 = self.get_pv2(spot + ds_)
        pv_spot1 = self.get_pv2(spot - ds_)
        delta = (pv_spot2 - pv_spot1) / (2 * ds_)
        return delta

        
