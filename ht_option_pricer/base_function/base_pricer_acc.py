import numpy as np
from math import sqrt, exp
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgttrf, dgttrs
from ht_option_pricer.protos.protos import *
from ht_option_pricer.base_function.critical_point_grid import CriticalPointGrid


class BasePricerAcc:

    """
    累计 base pricer
    - 敲入判断：<或>，敲入点不算敲入
    - 敲入建仓数量 =（单日敲入数量*剩余天数（含当日）+敲入额外观察数量）
    - KI_ACC对冲调整：日内时间≤0.01时，若spot涨破/跌破敲入价（不含），按照线性计算delta；pv不作调整，仍为模型估值
    - 计算delta差分用千5
    """

    t_steps: int
    dt: float
    delta_s: float
    T_grid: np.ndarray
    S_grid: np.ndarray
    ki_ids: np.ndarray
    a: np.ndarray
    c: np.ndarray
    A: np.ndarray
    Q: np.ndarray

    def __init__(
            self,
            val_date,                               # 估值日
            obs_date,                               # 观察起始日
            end_date,                               # 到期日
            spot,                                   # 当前标的价格
            vol,                                    # 波动率
            r,                                      # 无风险利率
            q,                                      # 红利
            strike,                                 # 执行价
            ki_barrier,                             # 敲入障碍价
            ki_strike,                              # 建仓价
            leverage,                               # 每日线性倍数
            final_position_quantity,                # 最后一日的线性倍数
            base_quantity,                          # 每日数量
            option_type,                            # 期权类型
            acc_type,                               # 累计类型：普通累计/建仓累计
            obs_price_list=None,                    # 已过观察日的收盘价格序列，默认为None，不输入则不考虑已派息部分value
            year_base=245,                          # 每年的天数， 交易日算一般定为245
            s_steps=2000,                           # S网格点切分的个数
            time_steps_per_day=1,                   # T网格点每日切分的个数，一般定为1
            cal_vega=True,                          # 是否计算Vega
            cal_rho=False,                           # 是否计算Rho
            cal_phi=False,                           # 是否计算Phi
            fusing=False,                           # 敲出后是否熔断
    ):
        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.end_idx = end_date - val_date_int
        self.obs_idx = max(int(obs_date) - int(np.ceil(val_date)), 0)
        self.expiry = (self.val_int_idx == self.end_idx)

        self.spot = spot
        self.vol = vol
        self.r = r
        self.q = q
        self.option_type = option_type
        self.base_quantity = base_quantity
        self.leverage = leverage
        self.final_position_quantity = final_position_quantity
        self.strike = strike
        self.obs_price_list = obs_price_list
        self.option_type = option_type
        self.year_base = year_base
        self.TimeStepsPerDay = time_steps_per_day
        self.s_steps = s_steps
        self.fusing = fusing
        self.acc_type = acc_type
        self.obs_value = 0

        self.ds = 0.005
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001

        self.cal_rho = cal_rho
        self.cal_phi = cal_phi

        config_map = {OptionType.call: (1, 0, -1),
                      OptionType.put: (-1, -1, 0)}
        if self.option_type not in config_map.keys():
            raise ValueError('Wrong Option Type!')
        self.sign, self.idx_1, self.idx_2 = config_map[self.option_type]

        if hasattr(self, 'barrier') and hasattr(self, 'payoff'):
            self.ko_strike = self.barrier - self.sign * self.payoff

        self.__calculate_grid()
        S_grid_ids = np.arange(0, len(self.S_grid), 1)
        if self.acc_type == AccType.KI_ACC:
            self.ki_barrier = ki_barrier
            self.ki_strike = ki_strike
        else:
            self.ki_barrier = self.ki_strike = self.strike
        self.ki_ids = np.where(self.sign * (self.S_grid - self.ki_barrier) < 0)[0]
        self.noki_ids = np.delete(S_grid_ids, self.ki_ids)

        if self.fusing and hasattr(self, 'barrier'):
            self.ko_ids = np.where(self.sign * (self.S_grid - self.barrier) >= 0)

        self.pv_matrix, self.ki_matrix = self.calculate_pv_matrix()

        if cal_vega:
            self.pv_matrix_vol_up, self.ki_matrix_vol_up = self.calculate_pv_matrix_vol_up()
        else:
            self.pv_matrix_vol_up = self.pv_matrix
            self.ki_matrix_vol_up = self.ki_matrix

        if cal_rho:
            self.pv_matrix_r_up = self.calculate_pv_matrix_r_up()
        else:
            self.pv_matrix_r_up = self.pv_matrix

        if cal_phi:
            self.pv_matrix_q_up = self.calculate_pv_matrix_q_up()
        else:
            self.pv_matrix_q_up = self.pv_matrix

    def __calculate_grid(self):

        t_max = (self.end_idx - self.val_int_idx) / self.year_base
        self.t_steps = int((self.end_idx - self.val_int_idx) * self.TimeStepsPerDay)
        self.dt = t_max / self.t_steps if self.t_steps > 0 else 0
        self.T_grid = np.array([i * self.dt for i in range(0, self.t_steps + 1, 1)])

        sigma3 = np.exp((self.r - self.q - 0.5 * self.vol ** 2) * t_max + 3 * self.vol * np.sqrt(t_max))
        s_max = max(2, sigma3) * max(self.strike, self.spot)
        critical_point2 = self.barrier if hasattr(self, 'barrier') and self.barrier < s_max else None
        critical_point_grid = CriticalPointGrid(
            max_point=s_max,
            critical_point1=self.strike,
            critical_point2=critical_point2,
            steps=self.s_steps
        )
        self.S_grid = critical_point_grid.set_grid()
        self.delta_s = critical_point_grid.interval
        self.s_steps = critical_point_grid.steps

    def ki_payment(self, spot, idx):
        # Support scalar or array idx
        quantity_a = self.base_quantity * self.leverage * (self.t_steps + 1 - np.maximum(idx, self.obs_idx))
        
        # If idx is array, reshape for broadcasting if spot is array
        if isinstance(idx, np.ndarray) and isinstance(spot, np.ndarray) and spot.ndim == 1:
             # spot shape (S,), idx shape (T,) -> result shape (S, T)
             # Use outer product logic: payoff(spot) [S, 1] * quantity(idx) [1, T]
             payoff_part = self.sign * (spot - self.ki_strike)
             total_quantity = quantity_a + self.final_position_quantity
             return np.outer(payoff_part, total_quantity)
             
        return self.sign * (spot - self.ki_strike) * (quantity_a + self.final_position_quantity)

    def daily_payment(self, spot):
        return 0

    def __thomas_matrix(self):
        # 隐式差分
        J = self.S_grid[1: -1] / self.delta_s
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        # Thomas algorithm (solve_banded) preparation
        # P = I - dt * A
        # P diagonals:
        # Lower (a): -dt * self.a[1:]
        # Main (b): 1 - dt * b
        # Upper (c): -dt * self.c[:-1]
        
        # solve_banded expects matrix ab of shape (u + l + 1, N)
        # For tridiagonal: u=1, l=1 -> shape (3, N)
        # Row 0: Upper diagonal (first element is ignored)
        # Row 1: Main diagonal
        # Row 2: Lower diagonal (last element is ignored)
        
        N = len(self.S_grid) - 2
        self.ab = np.zeros((3, N))
        
        # P_upper = -dt * c
        self.ab[0, 1:] = -self.dt * self.c[:-1]
        
        # P_main = 1 - dt * b
        self.ab[1, :] = 1 - self.dt * b
        
        # P_lower = -dt * a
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

    def __thomas_solve(self, Z_input, Z_0, Z_1, dt=None, Pinv=None):
        # If dt is different (e.g. intraday), we need to recompute ab
        # But for standard steps, dt is self.dt and ab is precomputed
        
        if dt is None or abs(dt - self.dt) <= 1e-9:
            Z = Z_input.copy()
            Z[0] += self.a[0] * self.dt * Z_0
            Z[-1] += self.c[-1] * self.dt * Z_1
            
            if getattr(self, '_gt_info', 1) == 0:
                x, info = dgttrs(self._gt_dl, self._gt_d, self._gt_du, self._gt_du2, self._gt_piv, Z, overwrite_b=1)
                if info == 0:
                    return x
            return solve_banded((1, 1), self.ab, Z, overwrite_b=True)

        if dt and abs(dt - self.dt) > 1e-9:
            # Temporary matrix for different dt
            N = len(self.S_grid) - 2
            ab = np.zeros((3, N))
            
            # Recalculate diagonals for custom dt
            J = self.S_grid[1: -1] / self.delta_s
            a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
            b = -(self.vol * J) ** 2 - self.r
            c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)
            
            ab[0, 1:] = -dt * c[:-1]
            ab[1, :] = 1 - dt * b
            ab[2, :-1] = -dt * a[1:]

            Z = Z_input.copy()
            Z[0] += self.a[0] * dt * Z_0
            Z[-1] += self.c[-1] * dt * Z_1
            return solve_banded((1, 1), ab, Z, overwrite_b=True)
        else:
            # Should not happen given the first if check, but for safety:
            ab = self.ab
            Z = Z_input.copy()
            Z[0] += self.a[0] * self.dt * Z_0
            Z[-1] += self.c[-1] * self.dt * Z_1
            return solve_banded((1, 1), ab, Z, overwrite_b=True)

    def set_matrix(self):

        pv_matrix = np.zeros([self.s_steps + 1, self.t_steps + 1], dtype=float)
        ki_matrix = np.zeros([self.s_steps + 1, self.t_steps + 1], dtype=float)

        # Set knock-in matrix
        # Vectorized calculation
        indices = np.arange(self.obs_idx, self.t_steps + 1)
        ki_matrix[:, indices] = self.ki_payment(self.S_grid, indices)

        if self.obs_idx > 0:
            indices = np.arange(self.obs_idx)
            discount_factors = np.exp(-self.r * (self.T_grid[self.obs_idx] - self.T_grid[indices]))
            ki_matrix[:, indices] = ki_matrix[:, self.obs_idx][:, np.newaxis] * discount_factors

        # Terminal
        pv_matrix[self.noki_ids, self.t_steps] = self.daily_payment(self.S_grid[self.noki_ids])
        pv_matrix[self.ki_ids, self.t_steps] = ki_matrix[self.ki_ids, self.t_steps]

        # Boundary (knock in)
        pv_matrix[self.idx_1, self.obs_idx: -1] = ki_matrix[self.idx_1, self.obs_idx + 1:].copy()
        pv_matrix[self.idx_1, : self.obs_idx] = ki_matrix[self.idx_1, : self.obs_idx].copy()

        # Boundary (knock out)
        for i in range(0, self.t_steps):
            acc_start_idx = max(i, self.obs_idx)
            # Vectorized inner loop
            if self.t_steps + 1 > acc_start_idx + 1 if i >= self.obs_idx else acc_start_idx:
                j_indices = np.arange(acc_start_idx + 1 if i >= self.obs_idx else acc_start_idx, self.t_steps + 1)
                terms = self.T_grid[j_indices] - self.T_grid[i]
                spots = self.S_grid[self.idx_2] * np.exp((self.r - self.q) * terms)
                payments = self.daily_payment(spots)
                pv_matrix[self.idx_2, i] = np.sum(payments * np.exp(-self.r * terms))
            else:
                pv_matrix[self.idx_2, i] = 0

        return pv_matrix, ki_matrix

    def calculate_pv_matrix(self):
        if self.obs_price_list is not None:
            self.obs_value = np.sum(self.daily_payment(np.array(self.obs_price_list)))

        pv_matrix, ki_matrix = self.set_matrix()
        self.__thomas_matrix()

        # Pre-calculate daily payments to avoid repeated calls
        daily_payment_grid = self.daily_payment(self.S_grid)
        
        # Handle ko_ids (extract from tuple if necessary)
        if hasattr(self, 'ko_ids'):
            ko_ids = self.ko_ids[0] if isinstance(self.ko_ids, tuple) else self.ko_ids
        else:
            ko_ids = np.array([], dtype=np.int64)

        for i in range(self.t_steps - 1, self.obs_idx - 1, -1):
            if self.acc_type == AccType.KI_ACC:
                pv_matrix[self.ki_ids, i + 1] = ki_matrix[self.ki_ids, i + 1].copy()
            pv_matrix[1: -1, i] = self.__thomas_solve(pv_matrix[1: -1, i + 1], pv_matrix[0, i], pv_matrix[-1, i])
            if self.fusing:
                pv_matrix[ko_ids, i] = daily_payment_grid[ko_ids] * (self.t_steps - i)
            pv_matrix[:, i] += daily_payment_grid

        if self.acc_type == AccType.KI_ACC:
            pv_matrix[self.ki_ids, self.obs_idx] = ki_matrix[self.ki_ids, self.obs_idx].copy()
        for i in range(self.obs_idx - 1, -1, -1):
            pv_matrix[1: -1, i] = self.__thomas_solve(pv_matrix[1: -1, i + 1], pv_matrix[0, i], pv_matrix[-1, i])

        if self.intraday:
            dt = (self.val_int_idx - self.val_idx) / self.year_base
            pv_matrix[1: -1, 0] = self.__thomas_solve(pv_matrix[1: -1, 0], pv_matrix[0, 0], pv_matrix[-1, 0], dt)

        if self.acc_type == AccType.KI_ACC:
            return pv_matrix[:, :2] + self.obs_value, ki_matrix[:, :2] + self.obs_value
        else:
            return pv_matrix[:, :2] + self.obs_value, pv_matrix[:, :2] + self.obs_value

    def calculate_pv_matrix_vol_up(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        pv_matrix_vol_up, ki_matrix_vol_up = self.calculate_pv_matrix()
        self.vol = vol0
        return pv_matrix_vol_up, ki_matrix_vol_up

    def calculate_pv_matrix_r_up(self):
        r0 = self.r
        self.r = r0 + self.dr
        pv_matrix_r_up = self.calculate_pv_matrix()[0]
        self.r = r0
        return pv_matrix_r_up

    def calculate_pv_matrix_q_up(self):
        q0 = self.q
        self.q = q0 + self.dq
        pv_matrix_q_up = self.calculate_pv_matrix()[0]
        self.q = q0
        return pv_matrix_q_up

    def is_ki_intraday(self, spot):
        return round(self.val_int_idx - self.val_idx, 2) <= 0.01 and self.sign * (spot - self.ki_barrier) < 0

    def is_ki_ko(self, spot):
        if hasattr(self, 'barrier'):
            return self.sign * (spot - self.ki_barrier) < 0 or (self.fusing and self.sign * (spot - self.barrier) > 0)
        else:
            return self.sign * (spot - self.ki_barrier) < 0

    def get_pv(self, spot=None, ki_flag=False):
        spot = self.spot if spot is None else spot
        if ki_flag:
            return np.interp(spot, self.S_grid, self.ki_matrix[:, 0])
        else:
            return np.interp(spot, self.S_grid, self.pv_matrix[:, 0])

    def get_pv_t2(self, spot=None, ki_ko_flag=False):
        spot = self.spot if spot is None else spot
        if ki_ko_flag:
            return np.zeros_like(spot, dtype=float)
        else:
            if self.intraday:
                dt = (self.val_int_idx - self.val_idx) / self.year_base
                intraday_pv = self.__thomas_solve(self.pv_matrix[1: -1, self.TimeStepsPerDay],
                                              self.pv_matrix[0, self.TimeStepsPerDay],
                                              self.pv_matrix[-1, self.TimeStepsPerDay], dt)
                return np.interp(spot, self.S_grid[1: -1], intraday_pv)
            return np.interp(spot, self.S_grid, self.pv_matrix[:, self.TimeStepsPerDay])

    def get_pv_v2(self, spot=None, ki_flag=False):
        spot = self.spot if spot is None else spot
        if ki_flag:
            return np.interp(spot, self.S_grid, self.ki_matrix_vol_up[:, 0])
        else:
            return np.interp(spot, self.S_grid, self.pv_matrix_vol_up[:, 0])
    
    def get_pv_q2(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.S_grid, self.pv_matrix_q_up[:, 0])
        
    def get_pv_r2(self, spot=None):
        spot = self.spot if spot is None else spot
        return np.interp(spot, self.S_grid, self.pv_matrix_r_up[:, 0])

    def get_delta(self, spot=None, bump=None):
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        ki_flag = self.is_ki_intraday(spot)
        pv_spot2 = self.get_pv(spot + ds, ki_flag)
        pv_spot1 = self.get_pv(spot - ds, ki_flag)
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

    def get_vega(self, spot=None):
        spot = spot if spot else self.spot
        pv_v2 = np.interp(spot, self.S_grid, self.pv_matrix_vol_up[:, 0])
        return pv_v2 - self.get_pv(spot)

    def get_theta(self, spot=None):
        spot = spot if spot else self.spot
        if self.val_idx >= self.end_idx:
            return 0.0
        else:
            if self.expiry:
                pv_t2 = 0
            else:
                pv_t2 = self.get_pv_t2(spot)
            today_payment = self.daily_payment(spot)
            return pv_t2 + today_payment - self.get_pv(spot)

    def get_rho(self, spot=None):
        spot = spot if spot else self.spot
        pv_r2 = np.interp(spot, self.S_grid, self.pv_matrix_r_up[:, 0])
        return pv_r2 - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        pv_q2 = np.interp(spot, self.S_grid, self.pv_matrix_q_up[:, 0])
        return pv_q2 - self.get_pv(spot)

    def get_dddt(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        delta = self.get_delta(spot)

        ki_ko_flag = self.is_ki_ko(spot)
        if self.expiry:
            delta_t2 = 0
        else:
            pv_spot2_t2 = self.get_pv_t2(spot + ds, ki_ko_flag)
            pv_spot1_t2 = self.get_pv_t2(spot - ds, ki_ko_flag)
            delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)

        return delta_t2 - delta

    def get_dddv(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot1 = spot - ds
        spot2 = spot + ds
        pv_spot2 = self.get_pv(spot2)
        pv_spot1 = self.get_pv(spot1)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        ki_flag = self.is_ki_intraday(spot)
        pv_spot2_v2 = self.get_pv_v2(spot2, ki_flag)
        pv_spot1_v2 = self.get_pv_v2(spot1, ki_flag)
        delta_v2 = (pv_spot2_v2 - pv_spot1_v2) / (2 * ds)

        return delta_v2 - delta

    def get_dddq(self, spot=None):
        spot = spot if spot else self.spot
        ds = spot * self.ds
        spot1 = spot - ds
        spot2 = spot + ds
        pv_spot2 = self.get_pv(spot2)
        pv_spot1 = self.get_pv(spot1)
        delta = (pv_spot2 - pv_spot1) / (2 * ds)

        pv_spot2_q2 = np.interp(spot2, self.S_grid, self.pv_matrix_q_up[:, 0])
        pv_spot1_q2 = np.interp(spot1, self.S_grid, self.pv_matrix_q_up[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        return delta_q2 - delta

    def get_greeks(self, spot=None):
        spot = self.spot if spot is None else spot
        greeks = {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0, 'rho': 0, 'phi': 0, 'dddt': 0, 'dddq': 0, 'dddv': 0}

        ds = spot * self.ds
        # Vectorized spots for interpolation
        spots = np.array([spot, spot - ds, spot + ds])
        
        ki_flag = self.is_ki_intraday(spot)
        ki_ko_flag = self.is_ki_ko(spot)
        
        # 1. Base PVs (Delta, Gamma)
        base_pvs = self.get_pv(spots, ki_flag)
        pv0, pv_down, pv_up = base_pvs[0], base_pvs[1], base_pvs[2]
        
        greeks['delta'] = delta = (pv_up - pv_down) / (2 * ds)
        greeks['gamma'] = (pv_up + pv_down - 2 * pv0) / (ds * ds)

        # 2. Theta & dddt
        delta_t2 = 0
        if self.val_idx >= self.end_idx:
            theta = 0.0
        else:
            if self.expiry:
                pv_t2 = 0
            else:
                t2_pvs = self.get_pv_t2(spots[1:], ki_ko_flag)
                pv_spot1_t2, pv_spot2_t2 = t2_pvs[0], t2_pvs[1]
                pv_t2 = self.get_pv_t2(spot)
                delta_t2 = (pv_spot2_t2 - pv_spot1_t2) / (2 * ds)
                
            today_payment = self.daily_payment(spot)
            theta = pv_t2 + today_payment - pv0
            
        greeks['theta'] = theta
        greeks['dddt'] = delta_t2 - delta

        # 3. Vega & dddv
        v2_pvs = self.get_pv_v2(spots, ki_flag)
        pv_v2, pv_spot1_v2, pv_spot2_v2 = v2_pvs[0], v2_pvs[1], v2_pvs[2]
        delta_v2 = (pv_spot2_v2 - pv_spot1_v2) / (2 * ds)
        
        greeks['vega'] = pv_v2 - pv0
        greeks['dddv'] = delta_v2 - delta
        
        # 4. Rho
        if self.cal_rho:
            pv_r2 = self.get_pv_r2(spot)
            greeks['rho'] = pv_r2 - pv0
        else:
            greeks['rho'] = 0
        
        # 5. Phi & dddq
        if self.cal_phi:
            q2_pvs = self.get_pv_q2(spots)
            pv_q2, pv_spot1_q2, pv_spot2_q2 = q2_pvs[0], q2_pvs[1], q2_pvs[2]
            delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)
            
            greeks['phi'] = pv_q2 - pv0
            greeks['dddq'] = delta_q2 - delta
        else:
            greeks['phi'] = 0
            greeks['dddq'] = 0

        return greeks

    def ki_expiry_delta(self):
        if (self.acc_type == AccType.KI_ACC) or self.expiry:
            expiry_delta = self.base_quantity * self.leverage * (self.t_steps + 1) + self.final_position_quantity
        else:
            expiry_delta = self.base_quantity * self.leverage
        return expiry_delta

    # 熔断累计盘中敲出点位修正
    def adjust_barrier(self, s0):
        if hasattr(self, 'barrier') and hasattr(self, 'payoff'):
            dt = 1 / self.year_base
            const = 0.5826
            coeff = max(self.payoff / max(abs(self.barrier - s0), 1e-6), 1) * const * self.vol * sqrt(dt)
            return self.barrier * exp(self.sign * coeff)

    def get_gap(self, ki_flag=False):
        if ki_flag:
            pvMatrix_TMP = self.ki_matrix.copy()
        else:
            pvMatrix_TMP = self.pv_matrix.copy()

        pvMatrix_Sgap = pvMatrix_TMP[:-1, :] - pvMatrix_TMP[1:, :]
        pvMatrix_Tgap = pvMatrix_TMP[:, 1:] - pvMatrix_TMP[:, :-1]

        # min是gap
        pvMatrix_Sgap_max, pvMatrix_Sgap_min = pvMatrix_Sgap.max(), pvMatrix_Sgap.min()
        pvMatrix_Tgap_max, pvMatrix_Tgap_min = pvMatrix_Tgap.max(), pvMatrix_Tgap.min()

        Sgap_dict = {'Value': pvMatrix_Sgap_min, 'Sidx': self.S_grid[:-1][np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[0]][0], 'Tidx': self.T_grid[np.where(pvMatrix_Sgap == pvMatrix_Sgap_min)[1]][0]}
        Tgap_dict = {'Value': pvMatrix_Tgap_min, 'Sidx': self.S_grid[np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[0]][0], 'Tidx': self.T_grid[1:][np.where(pvMatrix_Tgap == pvMatrix_Tgap_min)[1]][0]}

        return {'Sgap': Sgap_dict, 'Tgap': Tgap_dict}
