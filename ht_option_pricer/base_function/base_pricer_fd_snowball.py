import numpy as np
from ht_option_pricer.protos.protos import *
from scipy.stats import norm
import scipy.sparse as sp
from scipy.sparse.linalg import spilu
from scipy.sparse import csc_matrix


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
            ki_multiplier=1,                        # 敲入杠杆率，默认为1
            year_base=245,                          # 每年的天数， 交易日算一般定为245
            s_steps=800,                            # S网格点切分的个数
            time_steps_per_day=1,                   # T网格点每日切分的个数，一般定为1
            cal_vega=True,                          # 是否计算Vega
            cal_rho=True,                           # 是否计算Rho
            cal_phi=True,                           # 是否计算Phi
            prefix_ko=True,                         # 是否考虑今天的敲出观察事件
            prefix_ki=True                          # 是否考虑当前价格已经敲入
    ):

        self.val_date = val_date if val_date <= end_date else end_date

        self.option_type = option_type
        if self.option_type == OptionType.call:
            self.sign = 1
        elif self.option_type == OptionType.put:
            self.sign = -1
        else:
            raise Exception('Wrong Option Type!')

        self.end_date = end_date
        self.notional = notional
        self.spot = spot
        self.s0 = s0
        self.ko_barriers = ko_barriers
        self.ko_obs_dates = ko_obs_dates
        self.vol = vol
        self.r = r
        self.q = q
        self.margin_rate = margin_rate
        self.ko_coupons = ko_coupons
        self.no_ko_coupon = no_ko_coupon
        self.fixed_swap_coupons = fixed_swap_coupons
        self.year_base = year_base
        self.ki_flag = ki_flag
        self.ki_barrier = ki_barrier
        self.ki_multiplier = ki_multiplier
        self.strike = strike
        self.enhanced_strike = enhanced_strike
        self.enhanced_multiplier = enhanced_multiplier
        self.phoenix_coupons = phoenix_coupons
        self.phoenix_barriers = phoenix_barriers
        self.TimeStepsPerDay = time_steps_per_day
        self.s_steps = s_steps
        self.prefix_ko = prefix_ko
        self.prefix_ki = prefix_ki

        self.ds = 0.01
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001

        self.Sgrid, self.ki_matrix, self.noki_matrix, self.next_ko_info = self.calculate_pv_matrix()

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

    def calculate_grid(self):

        t_max = (self.end_date - self.val_date) / self.year_base
        t_steps = int((self.end_date - self.val_date) * self.TimeStepsPerDay)
        dt = t_max / t_steps if t_steps > 0 else 0
        T_grid = np.array([i * dt for i in range(0, t_steps + 1, 1)])

        sigma3 = np.exp((self.r - self.q - 0.5 * self.vol ** 2) * t_max + 3 * self.vol * np.sqrt(t_max))
        s_max = max(2, sigma3) * max(self.s0, self.spot)
        s_steps = self.s_steps
        ds = s_max / s_steps
        S_grid = np.array([j * ds for j in range(0, s_steps + 1, 1)])

        self.S_grid = S_grid.copy()
        self.t_steps = t_steps
        self.dt = dt

        return T_grid, S_grid

    def lu_solve(self):
        J = np.arange(1, self.s_steps, 1)
        self.a = 0.5 * ((self.vol * J) ** 2 - (self.r - self.q) * J)
        b = -(self.vol * J) ** 2 - self.r
        self.c = 0.5 * ((self.vol * J) ** 2 + (self.r - self.q) * J)

        self.A = sp.diags([self.a[1:], b, self.c[:-1]], [-1, 0, 1], format='csc')
        self.Q = sp.eye(len(self.S_grid) - 2)
        P = self.Q - self.dt * self.A
        self.Pinv = spilu(csc_matrix(P), drop_tol=1e-10, fill_factor=100)

    def calculate_pv_matrix_vol_up(self):
        vol0 = self.vol
        self.vol = vol0 + self.dv
        matrix_vol_ki, matrix_vol_noki = self.calculate_pv_matrix()[1: 3]
        self.vol = vol0
        return matrix_vol_ki, matrix_vol_noki

    def calculate_pv_matrix_r_up(self):
        r0 = self.r
        self.r = r0 + self.dr
        matrix_r_ki, matrix_r_noki = self.calculate_pv_matrix()[1: 3]
        self.r = r0
        return matrix_r_ki, matrix_r_noki

    def calculate_pv_matrix_q_up(self):
        q0 = self.q
        self.q = q0 + self.dq  # 变动千1计算关于q的导数
        matrix_q_ki, matrix_q_noki = self.calculate_pv_matrix()[1: 3]
        self.q = q0
        return matrix_q_ki, matrix_q_noki

    def get_use_ki(self, spot):
        if self.option_type == OptionType.call:
            return self.ki_flag or (self.prefix_ki and (spot <= self.ki_barrier))
        else:
            return self.ki_flag or (self.prefix_ki and (spot >= self.ki_barrier))

    def get_pv(self, spot=None, use_ki=False):

        next_ko_day = self.next_ko_info[0]
        next_ko_barrier = self.next_ko_info[1]
        next_ko_pay = self.next_ko_info[4]

        spot = self.spot if spot is None else spot
        ko_flag = spot >= next_ko_barrier if self.option_type == OptionType.call else spot <= next_ko_barrier

        if next_ko_day == 0 and self.prefix_ko and ko_flag:
            return next_ko_pay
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
            pv_v2 = np.interp(spot, self.Sgrid, self.ki_matrix_vol_up[:, 0])
        else:
            pv_v2 = np.interp(spot, self.Sgrid, self.noki_matrix_vol_up[:, 0])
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
            pv_r2 = np.interp(spot, self.Sgrid, self.ki_matrix_r_up[:, 0])
        else:
            pv_r2 = np.interp(spot, self.Sgrid, self.noki_matrix_r_up[:, 0])
        return pv_r2 - self.get_pv(spot)

    def get_phi(self, spot=None):
        spot = spot if spot else self.spot
        if self.get_use_ki(spot):
            pv_q2 = np.interp(spot, self.Sgrid, self.ki_matrix_q_up[:, 0])
        else:
            pv_q2 = np.interp(spot, self.Sgrid, self.noki_matrix_q_up[:, 0])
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
            pv_spot2_q2 = np.interp(spot2, self.Sgrid, self.ki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.Sgrid, self.ki_matrix_q_up[:, 0])
        else:
            pv_spot2_q2 = np.interp(spot2, self.Sgrid, self.noki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot1, self.Sgrid, self.noki_matrix_q_up[:, 0])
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
            pv_v2 = np.interp(spot, self.Sgrid, self.ki_matrix_vol_up[:, 0])
            pv_r2 = np.interp(spot, self.Sgrid, self.ki_matrix_r_up[:, 0])
            pv_q2 = np.interp(spot, self.Sgrid, self.ki_matrix_q_up[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.Sgrid, self.ki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.Sgrid, self.ki_matrix_q_up[:, 0])
        else:
            pv_v2 = np.interp(spot, self.Sgrid, self.noki_matrix_vol_up[:, 0])
            pv_r2 = np.interp(spot, self.Sgrid, self.noki_matrix_r_up[:, 0])
            pv_q2 = np.interp(spot, self.Sgrid, self.noki_matrix_q_up[:, 0])
            pv_spot2_q2 = np.interp(spot + ds, self.Sgrid, self.noki_matrix_q_up[:, 0])
            pv_spot1_q2 = np.interp(spot - ds, self.Sgrid, self.noki_matrix_q_up[:, 0])
        delta_q2 = (pv_spot2_q2 - pv_spot1_q2) / (2 * ds)

        greeks['vega'] = pv_v2 - pv0
        greeks['rho'] = pv_r2 - pv0
        greeks['phi'] = pv_q2 - pv0
        greeks['dddq'] = delta_q2 - delta

        return greeks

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
