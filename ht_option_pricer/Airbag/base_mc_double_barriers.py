import numpy as np
from scipy.stats import qmc, norm
from scipy.stats import qmc
from ht_option_pricer.protos.protos import *
import warnings


class BaseMCDoubleBarriers:

    def __init__(
            self,
            val_date,                       # 估值日（支持浮点）
            obs_start_date,                 # 观察起始日
            end_date,                       # 到期日
            spot,                           # 当前标的价格
            vol,                            # 波动率
            r,                              # 无风险利率
            q,                              # 股息率/红利
            strike,                         # 未敲入执行价
            ki_barrier,                     # 敲入障碍价
            ko_barrier,                     # 敲出障碍价
            ki_strike=None,                 # 敲入执行价（默认=ki_barrier）
            ki_participation=1.0,           # 敲入参与率
            ko_participation=1.0,           # 未敲入参与率
            cap_price=None,                 # 封顶价格（None=无封顶）
            option_type=OptionType.call,    # 期权类型
            year_base=245,                  # 每年交易日天数
            n_paths=1000000,                # 模拟路径数（默认：1,000,000）
            use_antithetic=True,            # 是否使用 antithetic variate
            cal_vega=True,                  # 是否计算Vega
            cal_rho=False,                  # 是否计算Rho
            cal_phi=False,                  # 是否计算Phi
            seed=42,                        # 随机种子（保证可复现，仅对伪随机数有效）
            quantity=1.0,                   # 交易数量
            use_sobol=False,                # 是否使用 Sobol 准随机数（默认：伪随机数）
            n_instances=1,                  # Sobol 生成实例数（默认：1）
    ):

        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.end_idx = end_date - val_date_int
        self.obs_idx = max(int(obs_start_date) - int(np.ceil(val_date)), 0)
        self.expiry = (self.val_int_idx == self.end_idx)

        self.val_date = val_date
        self.obs_start_date = obs_start_date
        self.end_date = end_date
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
        self.n_paths = n_paths
        self.use_antithetic = use_antithetic
        self.seed = seed
        self.quantity = quantity
        self.use_sobol = use_sobol
        self.n_instances = n_instances

        self.ds = 0.005
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001

        self.cal_vega = cal_vega
        self.cal_rho = cal_rho
        self.cal_phi = cal_phi

        self.total_days = self.end_idx - self.val_int_idx
        if self.total_days > 0:
            self.dt = 1.0 / self.year_base
        else:
            self.dt = 0.0

        # GBM 漂移和扩散系数（预计算，加速模拟）
        self._update_gbm_params()

        self.pv_mean, self.pv_std = self._simulate()

        self._ds_abs = self.spot * self.ds

        spot0 = self.spot

        self.spot = spot0 + self._ds_abs
        self._update_gbm_params()
        self.pv_mean_spot_up, _ = self._simulate()

        self.spot = spot0 - self._ds_abs
        self._update_gbm_params()
        self.pv_mean_spot_down, _ = self._simulate()

        self.spot = spot0
        self._update_gbm_params()

        if cal_vega:
            vol0 = self.vol
            self.vol = vol0 + self.dv
            self._update_gbm_params()
            self.pv_mean_vol_up, _ = self._simulate()

            self.spot = spot0 + self._ds_abs
            self._update_gbm_params()
            self.pv_mean_spot_up_v2, _ = self._simulate()

            self.spot = spot0 - self._ds_abs
            self._update_gbm_params()
            self.pv_mean_spot_dn_v2, _ = self._simulate()

            self.spot = spot0
            self.vol = vol0
            self._update_gbm_params()
        else:
            self.pv_mean_vol_up        = self.pv_mean
            self.pv_mean_spot_up_v2   = self.pv_mean_spot_up
            self.pv_mean_spot_dn_v2   = self.pv_mean_spot_down

        if cal_rho:
            r0 = self.r
            self.r = r0 + self.dr
            self._update_gbm_params()
            self.pv_mean_r_up, _ = self._simulate()

            self.r = r0
            self._update_gbm_params()
        else:
            self.pv_mean_r_up = self.pv_mean

        if cal_phi:
            q0 = self.q
            self.q = q0 + self.dq
            self._update_gbm_params()
            self.pv_mean_q_up, _ = self._simulate()

            self.spot = spot0 + self._ds_abs
            self._update_gbm_params()
            self.pv_mean_spot_up_q2, _ = self._simulate()

            self.spot = spot0 - self._ds_abs
            self._update_gbm_params()
            self.pv_mean_spot_dn_q2, _ = self._simulate()

            self.spot = spot0
            self.q = q0
            self._update_gbm_params()
        else:
            self.pv_mean_q_up          = self.pv_mean
            self.pv_mean_spot_up_q2   = self.pv_mean_spot_up
            self.pv_mean_spot_dn_q2   = self.pv_mean_spot_down

        if not self.expiry:
            total_days0 = self.total_days
            self.total_days = max(total_days0 - 1, 0)
            if self.total_days == 0:
                self.pv_mean_theta        = self._terminal_payoff(self.spot)
                self.pv_mean_spot_up_t2  = self._terminal_payoff(spot0 + self._ds_abs)
                self.pv_mean_spot_dn_t2  = self._terminal_payoff(spot0 - self._ds_abs)
            else:
                self.pv_mean_theta, _       = self._simulate()
                self.spot = spot0 + self._ds_abs
                self._update_gbm_params()
                self.pv_mean_spot_up_t2, _ = self._simulate()
                self.spot = spot0 - self._ds_abs
                self._update_gbm_params()
                self.pv_mean_spot_dn_t2, _ = self._simulate()
                self.spot = spot0
                self._update_gbm_params()
            self.total_days = total_days0
        else:
            self.pv_mean_theta       = self.pv_mean
            self.pv_mean_spot_up_t2 = self.pv_mean_spot_up
            self.pv_mean_spot_dn_t2 = self.pv_mean_spot_down

    def _update_gbm_params(self):
        self.drift = (self.r - self.q - 0.5 * self.vol ** 2) * self.dt
        self.diffusion = self.vol * np.sqrt(self.dt)

    def _generate_random_numbers(self, n_paths, total_days, seed_offset=0):
        if self.use_sobol:
            return self._generate_sobol_numbers(n_paths, total_days)
        else:
            return self._generate_pseudo_random_numbers(n_paths, total_days, seed_offset)

    def _generate_pseudo_random_numbers(self, n_paths, total_days, seed_offset=0):
        np.random.seed(self.seed + seed_offset)
        return np.random.normal(0, 1, (n_paths, total_days))

    def _generate_sobol_numbers(self, n_paths, total_days):
        """
        生成 Sobol 准随机数矩阵

        Sobol 序列是低偏差序列，理论收敛率 O(1/n)
        相比伪随机数的 O(1/√n)，Sobol 在相同路径数下精度更高
        """
        from scipy.stats import norm

        sobol = qmc.Sobol(d=total_days, scramble=True, seed=self.seed)

        actual_n_paths = n_paths // 2 if self.use_antithetic else n_paths
        samples_needed = actual_n_paths * self.n_instances

        n_samples = 1
        while n_samples < samples_needed:
            n_samples *= 2

        sobol_samples = sobol.random(n=n_samples)

        z = norm.ppf(sobol_samples)

        z = z[:actual_n_paths, :]

        return z

    @property
    def sign(self):
        return 1 if self.option_type == OptionType.call else -1

    def _is_knocked_in(self, spot):
        if self.option_type == OptionType.call:
            return spot <= self.ki_barrier
        else:
            return spot >= self.ki_barrier

    def _is_knocked_out(self, spot):
        if self.option_type == OptionType.call:
            return spot > self.ko_barrier
        else:
            return spot < self.ko_barrier

    def _ki_payment(self, spot, remaining_days):
        tau = remaining_days / self.year_base if remaining_days > 0 else 0.0
        if self.option_type == OptionType.call:
            pv = (spot * np.exp(-self.q * tau)
                  - self.ki_strike * np.exp(-self.r * tau)) * self.ki_participation * self.quantity
        else:
            pv = (self.ki_strike * np.exp(-self.r * tau)
                  - spot * np.exp(-self.q * tau)) * self.ki_participation * self.quantity
        return pv

    def _ko_payment(self, spot):
        if self.cap_price is None:
            if self.option_type == OptionType.call:
                payoff = spot - self.strike
            else:
                payoff = self.strike - spot
        else:
            if self.option_type == OptionType.call:
                payoff = min(spot, self.cap_price) - self.strike
            else:
                payoff = self.strike - max(spot, self.cap_price)
        return payoff * self.ko_participation * self.quantity

    def _terminal_payoff(self, spot):
        if self.cap_price is None:
            if self.option_type == OptionType.call:
                payoff = spot - self.strike
            else:
                payoff = self.strike - spot
        else:
            if self.option_type == OptionType.call:
                payoff = min(spot, self.cap_price) - self.strike
            else:
                payoff = self.strike - max(spot, self.cap_price)
        return max(payoff, 0.0) * self.ko_participation * self.quantity

    # 蒙特卡洛模拟（使用伪随机数或 Sobol 准随机数）
    def _simulate(self, seed_offset=0):
        if self.total_days <= 0:
            pv = self._terminal_payoff(self.spot)
            return pv, 0.0

        n_paths = self.n_paths
        total_days_int = int(self.total_days)

        if self.use_antithetic:
            half_paths = n_paths // 2
        else:
            half_paths = n_paths

        z = self._generate_random_numbers(half_paths, total_days_int, seed_offset)

        if self.use_antithetic:
            pvs_pos = self._simulate_paths(z)
            pvs_neg = self._simulate_paths(-z)
            pvs = (pvs_pos + pvs_neg) / 2.0
        else:
            pvs = self._simulate_paths(z)

        mean_pv = float(np.mean(pvs))
        std_pv = float(np.std(pvs) / np.sqrt(len(pvs)))

        return mean_pv, std_pv

    def _simulate_vanilla_paths(self, z_matrix):
        n_paths, n_days = z_matrix.shape
        spot = self.spot

    def _simulate_paths(self, z_matrix):
        n_paths, n_days = z_matrix.shape
        spot = self.spot

        log_returns = self.drift + self.diffusion * z_matrix
        log_price_cumsum = np.cumsum(log_returns, axis=1)
        S_matrix = spot * np.exp(log_price_cumsum)

        # obs_idx：只有 day >= obs_idx 的时间步才检查障碍
        # day 的索引对应到 S_matrix 的列索引（从 0 开始）
        day_indices = np.arange(n_days)
        in_obs = (day_indices >= self.obs_idx)   # [n_days] 布尔数组

        if self.option_type == OptionType.call:
            ki_hit = (S_matrix <= self.ki_barrier) & in_obs
            ko_hit = (S_matrix >= self.ko_barrier) & in_obs
        else:
            ki_hit = (S_matrix >= self.ki_barrier) & in_obs
            ko_hit = (S_matrix <= self.ko_barrier) & in_obs

        INF = n_days  # 哨兵值：表示未触发
        # argmax 在全为 False 时返回 0，需要特殊处理
        ki_first = np.where(ki_hit.any(axis=1), np.argmax(ki_hit, axis=1), INF)
        ko_first = np.where(ko_hit.any(axis=1), np.argmax(ko_hit, axis=1), INF)

        pvs = np.zeros(n_paths, dtype=float)

        ki_wins = ki_first < ko_first
        if ki_wins.any():
            t_ki = ki_first[ki_wins]
            S_ki = S_matrix[ki_wins, t_ki]
            remaining = n_days - (t_ki + 1)
            tau_ki = remaining / self.year_base
            if self.option_type == OptionType.call:
                ki_pv = ((S_ki * np.exp(-self.q * tau_ki)
                          - self.ki_strike * np.exp(-self.r * tau_ki))
                         * self.ki_participation * self.quantity)
            else:
                ki_pv = ((self.ki_strike * np.exp(-self.r * tau_ki)
                          - S_ki * np.exp(-self.q * tau_ki))
                         * self.ki_participation * self.quantity)
            T_ki = (t_ki + 1) / self.year_base
            pvs[ki_wins] = ki_pv * np.exp(-self.r * T_ki)

        # 先 ko 的路径（ko_first < ki_first）
        ko_wins = ko_first < ki_first
        if ko_wins.any():
            t_ko = ko_first[ko_wins]
            S_ko = S_matrix[ko_wins, t_ko]
            if self.cap_price is None:
                if self.option_type == OptionType.call:
                    raw = S_ko - self.strike
                else:
                    raw = self.strike - S_ko
            else:
                if self.option_type == OptionType.call:
                    raw = np.minimum(S_ko, self.cap_price) - self.strike
                else:
                    raw = self.strike - np.maximum(S_ko, self.cap_price)
            ko_pv = raw * self.ko_participation * self.quantity  # 敲出收益不强制非负，可亏损
            T_ko = (t_ko + 1) / self.year_base
            pvs[ko_wins] = ko_pv * np.exp(-self.r * T_ko)

        # 未触发到期的路径（ki_first == INF 且 ko_first == INF）
        no_trigger = (ki_first == INF) & (ko_first == INF)
        if no_trigger.any():
            S_T = S_matrix[no_trigger, -1]
            if self.cap_price is None:
                if self.option_type == OptionType.call:
                    raw = S_T - self.strike
                else:
                    raw = self.strike - S_T
            else:
                if self.option_type == OptionType.call:
                    raw = np.minimum(S_T, self.cap_price) - self.strike
                else:
                    raw = self.strike - np.maximum(S_T, self.cap_price)
            terminal_pv = np.maximum(raw, 0.0) * self.ko_participation * self.quantity
            T_exp = n_days / self.year_base
            pvs[no_trigger] = terminal_pv * np.exp(-self.r * T_exp)

        return pvs

    def get_pv(self):
        return self.pv_mean

    def get_pv_with_std(self):
        return self.pv_mean, self.pv_std

    def get_vega(self):
        return self.pv_mean_vol_up - self.pv_mean

    def get_rho(self):
        return self.pv_mean_r_up - self.pv_mean

    def get_phi(self):
        return self.pv_mean_q_up - self.pv_mean

    def get_delta(self, bump=None):
        return (self.pv_mean_spot_up - self.pv_mean_spot_down) / (2 * self._ds_abs)

    def get_gamma(self, bump=None):
        return (self.pv_mean_spot_up + self.pv_mean_spot_down - 2 * self.pv_mean) / (self._ds_abs ** 2)

    def get_theta(self):
        if self.expiry:
            return 0.0
        return self.pv_mean_theta - self.pv_mean

    def get_dddt(self):
        delta_now = (self.pv_mean_spot_up - self.pv_mean_spot_down) / (2 * self._ds_abs)
        if self.expiry:
            delta_t2 = 0.0
        else:
            delta_t2 = (self.pv_mean_spot_up_t2 - self.pv_mean_spot_dn_t2) / (2 * self._ds_abs)
        return delta_t2 - delta_now

    def get_dddv(self):
        delta_now = (self.pv_mean_spot_up - self.pv_mean_spot_down) / (2 * self._ds_abs)
        delta_v2  = (self.pv_mean_spot_up_v2 - self.pv_mean_spot_dn_v2) / (2 * self._ds_abs)
        return delta_v2 - delta_now

    def get_dddq(self):
        delta_now = (self.pv_mean_spot_up - self.pv_mean_spot_down) / (2 * self._ds_abs)
        delta_q2  = (self.pv_mean_spot_up_q2 - self.pv_mean_spot_dn_q2) / (2 * self._ds_abs)
        return delta_q2 - delta_now

    def get_greeks(self):
        greeks = {
            'delta': self.get_delta(),
            'gamma': self.get_gamma(),
            'vega':  self.get_vega() if self.cal_vega else 0.0,
            'theta': self.get_theta(),
            'rho':   self.get_rho() if self.cal_rho else 0.0,
            'phi':   self.get_phi() if self.cal_phi else 0.0,
            'dddt':  self.get_dddt(),
            'dddv':  self.get_dddv() if self.cal_vega else 0.0,
            'dddq':  self.get_dddq() if self.cal_phi else 0.0,
        }
        return greeks
