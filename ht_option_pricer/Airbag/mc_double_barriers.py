import numpy as np
from scipy.stats import qmc, norm
from ht_option_pricer.protos.protos import *


class MCDoubleBarriersPricer:
    """
    双障碍期权蒙特卡洛定价器（使用 Sobol 序列）
    """

    def __init__(
            self,
            val_date,                       # 估值日
            obs_start_date,                 # 观察起始日
            end_date,                       # 到期日
            spot,                           # 当前标的价格
            vol,                            # 波动率
            r,                              # 无风险利率
            q,                              # 股息率
            strike,                         # 未敲入执行价
            ki_barrier,                     # 敲入障碍价
            ko_barrier,                     # 敲出障碍价
            ki_strike=None,                 # 敲入执行价
            ki_participation=1.0,           # 敲入参与率
            ko_participation=1.0,           # 未敲入参与率
            option_type=OptionType.call,    # 期权类型
            year_base=245,                  # 每年交易日天数
            n_paths=50000,                  # 模拟路径数
            seed=42,                        # 随机种子
            quantity=1.0,                   # 交易数量
            cal_vega=True,                  # 是否计算Vega
            cal_rho=False,                  # 是否计算Rho
            cal_phi=False,                  # 是否计算Phi
    ):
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
        self.option_type = option_type
        self.year_base = year_base
        self.n_paths = n_paths
        self.seed = seed
        self.quantity = quantity
        self.cal_rho = cal_rho
        self.cal_phi = cal_phi

        # 计算时间参数（与 FDM 保持一致）
        val_date_int = int(val_date)
        self.val_idx = (val_date if val_date <= end_date else end_date) - val_date_int
        self.intraday = (self.val_idx > 0)
        self.val_int_idx = int(self.val_idx) + 1 if self.intraday else int(self.val_idx)
        self.end_idx = end_date - val_date_int
        self.obs_idx = max(int(obs_start_date) - int(np.ceil(val_date)), 0)
        self.expiry = (self.val_int_idx == self.end_idx)
        
        # 每日一步，与 FDM time_steps_per_day=1 保持一致
        self.n_steps = self.end_idx - self.val_int_idx if not self.expiry else 1
        self.T = max((self.end_idx - self.val_int_idx) / self.year_base, 1e-10)
        self.dt = self.T / self.n_steps if self.n_steps > 0 else 0

        # 期权类型配置
        self.sign = 1 if option_type == OptionType.call else -1
        
        # 扰动参数（与 FDM 保持一致）
        self.ds = 0.005
        self.dv = 0.01
        self.dr = 0.0001
        self.dq = 0.001
        
        # 预计算的 PV
        self.pv_matrix = self.__calculate_pv()
        
        if cal_vega:
            self.pv_matrix_v2 = self.__calculate_pv(vol=self.vol + self.dv)
        else:
            self.pv_matrix_v2 = self.pv_matrix
            
        if cal_rho:
            self.pv_matrix_r2 = self.__calculate_pv(r=self.r + self.dr)
        else:
            self.pv_matrix_r2 = self.pv_matrix
            
        if cal_phi:
            self.pv_matrix_q2 = self.__calculate_pv(q=self.q + self.dq)
        else:
            self.pv_matrix_q2 = self.pv_matrix

    def __generate_paths(self, vol=None, r=None, q=None):
        """生成路径"""
        v = vol if vol is not None else self.vol
        rate = r if r is not None else self.r
        div = q if q is not None else self.q
        
        # 生成 Sobol 样本
        n_power = int(np.ceil(np.log2(self.n_paths)))
        n_effective = 2 ** n_power
        
        sobol = qmc.Sobol(d=self.n_steps, seed=self.seed)
        sobol_samples = sobol.random(n=n_effective)[:self.n_paths]
        norm_samples = norm.ppf(sobol_samples)
        
        # 计算路径
        paths = np.zeros((self.n_paths, self.n_steps + 1))
        paths[:, 0] = self.spot
        
        drift = (rate - div - 0.5 * v ** 2) * self.dt
        vol_term = v * np.sqrt(self.dt)
        
        for i in range(self.n_steps):
            paths[:, i + 1] = paths[:, i] * np.exp(drift + vol_term * norm_samples[:, i])
        
        return paths

    def __payoff(self, paths):
        """计算每条路径的收益"""
        payoffs = np.zeros(self.n_paths)
        
        for path_idx in range(self.n_paths):
            path = paths[path_idx]
            ki_hit = False
            ko_hit = False
            
            # 每个时间步都检查（每日观察）
            for i in range(self.n_steps + 1):
                s = path[i]
                
                if self.option_type == OptionType.call:
                    is_ki = s <= self.ki_barrier
                    is_ko = s >= self.ko_barrier
                else:
                    is_ki = s >= self.ki_barrier
                    is_ko = s <= self.ko_barrier
                
                if is_ki and not ko_hit:
                    ki_hit = True
                    break
                if is_ko and not ki_hit:
                    ko_hit = True
                    break
            
            if ki_hit:
                tau = self.T - i * self.dt if i > 0 else self.T
                fwd_payoff = path[-1] * np.exp(-self.q * tau) - self.ki_strike * np.exp(-self.r * tau)
                payoffs[path_idx] = self.sign * fwd_payoff * self.ki_participation
            elif ko_hit:
                if self.option_type == OptionType.call:
                    payoffs[path_idx] = (self.ko_barrier - self.strike) * self.ko_participation
                else:
                    payoffs[path_idx] = (self.strike - self.ko_barrier) * self.ko_participation
            else:
                final_price = path[-1]
                if self.option_type == OptionType.call:
                    payoffs[path_idx] = max(final_price - self.strike, 0.0) * self.ko_participation
                else:
                    payoffs[path_idx] = max(self.strike - final_price, 0.0) * self.ko_participation
        
        return payoffs * self.quantity

    def __calculate_pv(self, vol=None, r=None, q=None):
        """计算 PV"""
        paths = self.__generate_paths(vol, r, q)
        payoffs = self.__payoff(paths)
        rate = r if r is not None else self.r
        return np.exp(-rate * self.T) * np.mean(payoffs)

    def get_pv(self, spot=None):
        """计算现值"""
        if spot is None or abs(spot - self.spot) < 1e-9:
            return self.pv_matrix
        
        original_spot = self.spot
        self.spot = spot
        result = self.__calculate_pv()
        self.spot = original_spot
        return result

    def get_pv_v2(self, spot=None):
        """波动率增加后的 PV"""
        if spot is None or abs(spot - self.spot) < 1e-9:
            return self.pv_matrix_v2
        
        original_spot = self.spot
        self.spot = spot
        result = self.__calculate_pv(vol=self.vol + self.dv)
        self.spot = original_spot
        return result

    def get_pv_r2(self, spot=None):
        """利率增加后的 PV"""
        if spot is None or abs(spot - self.spot) < 1e-9:
            return self.pv_matrix_r2
        
        original_spot = self.spot
        self.spot = spot
        result = self.__calculate_pv(r=self.r + self.dr)
        self.spot = original_spot
        return result

    def get_pv_q2(self, spot=None):
        """股息率增加后的 PV"""
        if spot is None or abs(spot - self.spot) < 1e-9:
            return self.pv_matrix_q2
        
        original_spot = self.spot
        self.spot = spot
        result = self.__calculate_pv(q=self.q + self.dq)
        self.spot = original_spot
        return result

    def get_pv_t2(self, spot=None, ki_ko_flag=False):
        """下一时刻的 PV"""
        if ki_ko_flag:
            return 0.0
        
        original_end_idx = self.end_idx
        original_T = self.T
        original_n_steps = self.n_steps
        original_dt = self.dt
        
        self.end_idx -= 1
        self.T = max((self.end_idx - self.val_int_idx) / self.year_base, 1e-10)
        
        if self.T <= 1e-10:
            result = 0.0
        else:
            self.n_steps = int(self.T / (original_T / original_n_steps)) if original_T > 0 else 1
            self.dt = self.T / self.n_steps
            
            if spot is None or abs(spot - self.spot) < 1e-9:
                result = self.__calculate_pv()
            else:
                original_spot = self.spot
                self.spot = spot
                result = self.__calculate_pv()
                self.spot = original_spot
        
        self.end_idx = original_end_idx
        self.T = original_T
        self.n_steps = original_n_steps
        self.dt = original_dt
        
        return result

    def is_ki_ko(self, spot):
        """判断是否已敲入或敲出"""
        return self.sign * (spot - self.ki_barrier) <= 0 or self.sign * (spot - self.ko_barrier) > 0

    def get_delta(self, spot=None, bump=None):
        """计算 Delta"""
        spot = spot if spot else self.spot
        bump = bump if bump else self.ds
        ds = spot * bump
        pv_up = self.get_pv(spot + ds)
        pv_down = self.get_pv(spot - ds)
        return (pv_up - pv_down) / (2 * ds)

    def get_gamma(self, spot=None):
        """计算 Gamma"""
        spot = spot if spot else self.spot
        ds = spot * self.ds
        pv0 = self.get_pv(spot)
        pv_up = self.get_pv(spot + ds)
        pv_down = self.get_pv(spot - ds)
        return (pv_up + pv_down - 2 * pv0) / (ds * ds)

    def get_vega(self, spot=None):
        """计算 Vega"""
        spot = spot if spot else self.spot
        return self.get_pv_v2(spot) - self.get_pv(spot)

    def get_theta(self, spot=None):
        """计算 Theta"""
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
        """计算 Rho"""
        spot = spot if spot else self.spot
        return self.get_pv_r2(spot) - self.get_pv(spot)

    def get_phi(self, spot=None):
        """计算 Phi"""
        spot = spot if spot else self.spot
        return self.get_pv_q2(spot) - self.get_pv(spot)

    def get_greeks(self, spot=None):
        """计算所有希腊字母"""
        spot = spot if spot else self.spot
        
        greeks = {
            'delta': 0.0, 'gamma': 0.0, 'vega': 0.0,
            'theta': 0.0, 'rho': 0.0, 'phi': 0.0
        }
        
        ds = spot * self.ds
        
        pv0 = self.get_pv(spot)
        pv_up = self.get_pv(spot + ds)
        pv_down = self.get_pv(spot - ds)
        greeks['delta'] = (pv_up - pv_down) / (2 * ds)
        greeks['gamma'] = (pv_up + pv_down - 2 * pv0) / (ds * ds)
        
        if self.val_idx >= self.end_idx:
            greeks['theta'] = 0.0
        else:
            if self.expiry:
                pv_t2 = 0.0
            else:
                ki_ko_flag = self.is_ki_ko(spot)
                pv_t2 = self.get_pv_t2(spot, ki_ko_flag)
            greeks['theta'] = pv_t2 - pv0
        
        greeks['vega'] = self.get_pv_v2(spot) - pv0
        
        if self.cal_rho:
            greeks['rho'] = self.get_pv_r2(spot) - pv0
        
        if self.cal_phi:
            greeks['phi'] = self.get_pv_q2(spot) - pv0
        
        return greeks


if __name__ == '__main__':
    params = {
        'option_type': OptionType.call,
        'val_date': 0,
        'obs_start_date': 0,
        'end_date': 40,
        'spot': 2800,
        'vol': 0.15,
        'r': 0.03,
        'q': 0.03,
        'strike': 2649,
        'ki_barrier': 2549,
        'ko_barrier': 2900,
        'ki_strike': 2649,
        'ki_participation': 1.0,
        'ko_participation': 1.0,
        'quantity': 1.0,
        'year_base': 245,
        'n_paths': 50000,
        'seed': 42,
        'cal_vega': True,
        'cal_rho': True,
        'cal_phi': True,
    }
    
    mc_pricer = MCDoubleBarriersPricer(**params)
    print(f"MC PV: {mc_pricer.get_pv():.6f}")
    print(f"MC Greeks: {mc_pricer.get_greeks()}")