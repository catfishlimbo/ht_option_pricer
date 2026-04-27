from math import exp, log, sqrt
import numpy as np
import ht_option_pricer.base_function.numba_norm as norm
from ht_option_pricer.base_function.base_pricer import BasePricer
from ht_option_pricer.equity_pricer.pricer_vanilla import Vanilla


class Barrier(BasePricer):

    def __init__(
            self,
            option_type,    # 期权类型：cdi, cui, cdo, cuo, pdi, pui, pdo, puo
            obs_type,       # 观察频率：continuous, daily, weekly, monthly, atexpiry
            val_date,       # 估值日
            end_date,       # 到期日
            spot,           # 标的现价
            strike,         # 执行价格
            barrier,        # 障碍价格：敲入价格/敲出价格
            rebate,         # 敲出收益
            r,              # 无风险利率
            q,              # 股息率
            vol,            # 波动率
            ki_flag=False,  # 是否已敲入
            year_base=245   # 年化天数（交易日）
    ):
        super().__init__()
        self.option_type = option_type
        self.obs_type = obs_type
        self.spot = spot
        self.strike = strike
        self.barrier = barrier
        self.rebate = rebate
        self.val_date = val_date
        self.end_date = end_date
        self.r = r
        self.q = q
        self.vol = vol
        self.ki_flag = ki_flag
        self.year_base = year_base

    @property
    def barrier_adj(self):
        if self.obs_type == 'continuous':
            return self.barrier
        else:
            obs_freq_dict = {'daily': 1 / 245,
                             'weekly': 1 / 52,
                             'monthly': 1 / 12}
            dt = obs_freq_dict.get(self.obs_type, 0)
            const = 0.5826
            new_barrier = self.barrier
            if self.barrier > self.spot:
                new_barrier = self.barrier * exp(const * self.vol * sqrt(dt))
            elif self.barrier < self.spot:
                new_barrier = self.barrier * exp(-const * self.vol * sqrt(dt))
            return new_barrier

    @property
    def term(self):
        if self.end_date > self.val_date:
            return (self.end_date - self.val_date) / self.year_base
        else:
            return 1e-6

    def get_pv(self):
        r = self.r
        carry_cost = self.r - self.q
        option_type = self.option_type
        spot = self.spot
        strike = self.strike
        barrier = self.barrier_adj
        rebate = self.rebate
        vol = self.vol
        term = self.term

        u_knock_flag = ('u' in option_type) and spot >= barrier  # 向上敲入/敲出，现价≥障碍价
        d_knock_flag = ('d' in option_type) and spot <= barrier  # 向下敲入/敲出，现价≤障碍价

        # 标的现价敲出即认为敲出，pv=rebate
        if ('o' in option_type) and (u_knock_flag or d_knock_flag):
            return rebate
        # 发生敲入即按照vanilla计算
        elif ('i' in option_type) and (u_knock_flag or d_knock_flag or self.ki_flag):
            vanilla_type = option_type[0]
            vanilla_model = Vanilla(
                option_type=vanilla_type,
                spot=spot,
                strike=strike,
                r=r,
                q=self.q,
                vol=self.vol,
                val_date=self.val_date,
                end_date=self.end_date
            )
            return vanilla_model.get_pv()

        else:
            mu = (carry_cost - vol ** 2 / 2) / vol ** 2
            lamda = sqrt(mu ** 2 + 2 * r / vol ** 2)
            x1 = log(spot / strike) / (vol * sqrt(term)) + (1 + mu) * vol * sqrt(term)
            x2 = log(spot / barrier) / (vol * sqrt(term)) + (1 + mu) * vol * sqrt(term)
            y1 = log(barrier ** 2 / (spot * strike)) / (vol * sqrt(term)) + (1 + mu) * vol * sqrt(term)
            y2 = log(barrier / spot) / (vol * sqrt(term)) + (1 + mu) * vol * sqrt(term)
            z = log(barrier / spot) / (vol * sqrt(term)) + lamda * vol * sqrt(term)

            eta = 1 if 'd' in option_type else -1
            phi = 1 if 'c' in option_type else -1

            f1 = phi * spot * exp((carry_cost - r) * term) * norm.cdf(phi * x1) - \
                 phi * strike * exp(-r * term) * norm.cdf(phi * x1 - phi * vol * sqrt(term))
            f2 = phi * spot * exp((carry_cost - r) * term) * norm.cdf(phi * x2) - \
                 phi * strike * exp(-r * term) * norm.cdf(phi * x2 - phi * vol * sqrt(term))
            f3 = phi * spot * exp((carry_cost - r) * term) * (barrier / spot) ** (2 * (mu + 1)) * norm.cdf(eta * y1) - \
                 phi * strike * exp(- r * term) * (barrier / spot) ** (2 * mu) * norm.cdf(eta * y1 -
                                                                                             eta * vol * sqrt(term))
            f4 = phi * spot * exp((carry_cost - r) * term) * (barrier / spot) ** (2 * (mu + 1)) * norm.cdf(eta * y2) - \
                 phi * strike * exp(- r * term) * (barrier / spot) ** (2 * mu) * norm.cdf(eta * y2 -
                                                                                             eta * vol * sqrt(term))
            f5 = rebate * exp(-r * term) * (norm.cdf(eta * x2 - eta * vol * sqrt(term)) - (barrier / spot) ** (
                    2 * mu) * norm.cdf(eta * y2 - eta * vol * sqrt(term)))
            f6 = rebate * ((barrier / spot) ** (mu + lamda) * norm.cdf(eta * z) + (barrier / spot) ** (
                    mu - lamda) * norm.cdf(eta * z - 2 * eta * lamda * vol * sqrt(term)))

            type_dict = {
                'cdi': 'f3 + f5 if strike > barrier else f1 - f2 + f4 + f5',
                'cui': 'f1 + f5 if strike > barrier else f2 - f3 + f4 + f5',
                'pdi': 'f2 - f3 + f4 + f5 if strike > barrier else f1 + f5',
                'pui': 'f1 - f2 + f4 + f5 if strike > barrier else f3 + f5',
                'cdo': 'f1 - f3 + f6 if strike > barrier else f2 - f4 + f6',
                'cuo': 'f6 if strike > barrier else f1 - f2 + f3 - f4 + f6',
                'pdo': 'f1 - f2 + f3 - f4 + f6 if strike > barrier else f6',
                'puo': 'f2 - f4 + f6 if strike > barrier else f1 - f3 + f6'
            }
            pv = eval(type_dict.get(option_type, '0'))
            return pv

    def ko_info(self):
        if self.term > 0:
            spot = self.spot
            vol = self.vol
            eta = -1
            term = self.term
            new_barrier = self.barrier_adj
            mu = (self.r - self.q - vol ** 2 / 2) / vol ** 2
            lamda = np.sqrt(mu ** 2 + 2 * self.r / vol ** 2)
            z = np.log(new_barrier / spot) / (vol * np.sqrt(term)) + lamda * vol * np.sqrt(term)
            f = (new_barrier / spot) ** (mu + lamda) * norm.cdf(eta * z) + \
                (new_barrier / spot) ** (mu - lamda) * norm.cdf(eta * z - 2 * eta * lamda * vol * np.sqrt(term))
            ko_prob = min(f, 1)
            # ko_days = ko_prob * self.obs_year_base
        else:
            ko_prob = 1 if self.spot >= self.barrier else 0
            # ko_days = 0
        return ko_prob  # , ko_days


if __name__ == '__main__':
    model = Barrier(
        option_type='cuo',
        obs_type='daily',
        spot=100,
        strike=100,
        barrier=110,
        rebate=10,
        val_date=0,
        end_date=245,
        r=0.03,
        q=0.01,
        vol=0.2,
        ki_flag=False
    )
    print(model.get_pv())
    print(model.get_greeks())
    print(model.ko_info())

