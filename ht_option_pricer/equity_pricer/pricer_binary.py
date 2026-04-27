from math import log, sqrt, exp
import ht_option_pricer.base_function.numba_norm as norm
from ht_option_pricer.base_function.base_pricer import BasePricer


class Binary(BasePricer):

    def __init__(
            self,
            option_type,    # 期权类型：看涨'c'/看跌'p'
            spot,           # 标的现价
            strike,         # 执行价格
            rebate,         # 敲出收益
            val_date,       # 估值日
            end_date,       # 到期日
            r,              # 无风险利率
            q,              # 股息率
            vol,            # 波动率
            year_base=245   # 年化天数（交易日）
    ):
        super().__init__()
        self.w = 1 if option_type == 'c' else -1
        self.spot = spot
        self.strike = strike
        self.rebate = rebate
        self.val_date = val_date
        self.end_date = end_date
        self.r = r
        self.q = q
        self.vol = vol
        self.year_base = year_base

    def get_pv(self):
        term = (self.end_date - self.val_date) / self.year_base
        w = self.w
        if term <= 0:
            pv = self.rebate if w * (self.spot - self.strike) >= 0 else 0
        else:
            d1 = (log(self.spot / self.strike) + (self.r - self.q + pow(self.vol, 2) / 2.0) * term) / (
                    self.vol * sqrt(term))
            d2 = d1 - self.vol * sqrt(term)
            pv = self.rebate * exp(-1 * self.r * term) * norm.cdf(w * d2)
        return pv


if __name__ == '__main__':
    model = Binary(
        option_type='c',
        spot=100,
        strike=100,
        rebate=10,
        val_date=0,
        end_date=245,
        r=0.03,
        q=-0.0655,
        vol=0.2
    )
    print(model.get_pv())
    print(model.get_greeks())

