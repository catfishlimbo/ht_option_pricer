from ht_option_pricer.base_function.base_pricer import *


class Vanilla(BasePricer):

    def __init__(
            self,
            option_type,    # 期权类型：看涨'c'/看跌'p'
            spot,           # 标的现价
            strike,         # 执行价格
            r,              # 无风险利率
            q,              # 股息率
            vol,            # 波动率
            val_date,       # 估值日
            end_date,       # 到期日
            year_base=245   # 年化天数（交易日）
    ):
        super().__init__()
        self.option_type = option_type
        self.spot = spot
        self.strike = strike
        self.r = r
        self.q = q
        self.vol = vol
        self.val_date = val_date
        self.end_date = end_date
        self.year_base = year_base
        self.w = 1 if self.option_type == 'c' else -1
        self.dt = 1 / self.year_base

    def get_pv(self):
        if self.val_date < self.end_date:
            term = (self.end_date - self.val_date) / self.year_base if self.end_date > self.val_date else 1e-6
            d1 = (log(self.spot / self.strike) + (self.r - self.q + 0.5 * self.vol ** 2) * term) / (
                    self.vol * sqrt(term))
            d2 = d1 - self.vol * sqrt(term)
            pv = self.w * (self.spot * np.exp(-self.q * term) * norm.cdf(self.w * d1)
                           - self.strike * np.exp(-self.r * term) * norm.cdf(self.w * d2))
        else:
            pv = max(self.spot - self.strike, 0) if self.w == 1 else max(self.strike - self.spot, 0)
        return pv


if __name__ == '__main__':
    model = Vanilla(
        option_type='c',
        spot=100,
        strike=100,
        r=0.08,
        q=0.12,
        val_date=220,
        end_date=245,
        vol=0.2,
    )
    print(model.get_pv())
    print(model.get_greeks())
