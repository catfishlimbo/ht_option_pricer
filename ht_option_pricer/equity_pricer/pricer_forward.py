# 远期（互换）的定价模型，支持普通的互换和指数增强
from ht_option_pricer.base_function.base_pricer_linear import BasePricerLinear


class Forward(BasePricerLinear):

    def __init__(
            self,
            val_date,           # 估值日
            end_date,           # 到期日
            spot,               # 标的现价
            s0,                 # 期初价格
            strike,             # 执行价格，一般等于标的期初价格
            enhanced_rate,      # 年化增强利率
            funding_rate=0.0,   # 资金利率，一般为0
            year_base=365,      # 年化天数，一般为自然日，=365
            day_shift=0         # 日期调整，默认含头不含尾；若含头含尾，=1
    ):
        super().__init__()
        self.val_date = val_date
        self.end_date = end_date
        self.spot = spot
        self.s0 = s0
        self.strike = strike
        self.enhanced_rate = enhanced_rate
        self.funding_rate = funding_rate
        self.year_base = year_base
        self.day_shift = day_shift

    def get_pv(self):
        equity_leg = self.spot - self.strike
        term = (self.val_date + self.day_shift) / self.year_base
        div_leg = self.s0 * self.enhanced_rate * term
        funding_leg = self.s0 * self.funding_rate * term
        return equity_leg + div_leg - funding_leg


if __name__ == "__main__":
    model = Forward(
        val_date=200,
        end_date=365,
        spot=100,
        s0=100,
        strike=100,
        enhanced_rate=0.05
    )
    print(model.get_pv())
    print(model.get_greeks())
