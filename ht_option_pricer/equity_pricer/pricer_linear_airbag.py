from ht_option_pricer.base_function.base_pricer_linear import BasePricerLinear


class LinearAirbag(BasePricerLinear):

    """
        线性气囊期权定价模型
    """

    def __init__(
            self,
            val_date,           # 估值日期
            end_date,           # 到期日
            spot,               # 标的现价
            s0,                 # 期初价格
            strike,             # 执行价格，一般等于标的期初价格
            margin_rate,        # 保证金率
            funding_rate,       # 资金利率
            enhanced_rate=.0,   # 年化增强利率，一般为0
            year_base=365,      # 年化天数，一般=365
            day_shift=0,        # 计算日期默认含头含尾；若含头不含尾，=-1
            option_type='c'     # 期权类型：默认看涨气囊='c', 看跌气囊='p'
    ):
        super().__init__()
        self.sign = 1 if option_type == 'c' else -1
        self.val_date = val_date
        self.end_date = end_date
        self.spot = spot
        self.s0 = s0
        self.strike = strike
        self.margin_rate = margin_rate
        self.enhanced_rate = enhanced_rate
        self.funding_rate = funding_rate
        self.year_base = year_base
        self.option_type = option_type
        self.day_shift = day_shift

    def get_pv(self):
        equity_leg = self.sign * (self.spot - self.strike)
        term = (self.val_date + 1 + self.day_shift) / self.year_base
        div_leg = self.s0 * self.enhanced_rate * term
        funding_leg = self.s0 * (1 - self.margin_rate) * self.funding_rate * term
        return equity_leg + div_leg - funding_leg


if __name__ == "__main__":
    model = LinearAirbag(
        val_date=0,
        end_date=365,
        spot=100,
        s0=100,
        strike=100,
        margin_rate=0.2,
        funding_rate=0.06,
        option_type='p'
    )
    print(model.get_pv())
    print(model.get_greeks())
