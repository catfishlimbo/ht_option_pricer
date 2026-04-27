from math import exp
from ht_option_pricer.base_function.base_pricer import BasePricer
from ht_option_pricer.equity_pricer.pricer_vanilla import Vanilla
from ht_option_pricer.equity_pricer.pricer_barrier import Barrier


# 气囊期权定价模型（障碍与香草的期权组合）：敲入转线性，pv含保证金

class Airbag(BasePricer):

    def __init__(
            self,
            r,
            q,
            vol,
            s0,                 # 期初价格
            spot,               # 标的现价
            strike,             # 气囊整体执行价
            barrier,            # 气囊整体敲入价格
            call_ratio,         # 看涨部分参与率
            upper_limit,        # 封顶价格
            lower_limit,        # 限亏价格
            val_date,           # 估值日
            end_date,           # 到期日
            margin_rate=0.0,    # 保证金比例
            ki_flag=False,      # 是否已敲入
            year_base=245       # 年化天数（交易日）
    ):
        super().__init__()
        self.r = r
        self.q = q
        self.vol = vol
        self.s0 = s0
        self.spot = spot
        self.strike = strike
        self.barrier = barrier
        self.val_date = val_date
        self.end_date = end_date
        self.year_base = year_base
        self.call_ratio = call_ratio
        self.upper_limit = upper_limit
        self.lower_limit = lower_limit
        self.margin_rate = margin_rate
        self.ki_flag = ki_flag

    def get_pv(self):
        term = (self.end_date - self.val_date) / self.year_base if self.end_date > self.val_date else 1e-6
        margin_leg = self.s0 * self.margin_rate * exp(-self.r * term)

        if self.ki_flag:
            equity_leg = self.spot - self.strike
            return equity_leg + margin_leg

        else:
            # 买入Call*ratio
            leg1 = Vanilla(
                option_type='c',
                spot=self.spot,
                strike=self.strike,
                r=self.r,
                q=self.q,
                val_date=self.val_date,
                end_date=self.end_date,
                vol=self.vol
            ).get_pv() * self.call_ratio

            # 卖出KI-Put
            leg2 = -Barrier(
                option_type='pdi',
                obs_type='daily',
                spot=self.spot,
                strike=self.strike,
                barrier=self.barrier,
                rebate=0,
                val_date=self.val_date,
                end_date=self.end_date,
                r=self.r,
                q=self.q,
                vol=self.vol
            ).get_pv()

            # 如果有封顶，卖出Call*Ratio
            if self.upper_limit is not None:
                leg3 = -Vanilla(
                    option_type='c',
                    spot=self.spot,
                    strike=self.upper_limit,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv() * self.call_ratio

                # 敲入后没有封顶，抵消上方的卖出Call*Ratio
                leg5 = Barrier(
                    option_type='cdi',
                    obs_type='daily',
                    spot=self.spot,
                    strike=self.upper_limit,
                    barrier=self.barrier,
                    rebate=0,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    r=self.r,
                    q=self.q,
                    vol=self.vol
                ).get_pv() * self.call_ratio
            else:
                leg3 = 0
                leg5 = 0

            # 限亏买入Put
            if self.lower_limit is not None:
                leg4 = Vanilla(
                    option_type='p',
                    spot=self.spot,
                    strike=self.lower_limit,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv()
            else:
                leg4 = 0

            # 如果方参与率不等于1，敲入后调整为1，买入（1-ratio）*KI_Call
            if abs(self.call_ratio - 1) > 1e-4:
                leg6 = Barrier(
                    option_type='cdi',
                    obs_type='daily',
                    spot=self.spot,
                    strike=self.strike,
                    barrier=self.barrier,
                    rebate=0,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    r=self.r,
                    q=self.q,
                    vol=self.vol
                ).get_pv() * (1 - self.call_ratio)
            else:
                leg6 = 0

            return leg1 + leg2 + leg3 + leg4 + leg5 + leg6 + margin_leg


if __name__ == "__main__":
    model = Airbag(
        r=0.03,
        q=0,
        vol=0.3,
        s0=100,
        spot=100,
        strike=100,
        barrier=80,
        val_date=0,
        end_date=245,
        call_ratio=0.9,
        upper_limit=120.5,
        lower_limit=None,
        margin_rate=0.3,
        ki_flag=True
    )
    pv = model.get_pv()
    greeks = model.get_greeks()
