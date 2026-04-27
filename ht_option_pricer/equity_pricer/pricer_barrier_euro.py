from ht_option_pricer.base_function.base_pricer import BasePricer
from ht_option_pricer.equity_pricer.pricer_vanilla import Vanilla
from ht_option_pricer.equity_pricer.pricer_binary import Binary


class EuroBarrier(BasePricer):

    def __init__(
            self,
            option_type,    # 期权类型：cdi, cui, cdo, cuo, pdi, pui, pdo, puo
            val_date,       # 估值日
            end_date,       # 到期日
            spot,           # 标的现价
            strike,         # 执行价格
            barrier,        # 障碍价格：敲入价格/敲出价格
            rebate,         # 敲出收益
            r,              # 无风险利率
            q,              # 股息率
            vol,            # 波动率
            year_base=245   # 年化天数（交易日）
    ):
        super().__init__()
        self.option_type = option_type
        self.spot = spot
        self.strike = strike
        self.barrier = barrier
        self.rebate = rebate
        self.val_date = val_date
        self.end_date = end_date
        self.r = r
        self.q = q
        self.vol = vol
        self.year_base = year_base

    @property
    def term(self):
        if self.end_date > self.val_date:
            return (self.end_date - self.val_date) / self.year_base
        else:
            return 1e-6

    def get_pv(self):
        # cp: call 'c', put 'p'   dir: long 1, short -1
        if self.option_type in ['cuo', 'cdi', 'pdo', 'pui']:
            type_flag = {
                'cuo': {'cp': ['c', 'c', 'c'],
                        'rebate': self.barrier - self.strike - self.rebate,
                        'kb_flag': self.barrier > self.strike},
                'cdi': {'cp': ['c', 'c', 'c'],
                        'rebate': self.barrier - self.strike - self.rebate,
                        'kb_flag': self.barrier > self.strike},
                'pdo': {'cp': ['p', 'p', 'p'],
                        'rebate': self.strike - self.barrier - self.rebate,
                        'kb_flag': self.barrier < self.strike},
                'pui': {'cp': ['p', 'p', 'p'],
                        'rebate': self.strike - self.barrier - self.rebate,
                        'kb_flag': self.barrier < self.strike}
            }
            cps = type_flag[self.option_type]['cp']
            if type_flag[self.option_type]['kb_flag'] is True:
                price0 = Vanilla(
                    option_type=cps[0],
                    spot=self.spot,
                    strike=self.strike,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv()

                price1 = Vanilla(
                    option_type=cps[1],
                    spot=self.spot,
                    strike=self.barrier,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv()

                price2 = Binary(
                    option_type=cps[2],
                    spot=self.spot,
                    strike=self.barrier,
                    rebate=type_flag[self.option_type]['rebate'],
                    val_date=self.val_date,
                    end_date=self.end_date,
                    r=self.r,
                    q=self.q,
                    vol=self.vol,
                ).get_pv()
                price = price0 - price1 - price2

            else:
                price = Binary(
                    option_type=cps[2],
                    spot=self.spot,
                    strike=self.barrier,
                    rebate=self.rebate,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    r=self.r,
                    q=self.q,
                    vol=self.vol,
                ).get_pv()

        else:
            # 以下四种barrier不考虑rebate
            type_flag = {
                'cui': {'cp': ['c', 'c'],
                        'rebate': self.barrier - self.strike,
                        'kb_flag': self.barrier > self.strike},
                'cdo': {'cp': ['c', 'c'],
                        'rebate': self.barrier - self.strike,
                        'kb_flag': self.barrier > self.strike},
                'pdi': {'cp': ['p', 'p'],
                        'rebate': self.strike - self.barrier,
                        'kb_flag': self.barrier < self.strike},
                'puo': {'cp': ['p', 'p'],
                        'rebate': self.strike - self.barrier,
                        'kb_flag': self.barrier < self.strike},
            }
            cps = type_flag[self.option_type]['cp']
            if type_flag[self.option_type]['kb_flag'] is True:
                price0 = Vanilla(
                    option_type=cps[0],
                    spot=self.spot,
                    strike=self.barrier,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv()

                price1 = Binary(
                    option_type=cps[1],
                    spot=self.spot,
                    strike=self.barrier,
                    rebate=type_flag[self.option_type]['rebate'],
                    val_date=self.val_date,
                    end_date=self.end_date,
                    r=self.r,
                    q=self.q,
                    vol=self.vol
                ).get_pv()
                price = price0 + price1

            else:
                price = Vanilla(
                    option_type=cps[0],
                    spot=self.spot,
                    strike=self.strike,
                    r=self.r,
                    q=self.q,
                    val_date=self.val_date,
                    end_date=self.end_date,
                    vol=self.vol
                ).get_pv()
        return price


if __name__ == '__main__':
    model = EuroBarrier(
        option_type='cuo',
        spot=105,
        strike=80,
        barrier=110,
        rebate=10,
        val_date=0,
        end_date=245,
        r=0.03,
        q=0.01,
        vol=0.2
    )
    print(model.get_pv())
    print(model.get_greeks())

