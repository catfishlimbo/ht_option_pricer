from ht_option_pricer.base_function.base_pricer_acc import *


class LinearAccFusingPlusKI(BasePricerAcc):

    """
    建仓宝4.0plus（敲入后立即转为线性，敲出后期权终止）
    线性熔断建仓累计PLUS
    - spot≥barrier则敲出并终止，赔付=(spot-barrier+敲出赔付)*单日区间数量*剩余天数（含敲出当日）
    """

    def __init__(
            self,
            val_date,                       # 估值日期
            end_date,                       # 到期日
            spot,                           # 现价
            vol,                            # 波动率
            r,                              # 无风险利率
            q,                              # 红利
            strike,                         # 执行价
            barrier,                        # 障碍价
            payoff,                         # 赔付
            leverage,                       # 每日线性倍数
            final_position_quantity,        # 最后一日的线性倍数
            base_quantity,                  # 每日数量
            option_type,                    # 期权类型
            acc_type=AccType.KI_ACC,        # 累计期权类型：建仓累计/普通累计
            ki_barrier=None,                # 敲入障碍价
            ki_strike=None,                 # 建仓价
            obs_date=1,                     # 观察起始日
            obs_price_list=None,            # 已过观察日的收盘价格序列，默认为None，不输入则不考虑已累计部分的估值
            year_base=245,                  # 年化天数，交易日，一般定为245
            s_steps=2000,                   # S网格点切分的个数
            time_steps_per_day=1,           # T网格点每日切分的个数，一般定为1
            cal_vega=True,                  # 是否计算Vega
            cal_rho=False,                   # 是否计算Rho
            cal_phi=False,                   # 是否计算Phi
    ):
        self.barrier = barrier
        self.payoff = payoff
        super().__init__(
            val_date=val_date,
            obs_date=obs_date,
            end_date=end_date,
            spot=spot,
            vol=vol,
            r=r,
            q=q,
            strike=strike,
            ki_barrier=ki_barrier,
            ki_strike=ki_strike,
            leverage=leverage,
            final_position_quantity=final_position_quantity,
            base_quantity=base_quantity,
            option_type=option_type,
            obs_price_list=obs_price_list,
            year_base=year_base,
            s_steps=s_steps,
            time_steps_per_day=time_steps_per_day,
            cal_vega=cal_vega,
            cal_rho=cal_rho,
            cal_phi=cal_phi,
            fusing=True,
            acc_type=acc_type
        )

    def daily_payment(self, spot):
        # 向量化计算
        # above_ki: ki_barrier 之上
        above_ki = self.sign * (spot - self.ki_barrier) >= 0
        
        # above_barrier: barrier 之上
        above_barrier = self.sign * (spot - self.barrier) >= 0
        
        # 1. 敲入区值
        val_ki = self.leverage * self.sign * (spot - self.ki_strike)
        
        # 2. 敲出区值
        val_ko = np.maximum(self.sign * (spot - self.ko_strike), 0)
        
        # 3. 常规区值
        val_normal = np.maximum(self.sign * (spot - self.strike), 0)
        
        payment = np.where(above_ki,
                           np.where(above_barrier, val_ko, val_normal),
                           val_ki)
                           
        return self.base_quantity * payment

    def expiry_dddt(self, spot=None):
        spot = self.spot if spot is None else spot
        if self.sign * (spot - self.ki_barrier) >= 0:
            if self.sign * (spot - self.barrier) >= 0:
                expiry_delta = self.base_quantity * (self.t_steps + 1)
            elif self.sign * (spot - self.strike) >= 0:
                expiry_delta = self.base_quantity
            else:
                expiry_delta = 0
        else:
            expiry_delta = self.ki_expiry_delta()
        return -expiry_delta * self.sign


