
# 期权类型
class OptionType:
    call = 1
    put = 2


# 折价建仓类型
class DiscountMethod:
    fix_notional = 1        # 固定名本建仓
    fix_amount = 2          # 固定数量建仓


# 累计气囊敲入后计算数量的方式
class KnockInType:
    all = 1                 # 全部期数建仓
    left = 2                # 剩余期数建仓


# 累计期权类型
class AccType:
    ACC = 1                 # 普通累计
    KI_ACC = 2              # 建仓累计
