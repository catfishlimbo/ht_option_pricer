# ht_option_pricer
# 期权定价模型（正式版）

## v0.0.1(2024/8/16)
python >= 3.7

1. 新增折价建仓雪球plus
2. 新增欧式雪球

## v0.0.2(2024/9/2)

1. 新增折价建仓凤凰mix
2. 新增大雪球凤凰mix

## v0.0.3(2024/9/4)

对discounted_snowball.py和normal_snowball.py进行调整：
1. floor_rate改为：1 - 最大亏损比例
2. pv中不包含全额保证金

## UPDATE (2024/10/24)
为适配波动率较大的雪球结构，修改Smax的倍数为max(2, sigma3)

## UPDATE (2024/11/5)
反向不追保雪球floor rate取消特殊处理

## UPDATE (2024/11/7)
敲出观察日当天转远期数量变更为 （剩余观察日数量+1）/ 总观察日数量

## UPDATE (2024/11/8)
1. 凤凰派息规则改为大于或小于，等于不派息
2. 整合代码，解决NormalDist在3.7版不能调用的问题

## UPDATE (2024/11/21)
1. 增加参数：敲出增强是否按数量折算

## UPDATE (2024/12/18)
1. is ki frac, is ko frac取消默认值
2. enhanced_multiplier默认=0，默认无增强部分

## UPDATE (2025/12/26)
新增以下期权的定价模型：
1. 固赔建仓累计（带敲出）
2. 固赔建仓累计（无敲出）
3. 线性建仓累计
4. 线性熔断建仓累计（熔断敲出为固定赔付）
5. 线性熔断建仓累计PLUS

## UPDATE (2025/1/22)
1. 对建仓累计支持日内时间的计算
2. 建仓累计增加dddv的计算

## UPDATE (2025/1/23)
1. 在原欧式雪球模型的基础上复合FCN、DCN(欧式凤凰)

## UPDATE (2025/3/17)
1. 建仓累计差分ds缩窄为0.005

## UPDATE (2025/4/22)
建仓累计update：
1. 增加expiry_dddt的计算
2. 若日内时间<=0.01且spot涨破/跌破敲入价（不含），delta强制赋值为线性，pv不影响

## UPDATE (2025/4/23)
建仓累计4.0plus以敲出建仓价计算增强收益

## UPDATE (2025/5/6)
建仓累计expiry_dddt区分累购累沽进行计算

## UPDATE (2025/5/21)
建仓累计网格s_max调整：不依赖barrier定值

## UPDATE (2025/6/20)
折价建仓雪球更新：
1. 新增支持日内时间的计算，取消prefix_ki和prefix_ko入参
2. 新增ds参数支持调整差分比例
3. 新增get_adjust_pv和get_adjust_delta计算调整后的pv和delta
