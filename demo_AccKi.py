from ht_option_pricer.accumulator import (
    FixedAccBarrierKI,
    FixedAccKI,
    LinearAccFusingKI,
    LinearAccFusingPlusKI,
    LinearAccKI,
    FixedAccFusingKI,
)
from ht_option_pricer.protos.protos import *

paras = {
    'val_date': 0.3,
    'obs_date': 1,
    'end_date': 35,
    'spot': 2399,
    'vol': 0.19,
    'r': 0.03,
    'q': 0.03,
    'strike': 2500,
    'barrier': 2400,
    'payoff': 89,
    'base_quantity': 1,
    'ki_barrier': 2500,
    'ki_strike': 2500,
    'leverage': 1,
    'final_position_quantity': 100,
    'option_type': OptionType.put,
    # 'obs_price_list': [3185]
}
model = LinearAccFusingKI(**paras)
delta = model.get_delta()
print(f'delta: {delta}')
dddt = model.get_dddt()
print(f'dddt: {dddt}')
expdddt = model.expiry_dddt()
print(f'expdddt: {expdddt}')
