from ht_option_pricer.snowball import Snowball, DiscountedSnowball
import numpy as np

params={
    'val_date': 121, 
    'end_date': 121, 
    'notional': 10000000.0, 
    'spot': 313.2, 
    's0': 460.0, 
    'ko_barriers': np.array([0., 0., 0., 0., 0., 0.]), 
    'ko_obs_dates': np.array([ 22,  44,  66,  88, 100, 120]), 
    'vol': 0.245, 
    'r': 0.03, 
    'q': 0.109, 
    'margin_rate': 0, 
    'ko_coupons': np.array([0.0076087 , 0.01304348, 0.01956522, 0.02826087, 0.03586957, 0.04347826]), 
    'no_ko_coupon': 0.0, 
    'fixed_swap_coupons': np.array([0, 0, 0, 0, 0, 0]), 
    'ki_flag': False, 
    'ki_barrier': 402.4, 
    'strike': 460.0, 
    'enhanced_strike': 0.0, 
    'enhanced_multiplier': 0.0, 
    'phoenix_coupons': np.array([0, 0, 0, 0, 0, 0]), 
    'phoenix_barriers': np.array([0, 0, 0, 0, 0, 0]), 
    'option_type': 1, 
    'obs_price_list': np.array([0., 0., 0., 0., 0.]), 
    'method': 2, 
    'is_ki_frac': False, 
    'ki_multiplier': 1.0, 
    'year_base': 245, 
    's_steps': 4000, 
    'time_steps_per_day': 1, 
    'cal_vega': True, 
    'cal_rho': True, 
    'cal_phi': True, 
    'is_optimized': True
    }

pricer = DiscountedSnowball(**params)
price_ret = pricer.optimize_pv_greeks()
present_value = price_ret[0]
print("present_value:", present_value)