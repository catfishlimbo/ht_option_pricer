from ht_option_pricer.base_function.base_pricer_fd_snowball_intraday import *


class DiscountedSnowball(BasePricerSnowball):

    """
    折价建仓雪球
        1. 敲入后，以期初交易数量 / 固定名本的方式建仓
        2. 敲入后，全部数量建仓 / 以剩余期数比例建仓
        3. 凤凰：根据phoenix_barriers判断是否再每个敲出观察日赔付票息，phoenix_coupons>0
    """

    def __init__(
            self,
            val_date,                               # 估值日期
            end_date,                               # 到期日
            notional,                               # 名义本金
            spot,                                   # 当前标的价格
            s0,                                     # 标的入场价格
            ko_barriers,                            # 敲出障碍边界（数组）
            ko_obs_dates,                           # 敲出观察日（数组）
            vol,                                    # 波动率
            r,                                      # 无风险利率
            q,                                      # 红利
            margin_rate,                            # 保证金率
            ko_coupons,                             # 敲出票息（数组），绝对票息，非年化
            no_ko_coupon,                           # 未敲出的红利票息，绝对票息，非年化
            fixed_swap_coupons,                     # 互换票息（数组），绝对票息，非年化
            ki_flag,                                # 是否已经敲入
            ki_barrier,                             # 敲入边界
            strike,                                 # 执行价格
            phoenix_coupons,                        # 凤凰票息（数组），绝对票息，非年化
            phoenix_barriers,                       # 凤凰票息的派息价格（数组）
            option_type,                            # 期权类型
            is_ki_frac,                             # 敲入后是否用剩余期数比例建仓
            enhanced_multiplier=0,                  # 增强部分参与率，默认=0：不计算增强部分
            enhanced_strike=0,                      # 增强部分执行价，默认=0
            is_ko_frac=False,                       # 敲出后增强收益是否按剩余期数比例折算
            obs_price_list=None,                    # 已过观察日的收盘价格序列，默认为None，不输入则不考虑已派息部分value
            method=DiscountMethod.fix_amount,       # 建仓数量的计算方式：固定名本/固定数量
            ki_multiplier=1,                        # 敲入杠杆率，默认为1
            val_date2=None,                         # 第二日内时间
            year_base=245,                          # 每年的天数，交易日算一般定为245
            s_steps=4000,                           # S网格点切分的个数
            time_steps_per_day=1,                   # T网格点每日切分的个数，一般定为1
            is_adjust=True,                         # 是否计算平滑pv和delta
            n=1,                                    # 计算平滑pv和delta所用的倍数n
            cal_vega=True,                          # 是否计算Vega
            cal_rho=False,                           # 是否计算Rho
            cal_phi=False,                           # 是否计算Phi
            ds=0.001,                               # 计算希腊字母时差分的ds
            is_optimized=False,                     # 是否优化pv和Delta的计算逻辑
    ):

        if method in [DiscountMethod.fix_amount, DiscountMethod.fix_notional]:
            self.method = method
        else:
            raise Exception('Wrong Discount Method!')

        is_enhanced = False
        is_spot_close_to_ki = False
        adjust_remaining_time = 1.0
        differential_step = 0.001

        if is_optimized:
            is_enhanced = enhanced_multiplier > 0
            if is_enhanced:
                # 增强模式下的参数设置
                value_date1 = np.floor(val_date)
                value_date2 = val_date
                # 检查标的价格离敲入还是敲出更近
                is_spot_close_to_ki = abs(spot - ki_barrier) < abs(spot - ko_barriers[0])
                adjust_remaining_time = 1.0
                differential_step = 0.005 # 增强用千5的差分，更平滑
            else:
                # 非增强模式下的参数设置
                value_date1 = val_date
                value_date2 = np.floor(val_date) + 0.001 # 凤凰6.0的盘中估值不能用整点
                adjust_remaining_time = 0.5 # 强制校正的剩余日内时间
        else:
            value_date1 = value_date2 = val_date
            differential_step = 0.005

        self.is_ki_frac = is_ki_frac
        self.is_ko_frac = is_ko_frac
        self.obs_price_list = obs_price_list
        self.val_date2 = value_date2
        self.paid_phoenix_value = 0
        self.next_ko_info = None
        self.ko_fraction_array = None
        self.ki_fraction_array = None
        self.is_adjust = is_adjust
        self.adjust_remaining_time = adjust_remaining_time
        self.is_enhanced = is_enhanced
        self.is_spot_close_to_ki = is_spot_close_to_ki
        self.differential_step = differential_step

        super().__init__(
            val_date=value_date1,
            end_date=end_date,
            notional=notional,
            spot=spot,
            s0=s0,
            ko_barriers=ko_barriers,
            ko_obs_dates=ko_obs_dates,
            vol=vol,
            r=r,
            q=q,
            margin_rate=margin_rate,
            ko_coupons=ko_coupons,
            no_ko_coupon=no_ko_coupon,
            fixed_swap_coupons=fixed_swap_coupons,
            ki_flag=ki_flag,
            ki_barrier=ki_barrier,
            strike=strike,
            enhanced_strike=enhanced_strike,
            enhanced_multiplier=enhanced_multiplier,
            phoenix_coupons=phoenix_coupons,
            phoenix_barriers=phoenix_barriers,
            option_type=option_type,
            ki_multiplier=ki_multiplier,
            year_base=year_base,
            s_steps=s_steps,
            time_steps_per_day=time_steps_per_day,
            ds=ds,
            is_adjust=is_adjust,
            n=n,
            is_optimized=is_optimized,
            cal_vega=cal_vega,
            cal_rho=cal_rho,
            cal_phi=cal_phi,
        )

    def ki_payment(self, spot, idx):
        # Support scalar or array idx
        if self.is_ki_frac:
            # 计算敲入后，剩余期数的未观测比例
            ki_fraction_array = np.arange(0, self.end_date + 1e-5, 1)
            len_ko_obs_dates = len(self.ko_obs_dates)
            
            idx_arr = np.searchsorted(self.ko_obs_dates, ki_fraction_array, side='left')
            valid_mask = idx_arr < len_ko_obs_dates
            
            fractions = np.zeros_like(ki_fraction_array)
            fractions[valid_mask] = (len_ko_obs_dates - idx_arr[valid_mask]) / len_ko_obs_dates
            
            ki_fraction_array = fractions
            ki_fraction_array[-1] = 1 / len_ko_obs_dates
            self.ki_fraction_array = ki_fraction_array[self.val_date_int:]

            ki_frac = self.ki_fraction_array[idx]
    
        else:
             ki_frac = np.ones_like(idx, dtype=float)

        if self.method == DiscountMethod.fix_amount:
            base = self.s0
        else:
            base = self.strike
            
        # spot: (S,), idx: (T,)
        # payoff: (S,)
        # ki_frac: (T,)
        # result: (S, T)
        payoff = self.ki_multiplier * self.sign * (spot - self.strike) / base
        return self.notional * (payoff[:, np.newaxis] * ki_frac[np.newaxis, :] + self.margin_rate - self.swap_coupons[-1])

    def enhanced_payment(self, spot, idx):
        if self.is_ko_frac:
            ko_frac = self.ko_fraction_array[idx]
        else:
            ko_frac = 1
        return ko_frac * self.enhanced_multiplier * np.maximum(self.sign * (spot - self.enhanced_strike), 0) / self.s0

    def calculate_pv_matrix(self):

        notional = self.notional
        margin_rate = self.margin_rate
        ko_barriers = self.ko_barriers
        ko_coupons = self.ko_coupons
        swap_coupons = self.swap_coupons

        T_grid = self.T_grid
        S_grid = self.S_grid
        t_steps = self.t_steps

        if self.obs_price_list is not None:
            past_obs_num = len(self.obs_price_list)
            if_paid_phoenix = self.sign * (self.obs_price_list - self.phoenix_barriers[:past_obs_num]) > 0
            self.paid_phoenix_value = self.notional * (if_paid_phoenix * self.phoenix_coupons[:past_obs_num]).sum()

        phoenix_barriers = self.phoenix_barriers[-self.left_obs_num:]
        phoenix_coupons = self.phoenix_coupons[-self.left_obs_num:]
        left_obs_dates = self.ko_obs_dates[-self.left_obs_num:]

        # 敲出比例系数
        ko_fraction_array = (np.arange(len(self.ko_obs_dates), 0, -1) - 1) / len(self.ko_obs_dates)
        self.ko_fraction_array = ko_fraction_array[-self.left_obs_num:]

        next_ko_coupon = ko_coupons[0] + phoenix_coupons[0] - swap_coupons[0]
        next_ko_pay = notional * (next_ko_coupon + self.enhanced_payment(self.spot, 0))
        no_kiko_pay = notional * (self.no_ko_coupon - swap_coupons[0])
        self.next_ko_info = [
            left_obs_dates[0] - self.val_date_int,          # 距下一观察日的交易日天数
            ko_barriers[0],                                 # 下一观察日的敲出价格
            ko_coupons[0] - swap_coupons[0],                # 下一观察日的敲出收益（1份）
            self.enhanced_multiplier,                       # 增强参与率
            next_ko_pay,                                    # 下一观察日的敲出收益（实际）
            no_kiko_pay                                     # 不敲入不敲出到期收益（实际）
        ]
        obs_idx = np.round((left_obs_dates - self.val_date_int) * self.TimeStepsPerDay).astype(int)
        obs_map = {idx: i for i, idx in enumerate(obs_idx)}

        noki_matrix = np.zeros([self.s_steps + 1, t_steps + 1], dtype=float)

        # 向量化 ki_matrix 初始化
        t_indices = np.arange(t_steps + 1)
        ki_matrix = self.ki_payment(S_grid, t_indices)

        
        # 预计算 exp(r * T) 以加速循环中的计算
        exp_r_T_grid = np.exp(self.r * T_grid)

        if self.option_type == OptionType.call:

            # 终值条件
            phoenix_coupon_last = np.where(S_grid > phoenix_barriers[-1], phoenix_coupons[-1], 0)
            
            mask_ko = S_grid >= ko_barriers[-1]
            mask_no_kiko = (~mask_ko) & (S_grid >= self.ki_barrier)
            mask_ki = (~mask_ko) & (~mask_no_kiko)
            
            enhanced_pay_last = self.enhanced_payment(S_grid, -1)
            
            noki_matrix[mask_ko, t_steps] = notional * (ko_coupons[-1] + phoenix_coupon_last[mask_ko] - swap_coupons[-1]
                                                      + margin_rate + enhanced_pay_last[mask_ko])
                                                      
            noki_matrix[mask_no_kiko, t_steps] = notional * (self.no_ko_coupon + phoenix_coupon_last[mask_no_kiko] - swap_coupons[-1] + margin_rate)
            
            noki_matrix[mask_ki, t_steps] = ki_matrix[mask_ki, t_steps]

            # 下边界条件优化
            noki_matrix[0, :t_steps] = ki_matrix[0, :t_steps]
            if min(phoenix_coupons) > 0.0:
                # 预计算后缀和
                phoenix_suffix_sum = np.zeros(len(obs_idx) + 1)
                if S_grid[0] > np.min(phoenix_barriers):
                    terms = np.where(S_grid[0] > phoenix_barriers, 
                                     notional * phoenix_coupons / exp_r_T_grid[obs_idx], 0.0)
                    phoenix_suffix_sum[:-1] = np.cumsum(terms[::-1])[::-1]
                    
                    if phoenix_suffix_sum[0] != 0: # 只有当总和非零时才进行循环
                        k_indices = np.searchsorted(obs_idx, np.arange(t_steps), side='left')
                        mask = k_indices < len(obs_idx)
                        valid_k = k_indices[mask]
                        valid_i = np.arange(t_steps)[mask]
                        noki_matrix[0, valid_i] += phoenix_suffix_sum[valid_k] * exp_r_T_grid[valid_i]

            # 上边界条件，敲出
            k_indices = np.searchsorted(obs_idx, np.arange(t_steps), side='left')
            mask = k_indices < len(obs_idx)
            
            # Additional mask for ko condition
            safe_k = np.minimum(k_indices, len(obs_idx) - 1)
            ko_mask = (S_grid[-1] >= ko_barriers[safe_k]) & mask
            
            if np.any(ko_mask):
                valid_k = safe_k[ko_mask]
                valid_i = np.arange(t_steps)[ko_mask]
                
                dt = T_grid[obs_idx[valid_k]] - T_grid[valid_i]
                spot_temp = S_grid[-1] * np.exp((self.r - self.q) * dt)
                
                if_pay = self.sign * (spot_temp - phoenix_barriers[valid_k]) > 0
                
                df = exp_r_T_grid[valid_i] / exp_r_T_grid[obs_idx[valid_k]]
                
                noki_matrix[-1, valid_i] = (notional * (ko_coupons[valid_k] + if_pay * phoenix_coupons[valid_k] - swap_coupons[valid_k]
                                                  + self.enhanced_payment(spot_temp, valid_k)) + margin_rate
                                          ) * df

        else:

            # 终值条件
            phoenix_coupon_last = np.where(S_grid < phoenix_barriers[-1], phoenix_coupons[-1], 0)
            
            mask_ko = S_grid <= ko_barriers[-1]
            mask_no_kiko = (~mask_ko) & (S_grid <= self.ki_barrier)
            mask_ki = (~mask_ko) & (~mask_no_kiko)
            
            enhanced_pay_last = self.enhanced_payment(S_grid, -1)
            
            noki_matrix[mask_ko, t_steps] = notional * (ko_coupons[-1] + phoenix_coupon_last[mask_ko] - swap_coupons[-1]
                                                      + margin_rate + enhanced_pay_last[mask_ko])
            noki_matrix[mask_no_kiko, t_steps] = notional * (self.no_ko_coupon + phoenix_coupon_last[mask_no_kiko] - swap_coupons[-1] + margin_rate)
            noki_matrix[mask_ki, t_steps] = ki_matrix[mask_ki, t_steps]

            # 下边界条件，敲出，s = Smin
            k_indices = np.searchsorted(obs_idx, np.arange(t_steps), side='left')
            mask = k_indices < len(obs_idx)
            
            safe_k = np.minimum(k_indices, len(obs_idx) - 1)
            ko_mask = (S_grid[0] <= ko_barriers[safe_k]) & mask
            
            if np.any(ko_mask):
                valid_k = safe_k[ko_mask]
                valid_i = np.arange(t_steps)[ko_mask]
                
                dt = T_grid[obs_idx[valid_k]] - T_grid[valid_i]
                spot_temp = S_grid[0] * np.exp((self.r - self.q) * dt)
                
                if_pay = self.sign * (spot_temp - phoenix_barriers[valid_k]) > 0
                
                df = exp_r_T_grid[valid_i] / exp_r_T_grid[obs_idx[valid_k]]
                
                noki_matrix[0, valid_i] = (notional * (ko_coupons[valid_k] + if_pay * phoenix_coupons[valid_k] - swap_coupons[valid_k]
                                                 + self.enhanced_payment(spot_temp, valid_k) + margin_rate)
                                     ) * df

            # 上边界条件，敲入，s = Smax
            noki_matrix[-1, :t_steps] = ki_matrix[-1, :t_steps]
            if min(phoenix_coupons) > 0.0:
                # 预计算后缀和
                phoenix_suffix_sum = np.zeros(len(obs_idx) + 1)
                if S_grid[-1] < np.max(phoenix_barriers): # Put Option condition check
                    terms = np.where(S_grid[-1] < phoenix_barriers, 
                                     notional * phoenix_coupons / exp_r_T_grid[obs_idx], 0.0)
                    phoenix_suffix_sum[:-1] = np.cumsum(terms[::-1])[::-1]
                    
                    if phoenix_suffix_sum[0] != 0:
                        k_indices = np.searchsorted(obs_idx, np.arange(t_steps), side='left')
                        mask = k_indices < len(obs_idx)
                        valid_k = k_indices[mask]
                        valid_i = np.arange(t_steps)[mask]
                        noki_matrix[-1, valid_i] += phoenix_suffix_sum[valid_k] * exp_r_T_grid[valid_i]

        self.thomas_solve_init()
    
        # S_grid is sorted. Find the index where condition changes.
        if self.sign == 1: # Call: S <= ki_barrier
            # Find last index where S <= ki_barrier
            ki_idx = np.searchsorted(S_grid, self.ki_barrier, side='right')
            ki_slice = slice(0, ki_idx)
        else: # Put: S >= ki_barrier
            # Find first index where S >= ki_barrier
            ki_idx = np.searchsorted(S_grid, self.ki_barrier, side='left')
            ki_slice = slice(ki_idx, None)

        for i in range(t_steps - 1, -1, -1):

            noki_matrix[ki_slice, i + 1] = ki_matrix[ki_slice, i + 1].copy()

            Z_NoKI = noki_matrix[1: -1, i + 1].copy()
            
            # Modify boundary conditions on the view (modifies noki_matrix[1, i+1] and noki_matrix[-2, i+1])
            Z_NoKI[0] += self.a[0] * self.dt * noki_matrix[0, i]
            Z_NoKI[-1] += self.c[-1] * self.dt * noki_matrix[-1, i]
            
            # Solve and assign to current step i
            noki_matrix[1: -1, i] = self.thomas_solve(Z_NoKI)

            if i in obs_map:
                obs_id = obs_map[i]
                
                current_ko_barrier = ko_barriers[obs_id]
                if self.sign == 1: # Call: S >= ko_barrier
                    ko_idx = np.searchsorted(S_grid, current_ko_barrier, side='left')
                    
                    noki_matrix[ko_idx:, i] = notional * (ko_coupons[obs_id] - swap_coupons[obs_id] + self.margin_rate
                                                            + self.enhanced_payment(S_grid[ko_idx:], obs_id))
                else: # Put: S <= ko_barrier
                    ko_idx = np.searchsorted(S_grid, current_ko_barrier, side='right')
                    
                    noki_matrix[:ko_idx, i] = notional * (ko_coupons[obs_id] - swap_coupons[obs_id] + self.margin_rate
                                                            + self.enhanced_payment(S_grid[:ko_idx], obs_id))

                # Optimize phoenix check
                # if_pay_phoenix_coupon = self.sign * (S_grid[1:-1] - phoenix_barriers[obs_id]) > 0
                current_phoenix_barrier = phoenix_barriers[obs_id]
                if self.sign == 1: # S > barrier
                     ph_idx = np.searchsorted(S_grid[1:-1], current_phoenix_barrier, side='right')
                     # S_grid[1:-1][ph_idx:] are paying
                     # Indices in noki_matrix[1:-1, i] are ph_idx to end
                     if ph_idx < self.s_steps - 1:
                         digital_coupon = notional * phoenix_coupons[obs_id]
                         noki_matrix[1 + ph_idx : -1, i] += digital_coupon
                else:
                     ph_idx = np.searchsorted(S_grid[1:-1], current_phoenix_barrier, side='left')
                     # S_grid[1:-1][:ph_idx] are paying
                     if ph_idx > 0:
                         digital_coupon = notional * phoenix_coupons[obs_id]
                         noki_matrix[1 : 1 + ph_idx, i] += digital_coupon

        noki_matrix[ki_slice, 0] = ki_matrix[ki_slice, 0]
        noki_matrix2 = noki_matrix.copy()

        if self.intraday:
            dt = (self.val_int_idx - self.val_idx) / self.year_base
            intraday_value = self.intraday_value(noki_matrix[:, 0], dt)
            noki_matrix[1: -1, 0] = intraday_value

        ki_matrix = ki_matrix + self.paid_phoenix_value - self.notional * self.margin_rate
        noki_matrix = noki_matrix + self.paid_phoenix_value - self.notional * self.margin_rate

        if self.val_date2 and (self.val_date2 != int(self.val_date2)):
            if self.t_steps >= 1 and self.val_date2 > self.val_date_int:
                # 目标在网格起点之后：从val_date_int+1的收盘节点后退到val_date2
                start_col = self.TimeStepsPerDay
                dt2 = (self.val_date_int + 1 - self.val_date2) / self.year_base
            else:
                # 目标在网格起点之前或相同：从val_date_int收盘节点后退到val_date2
                start_col = 0
                dt2 = (self.val_date_int - self.val_date2) / self.year_base
            if start_col < noki_matrix2.shape[1]:
                intraday_value2 = self.intraday_value(noki_matrix2[:, start_col], dt2)
                noki_matrix2[1: -1, 0] = intraday_value2
            noki_matrix2 = noki_matrix2 + self.paid_phoenix_value - self.notional * self.margin_rate
        elif self.val_date2:
            # val_date2是整数时：说明在收盘时点，不推进，只做phoenix/margin调整
            noki_matrix2 = noki_matrix2 + self.paid_phoenix_value - self.notional * self.margin_rate

        keep_cols = min(noki_matrix.shape[1], 2 * self.TimeStepsPerDay + 1)
        return ki_matrix[:, :keep_cols], noki_matrix[:, :keep_cols], noki_matrix2[:, :keep_cols]

    def get_phoenix_carry(self, spot=None):
        spot = self.spot if spot is None else spot
        obs_dates = np.asarray(self.ko_obs_dates)
        obs_mask = obs_dates == self.val_date_int
        obs_ids = np.where(obs_mask)[0]

        if len(obs_ids) == 0:
            return np.zeros_like(spot, dtype=float) if hasattr(spot, '__len__') else 0.0

        spot_array = np.asarray(spot)
        carry = np.zeros_like(spot_array, dtype=float)
        for obs_id in obs_ids:
            is_paid = self.sign * (spot_array - self.phoenix_barriers[obs_id]) > 0
            carry += np.where(is_paid, self.notional * self.phoenix_coupons[obs_id], 0.0)

        return carry.item() if np.ndim(carry) == 0 else carry

    def get_theta(self, spot=None):
        spot = self.spot if spot is None else spot
        if self.expiry:
            return 0.0
        return self.get_pv_t2(spot) + self.get_phoenix_carry(spot) - self.get_pv(spot)

    def optimize_pv_greeks(self, is_pv_only=False):
        """
        优化计算PV和delta
        is_pv_only: 是否只计算PV
        """
        # 计算价格
        price1 = self.get_pv()
        price2 = self.get_pv2()
        
        # 根据优化策略选择价格
        if self.is_optimized:
            if self.is_enhanced:
                price = price1 if self.is_spot_close_to_ki else price2
            else:
                price = price2
        else:
            price = price1
        
        result = np.zeros(7)
        result[0] = price
        
        # 如果只需要PV，直接返回
        if is_pv_only:
            return result
        
        # 计算希腊字母
        delta = self.get_delta(ds=self.differential_step)
        gamma = self.get_gamma(ds=self.differential_step)
        vega = self.get_vega()
        theta = self.get_theta()
        rho = 0.0
        phoenix_payoff = self.paid_phoenix_value
        
        # 根据优化策略选择Delta
        result[1] = self.get_adjust_delta(t_limit=self.adjust_remaining_time) if self.is_optimized else delta
        result[2] = gamma
        result[3] = vega
        result[4] = theta
        result[5] = rho
        result[6] = phoenix_payoff
        
        return result
