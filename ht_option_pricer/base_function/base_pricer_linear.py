# 适用于线性结构的期权 -- 部分希腊字母=0

class BasePricerLinear:
    def __init__(self):
        self.spot = None
        self.r = None
        self.q = None
        self.vol = None
        self.val_date = None
        self.end_date = None
        self.ds = 0.01

    def get_delta(self):
        ds = self.ds
        spot0 = self.spot
        spot1 = self.spot * (1 - ds)
        spot2 = self.spot * (1 + ds)
        self.spot = spot1
        pv1 = self.get_pv()
        self.spot = spot2
        pv2 = self.get_pv()
        self.spot = spot0
        delta = (pv2 - pv1) / (2 * spot0 * ds)
        return delta

    @staticmethod
    def get_gamma():
        return 0

    @staticmethod
    def get_vega():
        return 0

    def get_theta(self):
        if self.val_date < self.end_date:
            dt = 1
        else:
            dt = 0
        t0 = self.val_date
        t2 = t0 + dt
        pv0 = self.get_pv()
        self.val_date = t2
        pv2 = self.get_pv()
        theta = pv2 - pv0
        return theta

    @staticmethod
    def get_rho():
        return 0

    @staticmethod
    def get_phi():
        return 0

    @staticmethod
    def get_dddt():
        return 0

    @staticmethod
    def get_dddq():
        return 0

    def get_greeks(self):
        return {
            'delta': self.get_delta(),
            'gamma': self.get_gamma(),
            'vega': self.get_vega(),
            'theta': self.get_theta(),
            'rho': self.get_rho(),
            'phi': self.get_phi(),
            'dddt': self.get_dddt(),
            'dddq': self.get_dddq()
        }


