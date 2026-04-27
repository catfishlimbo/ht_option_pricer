import re
import numpy as np


class CriticalPointGrid:

    """
    set uniform grid with critical points
    """

    def __init__(
            self,
            max_point,
            critical_point1,
            critical_point2,
            steps,
    ):
        self.max_point = max_point
        self.critical_point1 = critical_point1
        self.critical_point2 = critical_point2
        self.steps = steps

        self.min_point = 0
        self.interval = 0
        self.success = False

    def single_point(self):
        # 根据初始s_steps计算区间内的格点数量，至少1个
        segment_num = max(int(self.critical_point1 / self.max_point * self.steps) - 1, 1)
        self.interval = round(self.critical_point1 / segment_num, 4)
        self.min_point = self.critical_point1 - segment_num * self.interval

    def several_points(self):
        critical_segment = round(abs(self.critical_point1 - self.critical_point2), 8)
        segment_num = max(int(critical_segment / self.max_point * self.steps), 2)

        # 在现格点数量的 0.9~2 倍范围内 查找合适的interval（小数点内6位）；
        # 超出范围格点太多，记为失败，不再考虑两个点均卡网格点
        for i in range(int(segment_num * 0.9), (segment_num * 2), 1):
            self.interval = critical_segment / i
            match = re.search(r'\.(\d+)$', str(self.interval))
            if len(match.group(1)) <= 6:
                self.success = True
                break
        if self.success:
            self.steps = int(self.max_point / self.interval)
            left_point = min(self.critical_point1, self.critical_point2)
            left_num = int(left_point / self.max_point * self.steps)
            self.min_point = round(left_point - left_num * self.interval, 8)

    def set_grid(self):
        if self.critical_point2:
            self.several_points()
            if not self.success:
                self.single_point()
        else:
            self.single_point()
        return np.array([self.min_point + self.interval * i for i in range(0, self.steps + 1, 1)])


if __name__ == "__main__":
    a = CriticalPointGrid(
        max_point=200,
        critical_point1=100,
        critical_point2=98.75,
        steps=2000
    ).set_grid()


