import time
from collections import defaultdict, deque

class PerfMeter:
    """
    每秒打印一次：
      - 事件频率（tick）
      - 各段耗时统计（ms）：avg/min/max
      - dt 抖动（ms）：avg/min/max
    """
    def __init__(self, name: str, print_every_s: float = 1.0):
        self.name = name
        self.print_every_s = print_every_s
        self.last_print = time.time()
        self.count = 0

        self.t_cost_sum = defaultdict(float)
        self.t_cost_min = defaultdict(lambda: 1e9)
        self.t_cost_max = defaultdict(float)

        self.last_tick_t = None
        self.dt_sum = 0.0
        self.dt_min = 1e9
        self.dt_max = 0.0

    def tick(self):
        now = time.time()
        self.count += 1
        if self.last_tick_t is not None:
            dt = now - self.last_tick_t
            self.dt_sum += dt
            self.dt_min = min(self.dt_min, dt)
            self.dt_max = max(self.dt_max, dt)
        self.last_tick_t = now
        self._maybe_print()

    def add_cost_ms(self, key: str, ms: float):
        self.t_cost_sum[key] += ms
        self.t_cost_min[key] = min(self.t_cost_min[key], ms)
        self.t_cost_max[key] = max(self.t_cost_max[key], ms)

    def _maybe_print(self):
        now = time.time()
        if now - self.last_print < self.print_every_s:
            return
        elapsed = now - self.last_print
        fps = self.count / elapsed if elapsed > 1e-6 else 0.0

        # dt stats
        dt_n = max(1, self.count - 1)
        dt_avg_ms = (self.dt_sum / dt_n) * 1000.0
        dt_min_ms = (self.dt_min if self.dt_min < 1e8 else 0.0) * 1000.0
        dt_max_ms = self.dt_max * 1000.0

        parts = [f"[{self.name}] fps={fps:.1f} dt_ms(avg/min/max)={dt_avg_ms:.2f}/{dt_min_ms:.2f}/{dt_max_ms:.2f}"]

        # costs
        for k in sorted(self.t_cost_sum.keys()):
            avg = self.t_cost_sum[k] / max(1, self.count)
            mn = self.t_cost_min[k] if self.t_cost_min[k] < 1e8 else 0.0
            mx = self.t_cost_max[k]
            parts.append(f"{k}_ms(avg/min/max)={avg:.2f}/{mn:.2f}/{mx:.2f}")

        print(" ".join(parts))

        # reset
        self.last_print = now
        self.count = 0
        self.t_cost_sum.clear()
        self.t_cost_min.clear()
        self.t_cost_max.clear()
        self.last_tick_t = None
        self.dt_sum = 0.0
        self.dt_min = 1e9
        self.dt_max = 0.0
