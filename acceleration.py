"""Keep GPU work off a busy device and retry after a short cooldown."""
from time import perf_counter


class GpuRoute:
    def __init__(self,model,cpu_seconds):
        self.model=model
        self.cpu_seconds=cpu_seconds
        self.slow=0
        self.retry_at=0.

    def ready(self):
        return perf_counter()>=self.retry_at

    def observe(self,elapsed):
        self.slow=self.slow+1 if elapsed>self.cpu_seconds*1.2 else 0
        if self.slow>=3:
            self.retry_at=perf_counter()+15.
            self.slow=0
