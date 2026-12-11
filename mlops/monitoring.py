from collections import deque
class Monitor:
    def __init__(self):
        self.total_predictions=0; self.total_errors=0; self.cancel_flags=deque(maxlen=100); self.latencies=[]
    def record(self,latency_ms,cancel_flag=None,error=False):
        self.total_predictions+=1; self.total_errors+=int(error); self.latencies.append(float(latency_ms))
        if cancel_flag is not None:self.cancel_flags.append(bool(cancel_flag))
    def metrics(self):
        import numpy as np
        return {"total_predictions":self.total_predictions,"total_errors":self.total_errors,
                "cancel_flag_share_last_100":sum(self.cancel_flags)/len(self.cancel_flags) if self.cancel_flags else 0,
                "latency_p50":float(np.percentile(self.latencies,50)) if self.latencies else 0,
                "latency_p95":float(np.percentile(self.latencies,95)) if self.latencies else 0,
                "latency_p99":float(np.percentile(self.latencies,99)) if self.latencies else 0}
