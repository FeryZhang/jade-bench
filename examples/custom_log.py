"""JADE works with any model and task: log one row per event with a verdict and a latency."""
import numpy as np
import pandas as pd

import jade

rng = np.random.default_rng(0)
frames = np.repeat(np.arange(500), 2)                       # two required outputs per frame
latency = np.repeat(rng.gamma(9.0, 5.0, 500), 2)            # one measured latency per frame (ms)
correct = rng.random(1000) < np.where(latency > 50, 0.7, 0.8)
log = pd.DataFrame({"frame": frames, "correct": correct, "lat_ms": latency})
log.to_csv("my_events.csv", index=False)                    # -> jade metrics my_events.csv --cluster frame -D 50

d = jade.decompose(log.correct, log.lat_ms, deadline=50)
print(jade.format_decomposition(d, jade.bootstrap(log.correct, log.lat_ms, 50, cluster=log.frame)))
