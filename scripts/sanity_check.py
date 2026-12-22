"""Phase-0 sanity check: do the model numbers land in a physically sane range?

Run with:  python -m scripts.sanity_check
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcmfdrl.config import get_in, load_config
from mcmfdrl.env.channel import shannon_rate_bps
from mcmfdrl.env.queueing import (
    edge_response_time,
    edge_service_rate_per_processor,
    offload_response_time,
    vehicle_response_time,
    vehicle_service_rate,
)


def main() -> int:
    cfg = load_config()

    task_bits = 15e6
    cycles_per_bit = get_in(cfg, "tasks.cycles_per_bit")
    lambda_i = get_in(cfg, "tasks.arrival_rate")
    mean_task_bits = sum(get_in(cfg, "tasks.input_bits")) / 2

    f_v = 1.5e9
    mu_v = vehicle_service_rate(f_v, task_bits, cycles_per_bit)

    f_e = 3.75e9
    n = get_in(cfg, "edges.processors")
    mu_e = edge_service_rate_per_processor(f_e, mean_task_bits, cycles_per_bit)

    B = get_in(cfg, "channel.bandwidth_hz")
    P = get_in(cfg, "channel.tx_power_dbm")
    alpha = get_in(cfg, "channel.path_loss_exponent")
    noise = get_in(cfg, "channel.noise_dbm")

    print("== per-vehicle service rate (Eq. 4) ==")
    print(f"  f_v={f_v/1e9:.2f} GHz, b={task_bits/1e6:.0f} Mbit, s={cycles_per_bit} cycle/bit")
    print(f"  mu_v = {mu_v:.3f} task/s   (one task takes {1/mu_v:.2f} s of pure compute)")

    print("\n== local execution (Eq. 6), M/M/1 ==")
    t_local = vehicle_response_time(mu_v, lambda_i)
    print(f"  w=lambda={lambda_i} task/s, rho={lambda_i/mu_v:.2f}")
    print(f"  t_vi = {t_local:.3f} s")

    print("\n== edge execution (Eq. 9 + Eq. 12), M/M/4 ==")
    print(f"  f_e={f_e/1e9:.2f} GHz/processor, n={n}, mu_e={mu_e:.3f} task/s -> capacity {n*mu_e:.1f} task/s")
    for w_e in (0.0, 2.0, 5.0, 8.0):
        t_e = edge_response_time(n, mu_e, w_e)
        print(f"  w_e={w_e:>4.1f} task/s -> rho={w_e/(n*mu_e):.2f}, t_ej={t_e:8.4f} s")

    print("\n== V2I transmission (Eq. 2) ==")
    for d in (50.0, 100.0, 200.0, 500.0):
        rt = shannon_rate_bps(B, P, d, alpha, noise)
        print(f"  d={d:>5.0f} m -> rt={rt/1e6:7.3f} Mbit/s -> b/rt={task_bits/rt:6.3f} s")

    print("\n== end-to-end candidate plans for one task ==")
    t_offload_idle = offload_response_time(n, mu_e, 2.0, task_bits, shannon_rate_bps(B, P, 100.0, alpha, noise))
    t_offload_busy = offload_response_time(n, mu_e, 8.0, task_bits, shannon_rate_bps(B, P, 200.0, alpha, noise))
    print(f"  local only          : {t_local:7.3f} s")
    print(f"  offload @100m idle  : {t_offload_idle:7.3f} s")
    print(f"  offload @200m busy  : {t_offload_busy:7.3f} s")

    times = [t_local, t_offload_idle, t_offload_busy]
    ok = all(0.1 <= t <= 100.0 for t in times)
    print(f"\nacceptance (all times within 0.1~100 s): {'PASS' if ok else 'FAIL'}")
    if not ok:
        return 1
    if not all(math.isfinite(t) for t in times):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
