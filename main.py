from utils import *
import sys
import numpy as np
import time

base_system = Coefficients().generate_system()

other_coeff = Coefficients()
other_coeff.c1 *= 1.01
delta_c1 = other_coeff.generate_delta_system()

other_coeff = Coefficients()
other_coeff.c2 *= 1.01
delta_c2 = other_coeff.generate_delta_system()

other_coeff = Coefficients()
other_coeff.m1 *= 1.01
delta_m1 = other_coeff.generate_delta_system()

other_coeff = Coefficients()
other_coeff.m2 *= 1.01
delta_m2 = other_coeff.generate_delta_system()

base_group = SystemGroup(base_system, [delta_c1, delta_c2, delta_m1, delta_m2], 2)


theta_c1 = np.array([1.0, 0.0, 0.0, 0.0])
theta_c2 = np.array([0.0, 1.0, 0.0, 0.0])
theta_m1 = np.array([0.0, 0.0, 1.0, 0.0])
theta_m2 = np.array([0.0, 0.0, 0.0, 1.0])

# slide_group = sliding_window(base_group, 10)
# out = base_group.simulate_exact_llr(alpha, theta, 3000, 60000, start=500)
# false_positive = np.mean(out < 0, 0)

# total = int(sys.argv[2])



idx = int(sys.argv[1])            # 0 .. 145
# if idx < 126:                     # t1 = 0..20, m1 = 0..5
#     t1, m1, t2 = idx % 21, idx // 21, 0
# else:                             # t2 = 1..20 (t2 = 0 is already covered)
#     t1, m1, t2 = 0, 0, idx - 125

start = time.time()

N = 5_000_000
n_sim = 200_000
step = 1_000

N = 500_000
n_sim = 20_000
step = 100

# Up to 40 (included)
t1 = 0
t2 = 0
t3 = 0
t4 = 0

if idx < 6:
    t1 = idx * 3
elif idx < 11:
    t2 = (idx - 5) * 3
elif idx < 16:
    t3 = (idx - 10)
else:
    t4 = (idx - 15)

theta = theta_c1 * t1 + theta_c2 * t2 + theta_m1 * t3 + theta_m2 * t4
alpha = theta
for b in range(2, 3):
    MCMiss(base_group, alpha, theta, n_sim, N, b, step=step).save(f"outputs/{t1:0>2}-{t2:0>2}-{t3:0>2}-{t4:0>2}-{b:0>2}.npy")
    # MCMiss(base_group, alpha, theta, N, n_sim, b, step=step).save(f"outputs/{t1:0>2}-{t2:0>2}-{b:0>2}.npy")


total_time = time.time() - start
print(f"Total time: {int(total_time)} s")
