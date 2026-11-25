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

# 2 specifies that the first 2 coordinates of the output are used to get the probability, conditioned on the rest of the output
base_group = SystemGroup(base_system, [delta_c1, delta_c2, delta_m1, delta_m2], 2)


theta_c1 = np.array([1.0, 0.0, 0.0, 0.0])
theta_c2 = np.array([0.0, 1.0, 0.0, 0.0])
theta_m1 = np.array([0.0, 0.0, 1.0, 0.0])
theta_m2 = np.array([0.0, 0.0, 0.0, 1.0])


# A total of 80 experiments are to be conducted
# 0 - 79 inclusive

idx = int(sys.argv[1])            # 0 .. 79

start = time.time()

N = 500_000
n_sim = 20_000
step = 100

# n_sim = 200
# N = 5_000

value_range = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

n_values = len(value_range) # 20

theta = np.zeros(4)

component_idx = idx // 20
value_idx = idx % 20

theta[component_idx] = value_range[value_idx]

alpha = theta
MCMiss(base_group, alpha, theta, n_sim, N, b=2, step=step).save(f"output/{component_idx}-{value_idx}.npy")

total_time = time.time() - start
print(f"Total time: {int(total_time)} s")