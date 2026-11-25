import numpy as np

from copy import copy

from numpy.typing import NDArray
from scipy.linalg import expm

from scipy.linalg import solve_discrete_lyapunov, solve_discrete_are

from scipy.linalg import sqrtm
from scipy.stats import Normal


class Covariances:
    # Stores the steady state covariance matrices of a dynamical system
    def __init__(self, cov_x: NDArray, cov_y: NDArray):
        self.x = cov_x
        self.y = cov_y

class DeltaSystem:
    # Stores deviations in A and Q
    def __init__(self, A: NDArray, Q: NDArray):
        self.A = A
        self.Q = Q

    def __mul__(self, factor):
        return DeltaSystem(
            self.A * factor,
            self.Q * factor,
        )

class System:
    # A linear(ized) system, with matrices A, C, Q and R
    def __init__(self, A: NDArray, C: NDArray, Q: NDArray, R: NDArray):
        self.A = A
        self.C = C
        self.Q = Q
        self.R = R

        self.n_outputs, self.n_states = self.C.shape
        self.max_eig = np.max([np.linalg.norm(x) for x in np.linalg.eig(self.A).eigenvalues])


    # Simulate the system n_sims times running for n_steps, removing the first steps to avoid the effect of the initial state
    def simulate(self, n_sims: int, n_steps: int, start: int=100):
        n_steps += start
        all_x = np.zeros((n_sims, n_steps, self.n_states))

        all_w = np.random.multivariate_normal(np.zeros(self.n_states), self.Q, (n_sims, n_steps))
        all_v = np.random.multivariate_normal(np.zeros(self.n_outputs), self.R, (n_sims, n_steps))

        for k in range(n_steps-1):
            all_x[:, k+1, :] = np.einsum("ij,sj->si", self.A, all_x[:, k, :]) + all_w[:, k, :]

        all_y = np.einsum("yx,skx->sky", self.C, all_x) + all_v
        return (all_x[:, start:, :], all_y[:, start:, :])


    # Get the steady state covariance matrices of the system
    def get_ss_covariances(self):
        sigma_x = solve_discrete_lyapunov(self.A, self.Q)
        sigma_y = self.C @ sigma_x @ self.C.T + self.R
        return Covariances(sigma_x, sigma_y)
        

    def __add__(self, other: "DeltaSystem"):
        return System(
            self.A + other.A,
            self.C,
            self.Q + other.Q,
            self.R
        )

    def __mul__(self, factor):
        return System(
            self.A * factor,
            self.C * factor,
            self.Q * factor,
            self.R * factor,
        )


# Take a system and obtain the matrices corresponding to the same system, with a memory of the last b outputs
def slide_base(base_system: System, b: int):
    n_x, n_y = base_system.n_states, base_system.n_outputs
    A, C, Q, R = base_system.A, base_system.C, base_system.Q, base_system.R

    new_A = np.block([
        [
            A,
            np.zeros((n_x, b*n_y)),
            np.zeros((n_x, n_y))
        ],
        [
            C @ A,
            np.zeros((n_y, b*n_y)),
            np.zeros((n_y, n_y))
        ],
        [
            np.zeros((n_y * b, n_x)),
            np.eye(b * n_y),
            np.zeros((b * n_y, n_y))
        ]
    ])

    new_C = np.block([
        [np.zeros((n_y*(b+1), n_x)), np.eye(n_y*(b+1))]
    ])
    
    new_Q = np.block([
        [
            Q,
            Q @ C.T,
            np.zeros((n_x, n_y*b))
        ],
        [
            C @ Q,
            C @ Q @ C.T + R,
            np.zeros((n_y, n_y*b))
        ],
        [
            np.zeros((n_y*b, n_x)),
            np.zeros((n_y*b, n_y)),
            np.zeros((n_y*b, n_y*b)),
        ],
    ])
    new_R = np.zeros((n_y*(b+1), n_y*(b+1)))

    return System(new_A, new_C, new_Q, new_R)


# Take a difference of a system and adapt it to the system with a memory of the last b measurements
def slide_derivative(base_system: System, delta_system: DeltaSystem, b: int):
    n_y = base_system.n_outputs
    n_x = base_system.n_states
    new_A = np.block([
        [
            delta_system.A,
            np.zeros((n_x, b*n_y)),
            np.zeros((n_x, n_y))
        ],
        [
            base_system.C @ delta_system.A,
            np.zeros((n_y, b*n_y)),
            np.zeros((n_y, n_y))
        ],
        [
            np.zeros((n_y * b, n_x)),
            np.zeros((b * n_y, b * n_y)),
            np.zeros((b * n_y, n_y))
        ]
    ])

    new_Q = np.block([
        [
            delta_system.Q,
            delta_system.Q @ base_system.C.T,
            np.zeros((n_x, n_y*b))
        ],
        [
            base_system.C @ delta_system.Q,
            base_system.C @ delta_system.Q @ base_system.C.T,
            np.zeros((n_y, n_y*b))
        ],
        [
            np.zeros((n_y*b, n_x)),
            np.zeros((n_y*b, n_y)),
            np.zeros((n_y*b, n_y*b)),
        ],
    ])

    return DeltaSystem(new_A, new_Q)


# A simple, normal distribution
class NormalDistribution:
    def __init__(self, mu: NDArray, sigma: NDArray):
        self.mu = mu
        self.sigma = sigma

    def ratio(self):
        return self.mu/np.sqrt(self.sigma)


# Remove low magnitude components of a matrix
def noise_factor(cov: NDArray):
    eigval, eigvec = np.linalg.eigh(cov)
    keep = eigval > 1e-12 * max(eigval.max(), 1e-300)
    return eigvec[:, keep] * np.sqrt(eigval[keep])


class SystemGroup:
    # A combination of a system and its possible deviations.
    def __init__(self, system_base: System, system_delta: list[DeltaSystem], ell: int): #, z_matrices: None|tuple[NDArray, NDArray]=None):

        self.ell = ell

        self.system_base = system_base
        self.system_delta = system_delta

        self.n_x = system_base.C.shape[1]
        self.n_y = system_base.C.shape[0]
        self.n_delta = len(system_delta)

        self.A_delta = np.stack([x.A for x in system_delta], 0)
        self.Q_delta = np.stack([x.Q for x in system_delta], 0)

        A = self.system_base.A
        C = self.system_base.C
        Q = self.system_base.Q
        R = self.system_base.R

        # Compute the base covariances
        self.sigma_base_x = solve_discrete_lyapunov(A, Q)
        self.sigma_base_y = C @ self.sigma_base_x @ C.T + R


        # Compute the linearized covariance variations
        self.all_sigma_delta_x = [np.zeros((self.n_x, self.n_x)) for _ in range(self.n_delta)]
        self.all_sigma_delta_y = [np.zeros((self.n_y, self.n_y)) for _ in range(self.n_delta)]

        for d, sys_delta in enumerate(self.system_delta):
            d_A = sys_delta.A
            d_Q = sys_delta.Q
            delta_sigma_x = solve_discrete_lyapunov(
                A,
                d_A @ self.sigma_base_x @ A.T
                + A @ self.sigma_base_x @ d_A.T
                + d_Q
            )

            delta_sigma_y = C @ delta_sigma_x @ C.T

            self.all_sigma_delta_x[d] = delta_sigma_x
            self.all_sigma_delta_y[d] = delta_sigma_y


        self.lamb = np.zeros((len(system_delta), len(system_delta)))
        self.psi = np.zeros((len(system_delta), len(system_delta)))

        B0 = self.system_base.A @ self.sigma_base_x @ self.system_base.C.T

        sigma_y_inv = np.linalg.inv(self.sigma_base_y)
        sigma_bb_inv = np.linalg.inv(self.sigma_base_y[ell:, ell:])

        M = []
        X = []
        for i in range(len(system_delta)):
            M_i = sigma_y_inv @ self.all_sigma_delta_y[i] @ sigma_y_inv
            M_i[ell:, ell:] -= sigma_bb_inv @ self.all_sigma_delta_y[i][ell:, ell:] @ sigma_bb_inv
            M.append(M_i)
            X.append(solve_discrete_lyapunov(self.system_base.A, B0 @ M[i] @ B0.T))

        for i in range(len(system_delta)):
            for j in range(len(system_delta)):
                self.lamb[i, j] = 0.5 * np.trace(
                    M[i] @ self.all_sigma_delta_y[j]
                )

                self.psi[i, j] = 0.5 * np.trace(
                    self.system_base.C.T @ M[i] @ self.system_base.C @ X[j]
                    + self.system_base.C.T @ M[j] @ self.system_base.C @ X[i]
                )



    def get_system_from_vector(self, vector: NDArray):
        # Obtain the system with a deviation parameterized by theta.
        return sum([self.system_delta[i]*vector[i] for i in range(self.n_delta)], start=self.system_base)



    def simulate_exact_llr(
        self,
        alpha: NDArray,
        theta: NDArray,
        n_sim: int,
        n_k: int,
        start: int=100,
        rng:None|np.random.Generator = None,
        record: NDArray|None=None,
    ):
        if rng is None:
            rng = np.random.default_rng()

        if record is None:
            record = np.arange(n_k)

        real_system = self.get_system_from_vector(theta)
        anomaly_hypothesis_system = self.get_system_from_vector(alpha)

        sigma_0 = self.system_base.get_ss_covariances().y
        sigma_alpha = anomaly_hypothesis_system.get_ss_covariances().y


        omega_0 = np.linalg.inv(sigma_0) - np.block([
            [np.zeros((self.ell, self.ell)), np.zeros((self.ell, self.n_y - self.ell))],
            [np.zeros((self.n_y - self.ell, self.ell)), np.linalg.inv(sigma_0[self.ell:,self.ell:])]
        ])

        omega_alpha = np.linalg.inv(sigma_alpha) - np.block([
            [np.zeros((self.ell, self.ell)), np.zeros((self.ell, self.n_y - self.ell))],
            [np.zeros((self.n_y - self.ell, self.ell)), np.linalg.inv(sigma_alpha[self.ell:,self.ell:])]
        ])

        c = 0.5 * (
            np.linalg.slogdet(sigma_0)[1] - np.linalg.slogdet(sigma_0[self.ell:,self.ell:])[1]
            - np.linalg.slogdet(sigma_alpha)[1] + np.linalg.slogdet(sigma_alpha[self.ell:,self.ell:])[1]
        )
        M = 0.5 * (omega_0 - omega_alpha)

        # _, y = real_system.simulate(n_sim, n_k, start=start)

        L_w, L_v = noise_factor(real_system.Q), noise_factor(real_system.R)

        cum_ll_diff = np.zeros((n_sim, len(record)), dtype=np.float32)
        x = np.zeros((n_sim, real_system.n_states))
        cum = np.zeros(n_sim)
        r = 0

        for k in range(start + n_k):
            y = x @ real_system.C.T + rng.standard_normal((n_sim, L_v.shape[1])) @ L_v.T
            if k >= start:
                cum += c + np.sum((y @ M) * y, 1)
                if r < len(record) and k - start == record[r]:
                    cum_ll_diff[:, r] = cum
                    r += 1
            x = x @ real_system.A.T + rng.standard_normal((n_sim, L_w.shape[1])) @ L_w.T


        return cum_ll_diff

    def get_llr_distribution(self, alpha: NDArray, theta: NDArray, linearized: bool):
        if linearized:
            mu = alpha.T @ self.lamb @ (theta - 0.5 * alpha)
            cov = alpha.T @ (self.lamb + self.psi) @ alpha
            return NormalDistribution(mu, cov)

        system_0 = self.system_base
        system_alpha = sum([self.system_delta[i]*alpha[i] for i in range(self.n_delta)], start=self.system_base)
        system_theta = sum([self.system_delta[i]*theta[i] for i in range(self.n_delta)], start=self.system_base)

        sigma_0 = system_0.get_ss_covariances().y
        sigma_alpha = system_alpha.get_ss_covariances().y
        sigma_theta_x = system_theta.get_ss_covariances().x
        sigma_theta_y = system_theta.get_ss_covariances().y


        omega_0 = np.linalg.inv(sigma_0)
        omega_0[self.ell:, self.ell:] -= np.linalg.inv(sigma_0[self.ell:, self.ell:])
        omega_alpha = np.linalg.inv(sigma_alpha)
        omega_alpha[self.ell:, self.ell:] -= np.linalg.inv(sigma_alpha[self.ell:, self.ell:])

        M = omega_0 - omega_alpha

        B = system_theta.A @ sigma_theta_x @ system_theta.C.T
        X = solve_discrete_lyapunov(system_theta.A, B @ M @ B.T)

        log_det_0 = np.linalg.slogdet(sigma_0)[1] - np.linalg.slogdet(sigma_0[self.ell:, self.ell:])[1]
        log_det_alpha = np.linalg.slogdet(sigma_alpha)[1] - np.linalg.slogdet(sigma_alpha[self.ell:, self.ell:])[1]
        mu = 1/2 * (log_det_0 - log_det_alpha + np.trace(M @ sigma_theta_y))

        cov = 1/2 * np.trace(M @ sigma_theta_y @ M @ sigma_theta_y) \
            + np.trace(system_theta.C.T @ M @ system_theta.C @ X)

        exact_distribution = NormalDistribution(mu, cov)

        return exact_distribution


    def get_miss_rate(self, alpha: NDArray, theta: NDArray, N: NDArray|int, linearized: bool):
        if type(N) == int:
            N = np.arange(N)

        dist = self.get_llr_distribution(alpha, theta, linearized)
        rate = dist.mu/np.sqrt(dist.sigma)
        return Normal().cdf(- np.sqrt(N) * rate)


    def get_required_samples(self, alpha: NDArray, theta: NDArray, miss_rate: float, linearized: bool):
        dist = self.get_llr_distribution(alpha, theta, linearized)
        rate = dist.mu/np.sqrt(dist.sigma)

        N = np.square(Normal().icdf(miss_rate)/rate)
        return N



def sliding_window(original: SystemGroup, b: int) -> SystemGroup:
    # b = 0 implies no measurements are saved

    base_system = slide_base(
        original.system_base,
        b,
    )

    new_deltas = [slide_derivative(original.system_base, d, b) for d in original.system_delta]
        

    return SystemGroup(base_system, new_deltas, original.ell)



from scipy.signal import oaconvolve   # add to cell 0

def window_covariance(system: System, b: int):
    # Covariance of [y_k, y_{k-1}, ..., y_{k-b}]; block (i, j) = E[y_{k-i} y_{k-j}^T]
    cov = system.get_ss_covariances()
    n_y = system.n_outputs
    gammas = [cov.y]
    P = system.A @ cov.x @ system.C.T
    for _ in range(b):
        gammas.append(system.C @ P)        # E[y_{k+m} y_k^T]
        P = system.A @ P
    S = np.zeros((n_y*(b+1), n_y*(b+1)))
    for i in range(b+1):
        for j in range(b+1):
            S[i*n_y:(i+1)*n_y, j*n_y:(j+1)*n_y] = gammas[j-i] if j >= i else gammas[i-j].T
    return S

def window_predictor(system: System, b: int, ell: int):
    # Predict t = y_k[:ell] from z = (y_k[ell:], y_{k-1}, ..., y_{k-b}): t = F z + e, e ~ N(0, P)
    S = window_covariance(system, b)
    F = np.linalg.solve(S[ell:, ell:], S[ell:, :ell]).T
    P = S[:ell, :ell] - F @ S[ell:, :ell]
    return F, P

def fir(y: NDArray, G: NDArray):
    # out[:, k, o] = sum_j sum_i G[j, o, i] y[:, k + b - j, i], for k = 0..len-b-1
    n_out = y.shape[1] - G.shape[0] + 1
    out = np.zeros((y.shape[0], n_out, G.shape[1]))
    for o in range(G.shape[1]):
        for i in range(G.shape[2]):
            if np.any(G[:, o, i]):
                out[:, :, o] += oaconvolve(y[:, :, i], G[None, :, o, i], mode="valid", axes=1)
    return out

def simulate_window_llr(group: SystemGroup, alpha, theta, b: int, n_sim: int, n_k: int, chunk: int=2000, rng=None, record=None):
    if rng is None:
        rng = np.random.default_rng()
    if record is None:
        record = np.arange(n_k)
    ell, n_y = group.ell, group.n_y

    real_system = group.get_system_from_vector(theta)
    F_0, P_0 = window_predictor(group.system_base, b, ell)
    F_a, P_a = window_predictor(group.get_system_from_vector(alpha), b, ell)
    P_0_inv, P_a_inv = np.linalg.inv(P_0), np.linalg.inv(P_a)
    c = 0.5 * (np.linalg.slogdet(P_0)[1] - np.linalg.slogdet(P_a)[1])

    # Filter taps G[j] (ell x n_y) acting on y_{k-j}; G[0] only sees y_k[ell:]
    def taps(F):
        G = np.zeros((b+1, ell, n_y))
        G[0][:, ell:] = F[:, :n_y-ell]
        for j in range(1, b+1):
            G[j] = F[:, n_y-ell+(j-1)*n_y : n_y-ell+j*n_y]
        return G
    G_0, G_a = taps(F_0), taps(F_a)

    A, C = real_system.A, real_system.C
    L_w, L_v = noise_factor(real_system.Q), noise_factor(real_system.R)
    L_x = noise_factor(real_system.get_ss_covariances().x)
    x = rng.standard_normal((n_sim, L_x.shape[1])) @ L_x.T

    # Buffer holds the b previous outputs followed by the current chunk
    y = np.zeros((n_sim, b + chunk, n_y))
    for k in range(b):           # fill the past with a stationary run
        y[:, k] = x @ C.T + rng.standard_normal((n_sim, L_v.shape[1])) @ L_v.T
        x = x @ A.T + rng.standard_normal((n_sim, L_w.shape[1])) @ L_w.T

    cum_ll_diff = np.zeros((n_sim, len(record)), dtype=np.float32)
    cum = np.zeros(n_sim)
    r = 0
    for k0 in range(0, n_k, chunk):
        T = min(chunk, n_k - k0)
        for k in range(T):
            y[:, b + k] = x @ C.T + rng.standard_normal((n_sim, L_v.shape[1])) @ L_v.T
            x = x @ A.T + rng.standard_normal((n_sim, L_w.shape[1])) @ L_w.T

        # Prediction errors for every step of the chunk: a multichannel FIR filter, done with FFTs
        seg = y[:, :b+T]
        e_0 = y[:, b:b+T, :ell] - fir(seg, G_0)
        e_a = y[:, b:b+T, :ell] - fir(seg, G_a)

        step = c + 0.5 * (np.sum((e_0 @ P_0_inv) * e_0, 2) - np.sum((e_a @ P_a_inv) * e_a, 2))
        cs = cum[:, None] + np.cumsum(step, 1)
        while r < len(record) and record[r] < k0 + T:
            cum_ll_diff[:, r] = cs[:, record[r] - k0]
            r += 1
        cum = cs[:, -1]
        y[:, :b] = y[:, T:T+b]

    return cum_ll_diff





class MCFull:
    def __init__(self, system: SystemGroup, alpha: NDArray, theta: NDArray, n_sim: int, N: int, b: int, step: int):
        self.N_arr = np.arange(0, N, step)
        self.alpha, self.theta, self.N, self.b = alpha, theta, N, b
        all_llr = simulate_window_llr(system, alpha, theta, b, n_sim, N, record=self.N_arr)


        self.system = system
        self.llr = all_llr

    def save(self, filename: str):
        np.save(filename, self, True)

    @staticmethod
    def load(filename: str):
        return np.load(filename, allow_pickle=True).item()


class ReqSamples:
    def __init__(self, error_rates, mc, exact, linear):
        self.err_rates = error_rates
        self.mc = mc
        self.exact = exact
        self.linear = linear

class MissRate:
    def __init__(self, N_arr, mc, exact, linear):
        self.N_arr = N_arr
        self.mc = mc
        self.exact = exact
        self.linear = linear

class MCMiss:
    def __init__(
            self,
            system: SystemGroup,
            alpha: NDArray,
            theta: NDArray,
            n_sim: int,
            N: int,
            b: int,
            step: int=10,
            rng_seed:None|int=None
        ):
        self.N_arr = np.arange(0, N, step)
        self.alpha, self.theta, self.N, self.b = alpha, theta, N, b
        self.n_sim = n_sim
        self.seed = rng_seed


        rng = np.random.default_rng(rng_seed)
        all_llr = simulate_window_llr(system, alpha, theta, b, n_sim, N, rng=rng, record=self.N_arr)

        self.system = system
        slided_system = sliding_window(system, b)
        self.mc_count = np.sum(all_llr < 0, 0)
        self.linear_miss_rate = slided_system.get_miss_rate(alpha, theta, self.N_arr + 1, linearized=True)
        self.exact_miss_rate = slided_system.get_miss_rate(alpha, theta, self.N_arr + 1, linearized=False)

    def get_miss_rate(self):
        return MissRate(self.N_arr, self.mc_count/self.n_sim, self.exact_miss_rate, self.linear_miss_rate)

    def get_required_samples(self, error_rates: NDArray):
        mc_out = []
        linear_out = []
        exact_out = []
        slided_system = sliding_window(self.system, self.b)
        for err_rate in error_rates:
            above = self.mc_count/self.n_sim >= err_rate
            if above[-1]:
                # never reached within the simulated N
                mc_out.append(np.nan)
            elif not above.any():
                mc_out.append(self.N_arr[0]+1)
            else:
                # first N after the last time it was above the target
                idx = len(above) - np.argmax(above[::-1])
                mc_out.append(self.N_arr[idx] + 1)


            exact_out.append(slided_system.get_required_samples(self.alpha, self.theta, err_rate, False))
            linear_out.append(slided_system.get_required_samples(self.alpha, self.theta, err_rate, True))

        return ReqSamples(error_rates, mc_out, exact_out, linear_out)


    def save(self, filename: str):
        np.save(filename, self, True)

    @staticmethod
    def load(filename: str) -> "MCMiss":
        return np.load(filename, allow_pickle=True).item()


class Coefficients:
    def __init__(self):
        self.m1, self.m2 = 1., 1.
        self.l1, self.l2 = 0.5, 0.5
        self.c1, self.c2 = 0.05, 0.05
        self.g = 9.81
        self.K_p_factor = 1


    def generate_system(self):
        m1, m2, l1, l2 = self.m1, self.m2, self.l1, self.l2
        c1, c2, g = self.c1, self.c2, self.g

        g1 = (m1+m2)*g*l1
        g2 = m2*g*l2

        M = np.array([
            [(m1+m2)*l1**2 + 2*m2*l1*l2 + m2*l2**2, m2*l1*l2 + m2*l2**2],
            [m2*l1*l2 + m2*l2**2, m2*l2**2]
        ])
        G = np.array([[g1 + g2, g2], [g2, g2]])
        D = np.diag((c1, c2))
        K_p = np.diag((60, 20)) * self.K_p_factor
        # K_d = np.diag((10, 3))
        K_d = np.zeros((2, 2))
        T = 0.1

        M_inv = np.linalg.inv(M)
        A_c = np.block([
            [np.zeros((2,2)), np.eye(2)],
            [-M_inv @ (K_p - G), -M_inv @ (D + K_d)]
        ])

        C = np.block([[np.eye(2), np.zeros((2, 2))]])
        A = expm(T * A_c)
        Q = np.eye(4) * 0.1 * T
        R = np.eye(2) * 0.01 * T

        return System(A, C, Q, R)

    def generate_delta_system(self):
        new_system = self.generate_system()
        base_system = Coefficients().generate_system()
        return DeltaSystem(new_system.A - base_system.A, new_system.Q - base_system.Q)


def get_characteristic_N(system: SystemGroup):
    N = np.zeros(len(system.system_delta))
    for i in range(len(system.system_delta)):
        N[i] = 4*(system.lamb[i,i] + system.psi[i, i])/np.square(system.lamb[i, i])

    return N


def get_nuisance_impact(system: SystemGroup):
    n = len(system.system_delta)
    eta = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            eta[i,j] = system.lamb[i,j]/system.lamb[i,i]

    return eta

# slide_group = sliding_window(base_group, 10)
# out = base_group.simulate_exact_llr(alpha, theta, 3000, 60000, start=500)
# false_positive = np.mean(out < 0, 0)