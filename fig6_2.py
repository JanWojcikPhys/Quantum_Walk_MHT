import numpy as np
import json
import os

class KrausQuantumWalk:
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4):
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self.absorbing_sites = [0]
        self._build_operators()

    def _build_operators(self):
        theta = self.coin_angle
        self.coin_op = np.array([[np.cos(theta), np.sin(theta)],
                                [-np.sin(theta), np.cos(theta)]], dtype=complex)
        d = self.d
        U = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            idx = 2*x
            U[idx:idx+2, idx:idx+2] = self.coin_op
        S = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            x_next = (x + 1) % d
            x_prev = (x - 1) % d
            S[2*x_next, 2*x] = 1
            S[2*x_prev + 1, 2*x + 1] = 1
        self.evolution_op = S @ U

    def get_bit_flip_kraus(self, p: float):
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]])
        return [K0, K1]

    def initial_density_matrix(self) -> np.ndarray:
        coin_state = np.array([1, 0], dtype=complex)
        psi = np.zeros(2 * self.d, dtype=complex)
        psi[2*self.x0] = coin_state[0]
        psi[2*self.x0 + 1] = coin_state[1]
        psi = psi / np.linalg.norm(psi)
        return np.outer(psi, psi.conj())

    def apply_bit_flip_channel(self, rho: np.ndarray, p: float) -> np.ndarray:
        kraus_ops_coin = self.get_bit_flip_kraus(p)
        full_kraus_ops = []
        for K_coin in kraus_ops_coin:
            K_full = np.zeros((2*self.d, 2*self.d), dtype=complex)
            for x in range(self.d):
                idx = 2*x
                K_full[idx:idx+2, idx:idx+2] = K_coin
            full_kraus_ops.append(K_full)
        result = np.zeros_like(rho)
        for K in full_kraus_ops:
            result += K @ rho @ K.conj().T
        return result

    def run_single_walk(self, reset_prob: float, noise_prob: float, max_steps: int = 1000) -> float:
        rho = self.initial_density_matrix()
        prob_traces = []

        for t in range(max_steps):
            for site in self.absorbing_sites:
                idx = 2*site
                rho[idx:idx+2, :] = 0
                rho[:, idx:idx+2] = 0

            current_trace = np.real(np.trace(rho))
            prob_traces.append(current_trace)

            if current_trace < 1e-12:
                break

            current_norm = current_trace
            if np.random.random() < reset_prob:
                rho_reset = self.initial_density_matrix()
                rho = rho_reset * current_norm
            else:
                rho = self.evolution_op @ rho @ self.evolution_op.conj().T

            rho = self.apply_bit_flip_channel(rho, noise_prob)

        mht = 0.0
        for i in range(len(prob_traces) - 1):
            diff = abs(prob_traces[i] - prob_traces[i+1])
            mht += diff * (i + 1)
        mht += prob_traces[-1] * len(prob_traces)
        return mht

    def compute_mht(self, reset_prob: float, noise_prob: float, num_trials: int = 1000, max_steps: int = 1000) -> float:
        mht_values = []
        for trial in range(num_trials):
            if trial % 50 == 0:
                print(f"  Trial {trial}/{num_trials}")
            mht = self.run_single_walk(reset_prob, noise_prob, max_steps)
            mht_values.append(mht)
        mht_mean = np.mean(mht_values)
        mht_std = np.std(mht_values)
        print(f"  MHT = {mht_mean:.2f} ± {mht_std:.2f}")
        return mht_mean

if __name__ == "__main__":
    d = 10
    x0 = d // 2
    qwalk = KrausQuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)

    reset_probs = np.linspace(0, 0.15, 100)
    noise_probs = [0.0]
    num_trials = 1000

    results = {}

    for q in noise_probs:
        mht_values = []
        for r in reset_probs:
            print(f"Reset prob r = {r:.3f}")
            mht = qwalk.compute_mht(r, q, num_trials)
            mht_values.append(mht)
        results[f'q_{q:.1f}'] = {
            'reset_probs': reset_probs.tolist(),
            'mht_values': mht_values,
            'noise_prob': q
        }

    os.makedirs('article/figure/fig3', exist_ok=True)
    with open('article/figure/fig3/results.json', 'w') as f:
        json.dump(results, f, indent=2)
