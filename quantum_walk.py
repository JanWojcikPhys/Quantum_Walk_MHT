import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from scipy.linalg import expm


class QuantumWalk:
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4, 
                 absorbing_sites: List[int] = None):
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self.absorbing_sites = absorbing_sites if absorbing_sites else [0]
        self.state_dim = 2 * d
        self._build_operators()
        
    def _build_operators(self):
        theta = self.coin_angle
        self.coin_op = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ], dtype=complex)
        self._build_evolution_operator()
        
    def _build_evolution_operator(self):
        d = self.d
        U = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            idx = 2*x
            U[idx:idx+2, idx:idx+2] = self.coin_op
        S = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            x_next = (x + 1) % d
            S[2*x_next, 2*x] = 1
            x_prev = (x - 1) % d
            S[2*x_prev + 1, 2*x + 1] = 1
        self.evolution_op = S @ U
        
    def initial_state(self, position: Optional[int] = None, 
                     coin_state: Optional[np.ndarray] = None) -> np.ndarray:
        if position is None:
            position = self.x0
        if coin_state is None:
            coin_state = np.array([1, 0], dtype=complex)
        state = np.zeros(2 * self.d, dtype=complex)
        state[2*position] = coin_state[0]
        state[2*position + 1] = coin_state[1]
        return state / np.linalg.norm(state)
    
    def evolution_with_absorption(self, psi: np.ndarray, t_max: int) -> np.ndarray:
        data = np.zeros((t_max, self.d))
        for t in range(t_max):
            for site in self.absorbing_sites:
                psi[2*site] = 0
                psi[2*site + 1] = 0
            for x in range(self.d):
                data[t, x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
            psi = self.evolution_op @ psi
        return data
    
    def evolution_with_reset(self, reset_prob: float, t_max: int) -> np.ndarray:
        psi = self.initial_state()
        psi_reset = psi.copy()
        reset_norm = np.linalg.norm(psi_reset)
        data = np.zeros((t_max, self.d))
        for t in range(t_max):
            for site in self.absorbing_sites:
                psi[2*site] = 0
                psi[2*site + 1] = 0
            for x in range(self.d):
                data[t, x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
            if np.random.random() < reset_prob:
                current_norm = np.linalg.norm(psi)
                psi = psi_reset * (current_norm / reset_norm)
            else:
                psi = self.evolution_op @ psi
        return data
    
    def compute_mht_from_absorption(self, data: np.ndarray) -> float:
        t_max = len(data)
        absorbed_prob = np.zeros(t_max)
        for t in range(t_max - 1):
            total_t = np.sum(data[t, :])
            total_t1 = np.sum(data[t+1, :])
            absorbed_prob[t+1] = total_t - total_t1
        absorbed_prob[0] = 1.0 - np.sum(data[0, :])
        mht = 0
        for t in range(1, t_max):
            mht += t * absorbed_prob[t]
        remaining = np.sum(data[-1, :])
        if remaining > 1e-10:
            mht += t_max * remaining
        return mht
    
    def run_single_walk_with_reset(self, reset_prob: float, t_max: int = 5000) -> float:
        data = self.evolution_with_reset(reset_prob, t_max)
        temp = 0
        for i in range(t_max - 1):
            diff = abs(np.sum(data[i, :]) - np.sum(data[i+1, :]))
            temp += diff * (i + 1)
        return temp
    
    def compute_mht_curve(self, reset_probs: np.ndarray, 
                         num_trials: int = 1000, t_max: int = 5000) -> np.ndarray:
        np.random.seed(51)
        mht_values = []
        for r in reset_probs:
            temp_sum = 0
            for trial in range(num_trials):
                data = self.evolution_with_reset(r, t_max)
                for i in range(t_max - 1):
                    diff = abs(np.sum(data[i, :]) - np.sum(data[i+1, :]))
                    temp_sum += diff * (i + 1)
            mht = temp_sum / num_trials
            mht_values.append(mht)
        return np.array(mht_values)
    



if __name__ == "__main__":
    d = 4
    x0 = 1
    qwalker = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)
    reset_probs = np.linspace(0, 0.1, 2)
    mht_values = qwalker.compute_mht_curve(reset_probs, num_trials=1, t_max=1000)
    qwalker.plot_mht_curve(reset_probs, mht_values,
                          title=f"Quantum Walk MHT (d={d}, x0={x0})")
    np.savez('quantum_mht_corrected.npz',
             reset_probs=reset_probs,
             mht_values=mht_values,
             d=d, x0=x0)