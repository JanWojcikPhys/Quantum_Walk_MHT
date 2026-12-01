import numpy as np
import plotly.graph_objects as go

class SimpleQuantumWalk:
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4):
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self._build_operators()

    def _build_operators(self):
        theta = self.coin_angle
        self.coin_op = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ], dtype=complex)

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

    def initial_state(self) -> np.ndarray:
        psi = np.zeros(2 * self.d, dtype=complex)
        sigma = 20
        for x in range(self.d):
            psi[2*x] = np.exp(-((x - self.x0) / sigma)**2 /4)
            psi[2*x+1] = 1j*np.exp(-((x - self.x0) / sigma)**2 /4)
        return psi / np.linalg.norm(psi)

    def get_position_probabilities(self, psi: np.ndarray) -> np.ndarray:
        prob_dist = np.zeros(self.d)
        for x in range(self.d):
            prob_dist[x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
        return prob_dist

    def compute_statistics(self, prob_dist: np.ndarray):
        mean_pos = 0.0
        std_dev = 0.0
        for x in range(self.d):
            mean_pos += x * prob_dist[x]

        for x in range(self.d):
            std_dev += ((x-mean_pos) ** 2) * prob_dist[x]
        std_dev = np.sqrt(std_dev)

        return mean_pos, std_dev

    def run_evolution(self, t_max: int = 200):
        psi = self.initial_state()

        times = []
        means = []
        std_devs = []

        for t in range(t_max):
            prob_dist = self.get_position_probabilities(psi)
            mean_pos, std_dev = self.compute_statistics(prob_dist)

            times.append(t)
            means.append(mean_pos)
            std_devs.append(std_dev)

            psi = self.evolution_op @ psi

        return np.array(times), np.array(means), np.array(std_devs)

class ClassicalRandomWalk:
    def __init__(self, d: int, x0: int, num_particles: int = 50000, sigma: float = 0.00001):
        self.d = d
        self.x0 = x0
        self.num_particles = num_particles
        self.sigma = sigma

    def run_evolution(self, t_max: int = 200):
        np.random.seed(42)
        particles = np.zeros(self.num_particles)
        for i in range(self.num_particles):
            particles[i] = np.random.normal(self.x0, self.sigma)
            particles[i] = particles[i] % self.d

        times = []
        means = []
        std_devs = []

        for t in range(t_max):
            mean_pos = np.mean(particles)
            std_dev = np.std(particles)

            times.append(t)
            means.append(mean_pos)
            std_devs.append(std_dev)

            steps = np.random.choice([-1, 1], size=self.num_particles)
            particles = (particles + steps) % self.d

        return np.array(times), np.array(means), np.array(std_devs)

def main():
    d = 400
    x0 = d // 2
    coin_angle = np.pi/4

    walker_sigma10 = SimpleQuantumWalk(d=d, x0=x0, coin_angle=coin_angle)
    walker_sigma_tiny = SimpleQuantumWalk(d=d, x0=x0, coin_angle=coin_angle)
    ss = 10
    classical_walker_sigma10 = ClassicalRandomWalk(d=d, x0=x0, sigma=ss)
    classical_walker_sigma_tiny = ClassicalRandomWalk(d=d, x0=x0, sigma=0.000000001)

    def initial_state_with_sigma(self, sigma):
        psi = np.zeros(2 * self.d, dtype=complex)
        for x in range(self.d):
            psi[2*x] = np.exp(-((x - self.x0) / sigma)**2 / 4)
        return psi / np.linalg.norm(psi)

    walker_sigma10.initial_state = lambda: initial_state_with_sigma(walker_sigma10, ss)
    walker_sigma_tiny.initial_state = lambda: initial_state_with_sigma(walker_sigma_tiny, 0.000000001)

    tmax = 1000
    times_q10, means_q10, std_devs_q10 = walker_sigma10.run_evolution(t_max=tmax)
    times_qtiny, means_qtiny, std_devs_qtiny = walker_sigma_tiny.run_evolution(t_max=tmax)
    times_c10, means_c10, std_devs_c10 = classical_walker_sigma10.run_evolution(t_max=tmax)
    times_ctiny, means_ctiny, std_devs_ctiny = classical_walker_sigma_tiny.run_evolution(t_max=tmax)

    # Calculate MSD (Mean Squared Displacement)
    msd_q10 = std_devs_q10**2
    msd_c10 = std_devs_c10**2
    msd_qtiny = std_devs_qtiny**2
    msd_ctiny = std_devs_ctiny**2

    # Sample every 3rd point for better visibility
    marker_indices_q10 = list(range(0, len(times_q10), 3))
    marker_indices_c10 = list(range(0, len(times_c10), 3))
    marker_indices_qtiny = list(range(0, len(times_qtiny), 3))
    marker_indices_ctiny = list(range(0, len(times_ctiny), 3))

    fig = go.Figure()

    # Quantum σ=10 (diamonds)
    fig.add_trace(go.Scatter(
        x=times_q10[marker_indices_q10], y=msd_q10[marker_indices_q10],
        mode='markers',
        name='Quantum Walk (σ=10)',
        marker=dict(size=10, color='red', symbol='diamond', line=dict(width=1, color='darkred'))
    ))

    # Classical σ=10 (triangles)
    fig.add_trace(go.Scatter(
        x=times_c10[marker_indices_c10], y=msd_c10[marker_indices_c10],
        mode='markers',
        name='Classical Walk (σ=10)',
        marker=dict(size=10, color='blue', symbol='0', line=dict(width=1, color='darkblue'))
    ))

    # Quantum σ=10⁻⁹ (stars)
    fig.add_trace(go.Scatter(
        x=times_qtiny[marker_indices_qtiny], y=msd_qtiny[marker_indices_qtiny],
        mode='markers',
        name='Quantum Walk (σ=10⁻⁹)',
        marker=dict(size=12, color='red', symbol='star', line=dict(width=1, color='darkred'))
    ))

    # Classical σ=10⁻⁹ (crosses)
    fig.add_trace(go.Scatter(
        x=times_ctiny[marker_indices_ctiny], y=msd_ctiny[marker_indices_ctiny],
        mode='markers',
        name='Classical Walk (σ=10⁻⁹)',
        marker=dict(size=10, color='blue', symbol='x', line=dict(width=2, color='darkblue'))
    ))

    fig.update_layout(
        xaxis_title='Time t',
        yaxis_title='MSD',
        xaxis_range=[0, 1001],
        yaxis_range=[0, 250],
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            xanchor='left',
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='black',
            borderwidth=1
        ),
        xaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='black',
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        ),
        yaxis=dict(
            showline=True,
            linewidth=2,
            linecolor='black',
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        ),
        width=800,
        height=800,
        template='plotly_white'
    )

    fig.write_image('msd_plot.svg')

if __name__ == "__main__":
    main()
