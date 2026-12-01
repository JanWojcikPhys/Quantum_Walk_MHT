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

    def initial_state_with_sigma(self, sigma: float) -> np.ndarray:
        psi = np.zeros(2 * self.d, dtype=complex)
        for x in range(self.d):
            psi[2*x] = np.exp(-((x - self.x0) / sigma)**2 / 4)
        return psi / np.linalg.norm(psi)

    def get_position_probabilities(self, psi: np.ndarray) -> np.ndarray:
        prob_dist = np.zeros(self.d)
        for x in range(self.d):
            prob_dist[x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
        return prob_dist

    def run_evolution(self, sigma: float, t_max: int = 100):
        psi = self.initial_state_with_sigma(sigma)
        prob_evolution = []

        for t in range(t_max):
            prob_dist = self.get_position_probabilities(psi)
            prob_evolution.append(prob_dist.copy())
            psi = self.evolution_op @ psi

        return np.array(prob_evolution)


def create_heatmaps(d=400, t_max=100):
    x0 = d // 2
    coin_angle = np.pi / 4

    walker = SimpleQuantumWalk(d=d, x0=x0, coin_angle=coin_angle)

    prob_evolution_sigma10 = walker.run_evolution(sigma=10, t_max=t_max)
    prob_evolution_sigma_tiny = walker.run_evolution(sigma=1e-9, t_max=t_max)

    center = x0
    pos_start = center - 75
    pos_end = center + 75 + 1

    heatmap_sigma10 = prob_evolution_sigma10[:, pos_start:pos_end]
    heatmap_sigma_tiny = prob_evolution_sigma_tiny[:, pos_start:pos_end]

    threshold = 1e-5

    colorscale_red = [
        [0.0, 'rgb(128, 128, 128)'],
        [threshold, 'rgb(128, 128, 128)'],
        [0.3, 'rgb(255, 255, 180)'],
        [0.5, 'rgb(255, 200, 100)'],
        [0.7, 'rgb(255, 100, 50)'],
        [0.85, 'rgb(220, 50, 30)'],
        [1.0, 'rgb(139, 0, 0)']
    ]

    colorscale_blue = [
        [0.0, 'rgb(128, 128, 128)'],
        [threshold, 'rgb(128, 128, 128)'],
        [0.3, 'rgb(180, 220, 255)'],
        [0.5, 'rgb(100, 180, 255)'],
        [0.7, 'rgb(50, 120, 220)'],
        [0.85, 'rgb(0, 0, 139)'],
        [1.0, 'rgb(0, 0, 139)']
    ]

    fig = go.Figure()

    position_labels = np.arange(-75, 76)

    fig.add_trace(go.Heatmap(
        z=heatmap_sigma10,
        x=position_labels,
        y=np.arange(t_max),
        colorscale=colorscale_red,
        name='σ=10',
        colorbar=dict(
            title='Probability<br>(σ=10)',
            x=1.15,
            len=0.45,
            y=0.75
        ),
        zmin=0,
        zmax=np.max(heatmap_sigma10)
    ))

    fig2 = go.Figure()
    fig2.add_trace(go.Heatmap(
        z=heatmap_sigma_tiny,
        x=position_labels,
        y=np.arange(t_max),
        colorscale=colorscale_blue,
        name='σ=10⁻⁹',
        colorbar=dict(
            title='Probability<br>(σ=10⁻⁹)',
            x=1.15,
            len=0.45,
            y=0.25
        ),
        zmin=0,
        zmax=np.max(heatmap_sigma_tiny)
    ))

    fig.update_layout(
        xaxis_title='Position (x)',
        yaxis_title='Time t',
        width=900,
        height=800,
        font=dict(size=14)
    )

    fig2.update_layout(
        xaxis_title='Position (x)',
        yaxis_title='Time t',
        width=900,
        height=800,
        font=dict(size=14)
    )

    fig.write_image("heatmap_sigma10_red.svg")
    fig2.write_image("heatmap_sigma1e-9_blue.svg")
    fig.write_html("heatmap_sigma10_red.html")
    fig2.write_html("heatmap_sigma1e-9_blue.html")


if __name__ == "__main__":
    create_heatmaps(d=400, t_max=100)
