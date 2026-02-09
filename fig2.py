import numpy as np
import plotly.graph_objects as go
import sys
import os

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../..'))

from quantum_walk import QuantumWalk
from classical_walk import ClassicalWalk


def compute_quantum_distribution(d: int, x0: int, steps: int) -> np.ndarray:
    qwalk = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4, absorbing_sites=[])
    psi = qwalk.initial_state(coin_state=[1/np.sqrt(2), 1j/np.sqrt(2)])

    for _ in range(steps):
        psi = qwalk.evolution_op @ psi

    prob_dist = np.zeros(d)
    for x in range(d):
        prob_dist[x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2

    return prob_dist


def compute_classical_distribution(d: int, x0: int, steps: int, num_trials: int = 10000) -> np.ndarray:
    np.random.seed(42)
    positions = np.zeros(num_trials, dtype=int)

    for trial in range(num_trials):
        position = x0
        for _ in range(steps):
            step = np.random.choice([-1, 1])
            position = (position + step) % d
        positions[trial] = position

    prob_dist = np.zeros(d)
    for x in range(d):
        prob_dist[x] = np.sum(positions == x) / num_trials

    return prob_dist


def create_comparison_plot(d: int = 51, x0: int = 25, steps: int = 20):
    quantum_prob = compute_quantum_distribution(d, x0, steps)
    classical_prob = compute_classical_distribution(d, x0, steps)
    x_values = np.arange(d) - (d // 2)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_values,
        y=classical_prob,
        name='Classical',
        marker=dict(
            color='rgba(100, 149, 237, 0.7)',  # Cornflower blue
            line=dict(color='rgba(100, 149, 237, 1.0)', width=1)
        ),
        width=0.8
    ))
    fig.add_trace(go.Bar(
        x=x_values,
        y=quantum_prob,
        name='Quantum',
        marker=dict(
            color='rgba(220, 20, 60, 0.7)',  # Crimson
            line=dict(color='rgba(220, 20, 60, 1.0)', width=1)
        ),
        width=0.6
    ))
    fig.update_layout(
        title=dict(
            text=f'Probability Distribution After {steps} Steps',
            font=dict(size=20)
        ),
        xaxis=dict(
            title=dict(text='Position', font=dict(size=16)),
            tickfont=dict(size=12),
            range=[-26, 26]
        ),
        yaxis=dict(
            title=dict(text='Probability', font=dict(size=16)),
            tickfont=dict(size=12)
        ),
        barmode='overlay',
        bargap=0.1,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='black',
            borderwidth=1,
            font=dict(size=14)
        ),
        template='plotly_white',
        width=600,
        height=600
    )
    output_path = os.path.join(os.path.dirname(__file__), 'probability_distribution.svg')
    fig.write_image(output_path)

    return fig


if __name__ == "__main__":
    fig = create_comparison_plot(d=51, x0=25, steps=20)
