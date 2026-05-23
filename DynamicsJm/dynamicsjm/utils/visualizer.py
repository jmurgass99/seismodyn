import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class Visualizer:
    @staticmethod
    def animate_building(t: np.ndarray, displacements: np.ndarray, heights: np.ndarray = None, scale: float = 10.0, interval: int = 20):
        """
        Creates an animation of the building's movement.
        displacements: Matrix (n_steps x n_stories)
        """
        n_steps, n_stories = displacements.shape
        if heights is None:
            heights = np.arange(1, n_stories + 1) * 3.0 # Default 3m per story
            
        fig, ax = plt.subplots(figsize=(6, 8))
        ax.set_xlim(-max(np.abs(displacements).flatten()) * scale * 1.5, max(np.abs(displacements).flatten()) * scale * 1.5)
        ax.set_ylim(0, max(heights) * 1.1)
        ax.grid(True)
        
        line, = ax.plot([], [], 'o-', lw=3, color='blue', markersize=10)
        time_text = ax.text(0.05, 0.95, '', transform=ax.transAxes)
        
        def init():
            line.set_data([], [])
            time_text.set_text('')
            return line, time_text

        def update(frame):
            # Current displacement of each floor
            x = np.concatenate(([0], displacements[frame, :] * scale))
            y = np.concatenate(([0], heights))
            line.set_data(x, y)
            time_text.set_text(f'Time: {t[frame]:.2f} s')
            return line, time_text

        ani = FuncAnimation(fig, update, frames=range(0, n_steps, 5), init_func=init, blit=True, interval=interval)
        return ani

    @staticmethod
    def plot_hysteresis(displacements: np.ndarray, forces: np.ndarray, title: str = "Hysteresis Loop"):
        """
        Plots Force vs Displacement (Hysteresis).
        """
        plt.figure(figsize=(8, 6))
        plt.plot(displacements, forces, color='red', alpha=0.7)
        plt.xlabel("Displacement (m)")
        plt.ylabel("Structural Force (N)")
        plt.title(title)
        plt.grid(True)
        plt.show()
