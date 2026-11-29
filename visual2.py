
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

PLAYER_COLOURS = ["royalblue", "crimson", "forestgreen", "darkorange"]


class QuoridorVisualizer:
    def __init__(self, board_size=9):
        self.board_size = board_size

        # Create the figure only once
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.fig.show()

        plt.ion()

    def update(self, state):
        ax = self.ax
        ax.clear()

        board_size = self.board_size

        # Draw grid
        ax.set_xlim(-0.5, board_size - 0.5)
        ax.set_ylim(-0.5, board_size - 0.5)
        ax.set_xticks(range(board_size))
        ax.set_yticks(range(board_size))
        ax.set_facecolor("#f5f0e6")
        for x in range(board_size):
            for y in range(board_size):
                colour = "#eee5d5" if (x + y) % 2 == 0 else "#faf7f0"

                ax.add_patch(
                    Rectangle(
                        (x - 0.5, y - 0.5),
                        1, 1,
                        facecolor=colour,
                        edgecolor="none",
                        zorder=0
                    )
                )

        ax.grid(True, linewidth=1.5, color="lightgrey")

        # Draw horizontal walls
        for x, y in state["horiz_walls"]:
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y + 0.35),
                    2, 0.3,
                    color="black"
                )
            )

        # Draw vertical walls
        for x, y in state["vert_walls"]:
            ax.add_patch(
                Rectangle(
                    (x + 0.35, y - 0.5),
                    0.3, 2,
                    color="black"
                )
            )

        # Draw players
        for player, (x, y) in enumerate(state["positions"]):
            ax.add_patch(
                Circle(
                    (x, y),
                    radius=0.3,
                    color=PLAYER_COLOURS[player],
                    label=f"Player {player}"
                )
            )

        # Display game information
        info = " | ".join(
            f"P{i}: {walls} walls"
            for i, walls in enumerate(state["walls_remaining"])
        )

        ax.set_title(
            f"Quoridor - Player {state['turn']}'s turn\n{info}"
        )

        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

        self.fig.tight_layout()

        # Refresh the existing window
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def close(self):
        plt.close(self.fig)
