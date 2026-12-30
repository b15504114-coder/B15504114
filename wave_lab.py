"""Interactive demonstrations of superposition, beats, and 3D interference."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import RadioButtons, Slider


def wave(distance, time, frequency, speed=2.0, phase=0.0):
    """Return the displacement of a unit-amplitude traveling wave."""
    return np.cos(2 * np.pi * frequency * (time - distance / speed) + phase)


def point_source_field(x_grid, y_grid, time, sources):
    """Superpose unit-amplitude waves from (x, y, phase) sources."""
    field = np.zeros_like(x_grid, dtype=float)
    for source_x, source_y, source_phase in sources:
        distance = np.hypot(x_grid - source_x, y_grid - source_y)
        field += wave(distance, time, 1.0, phase=source_phase)
    return field


def build_lab(initial_mode="Superposition"):
    figure = plt.figure(figsize=(11, 7))
    line_axes = figure.add_axes([0.10, 0.33, 0.76, 0.59])
    surface_axes = figure.add_axes([0.08, 0.31, 0.62, 0.66], projection="3d")
    source_axes = figure.add_axes([0.74, 0.49, 0.22, 0.34])
    sources = [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    selected_source = 0
    dragged_source = None
    modes = ("Superposition", "Beats", "3D interference")
    mode = RadioButtons(figure.add_axes([0.73, 0.065, 0.24, 0.15]), modes, active=modes.index(initial_mode))

    time = Slider(figure.add_axes([0.20, 0.22, 0.46, 0.027]), "Time (s)", 0, 2, valinit=0)
    phase = Slider(figure.add_axes([0.20, 0.17, 0.46, 0.027]), "Phase (rad)", -np.pi, np.pi, valinit=0)
    difference = Slider(figure.add_axes([0.20, 0.12, 0.46, 0.027]), "Frequency gap (Hz)", 0, 2, valinit=0.5)
    source_phase = Slider(figure.add_axes([0.20, 0.07, 0.46, 0.027]), "Source phase (rad)", -np.pi, np.pi, valinit=0)
    position = np.linspace(0, 8, 800)
    beat_time = np.linspace(0, 8, 1200)
    grid = np.linspace(-5, 5, 65)
    x_grid, y_grid = np.meshgrid(grid, grid)

    def redraw(_=None):
        selected = mode.value_selected
        show_surface = selected == "3D interference"
        line_axes.set_visible(not show_surface)
        surface_axes.set_visible(show_surface)
        source_axes.set_visible(show_surface)
        for slider, visible in (
            (time, selected != "Beats"),
            (phase, selected == "Superposition"),
            (difference, selected == "Beats"),
            (source_phase, show_surface and selected_source is not None),
        ):
            slider.ax.set_visible(visible)
            slider.set_active(visible)

        if show_surface:
            surface_axes.clear()
            field = point_source_field(x_grid, y_grid, time.val, sources)
            limit = max(1, len(sources))
            surface_axes.plot_surface(x_grid, y_grid, field, cmap="coolwarm", vmin=-limit, vmax=limit)
            surface_axes.set(
                title=f"Interference | {len(sources)} sources", xlabel="x (m)", ylabel="y (m)",
                zlabel="Displacement", zlim=(-limit, limit)
            )
            source_axes.clear()
            for index, (x, y, _) in enumerate(sources):
                color = "#c2410c" if index == selected_source else "#2563eb"
                source_axes.scatter(x, y, color=color)
                source_axes.annotate(str(index + 1), (x, y), xytext=(4, 4), textcoords="offset points")
            source_axes.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal", xlabel="x (m)", ylabel="y (m)")
            source_axes.set_title("Click to add · Drag to move\nRight-click to delete", fontsize=9)
            source_axes.grid(alpha=0.25)
        else:
            line_axes.clear()
            if selected == "Beats":
                first = wave(0, beat_time, 4.0)
                second = wave(0, beat_time, 4.0 + difference.val)
                envelope = 2 * np.abs(np.cos(np.pi * difference.val * beat_time))
                line_axes.plot(beat_time, first + second, color="#2563eb", label="Sum")
                line_axes.plot(beat_time, envelope, "--", color="#c2410c", label="Envelope")
                line_axes.plot(beat_time, -envelope, "--", color="#c2410c")
                title = f"Beats | Frequency gap = {difference.val:.2f} Hz"
                if difference.val == 0:
                    title = "Equal frequencies | Constant amplitude"
                line_axes.set(title=title, xlabel="Time (s)")
            else:
                first = wave(position, time.val, 1.0)
                second = wave(position, time.val, 1.0, phase=phase.val)
                line_axes.plot(position, first, "--", label="Wave 1")
                line_axes.plot(position, second, ":", label="Wave 2")
                line_axes.plot(position, first + second, linewidth=2.3, label="Sum")
                line_axes.set(title="Superposition of traveling waves", xlabel="Position (m)")
            line_axes.set(ylabel="Displacement", ylim=(-2.2, 2.2), xlim=(0, 8))
            line_axes.grid(alpha=0.25)
            line_axes.legend(loc="upper right")
        figure.canvas.draw_idle()

    def select_source(index):
        nonlocal selected_source
        selected_source = index
        if index is not None:
            source_phase.eventson = False
            source_phase.set_val(sources[index][2])
            source_phase.eventson = True
        redraw()

    def on_press(event):
        nonlocal dragged_source
        if mode.value_selected != "3D interference" or event.inaxes != source_axes:
            return
        # Hit-test in screen pixels so zoom and window size do not affect selection.
        nearby = None
        if sources:
            pixels = source_axes.transData.transform([(x, y) for x, y, _ in sources])
            distances = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
            closest = int(np.argmin(distances))
            if distances[closest] <= 10:
                nearby = closest
        if event.button == 3 and nearby is not None:
            sources.pop(nearby)
            dragged_source = None
            select_source(min(nearby, len(sources) - 1) if sources else None)
        if event.button == 1:
            if nearby is None:
                sources.append((event.xdata, event.ydata, 0.0))
                select_source(len(sources) - 1)
            else:
                dragged_source = nearby
                select_source(nearby)

    def on_release(event):
        nonlocal dragged_source
        index, dragged_source = dragged_source, None
        if index is not None and event.inaxes == source_axes and event.button == 1:
            _, _, angle = sources[index]
            sources[index] = (event.xdata, event.ydata, angle)
            redraw()

    def change_source_phase(angle):
        if selected_source is not None:
            x, y, _ = sources[selected_source]
            sources[selected_source] = (x, y, angle)
            redraw()

    for slider in (time, phase, difference):
        slider.on_changed(redraw)
    source_phase.on_changed(change_source_phase)
    mode.on_clicked(redraw)
    figure.canvas.mpl_connect("button_press_event", on_press)
    figure.canvas.mpl_connect("button_release_event", on_release)
    redraw()
    # Keep widgets alive after build_lab returns.
    return figure, (mode, time, phase, difference, source_phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["superposition", "beats", "3d"], default="superposition")
    parser.add_argument("--save", type=Path, help="Save the initial plot to a file.")
    options = parser.parse_args()
    labels = {"superposition": "Superposition", "beats": "Beats", "3d": "3D interference"}
    figure, widgets = build_lab(labels[options.mode])
    if options.save:
        figure.savefig(options.save, dpi=160)
        plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
