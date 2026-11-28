"""Vector diagrams of the Transformer backbones and word-tagging pipeline."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
INK = "#24343d"
BLUE = "#41698a"
BLUE_FILL = "#eaf2f8"
ORANGE = "#ba763f"
ORANGE_FILL = "#fff3e9"
GREY = "#748797"
PALE = "#f5f7f9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "text.color": INK,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def box(ax, x, y, width, height, label, *, color=BLUE, fill=BLUE_FILL, size=12,
        linestyle="solid"):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.035,rounding_size=0.045",
        linewidth=0.95, edgecolor=color, facecolor=fill,
        linestyle=linestyle, zorder=3,
    )
    ax.add_patch(patch)
    text = ax.text(
        x + width / 2, y + height / 2, label,
        ha="center", va="center", fontsize=size, linespacing=1.15, zorder=4,
    )
    ax._node_labels.append((patch, text))


def arrow(ax, start, end, *, color=GREY, linestyle="solid"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10,
        linewidth=0.95, color=color, linestyle=linestyle,
        shrinkA=1.5, shrinkB=1.5, zorder=2,
    ))


def residual(ax, start, side_x, end):
    """A bypass branches BEFORE the normalized sublayer and joins its sum."""
    ax.plot(
        [start[0], side_x, side_x], [start[1], start[1], end[1]],
        color=GREY, linewidth=0.95, zorder=2,
    )
    arrow(ax, (side_x, end[1]), end)
    ax.plot(*start, marker="o", markersize=2.6, color=GREY, zorder=5)


def stack(ax, decoder):
    x, width, center = 0.3, 4.25, 2.425
    label = "Token byte-level BPE" if decoder else "Token WordPiece (cased)"
    box(ax, x, 7.12, width, 0.5, label, color=GREY, fill=PALE)
    if decoder:
        embedding = "Embedding di token\n+ posizioni apprese"
    else:
        embedding = "Embedding di token\n+ posizione + segmento\nLayerNorm iniziale"
    box(ax, x, 5.83, width, 0.95, embedding, size=11.9)
    arrow(ax, (center, 7.12), (center, 6.78))
    name = "decoder" if decoder else "encoder"
    for number, y in ((1, 4.82), (2, 3.82), (12, 2.32)):
        box(ax, x, y, width, 0.56, f"Blocco {name} {number}")
    arrow(ax, (center, 5.83), (center, 5.38))
    arrow(ax, (center, 4.82), (center, 4.38))
    arrow(ax, (center, 3.82), (center, 3.55))
    ax.text(center, 3.30, r"$\vdots$", ha="center", va="center", fontsize=23)
    arrow(ax, (center, 3.02), (center, 2.88))
    if decoder:
        box(ax, x, 1.42, width, 0.43, "LayerNorm finale", color=GREY, fill=PALE)
        arrow(ax, (center, 2.32), (center, 1.85))
        box(ax, x, 0.35, width, 0.65, "Un vettore contestuale per token\n768 componenti", size=11.6)
        arrow(ax, (center, 1.42), (center, 1.0))
    else:
        box(ax, x, 0.35, width, 0.65, "Un vettore contestuale per token\n768 componenti", size=11.6)
        arrow(ax, (center, 2.32), (center, 1.0))
    # This line denotes an expanded inset, not an additional computation path.
    ax.plot([x + width + 0.04, 6.12], [5.1, 5.1],
            color=GREY, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(5.32, 5.29, "dettaglio", ha="center", va="bottom", fontsize=10, color=GREY)


def detail(ax, decoder):
    frame = FancyBboxPatch(
        (6.12, 0.62), 5.48, 6.92,
        boxstyle="round,pad=0.035,rounding_size=0.045",
        linewidth=0.7, edgecolor="#b7c4cf", facecolor="#fcfdfe", zorder=0,
    )
    ax.add_patch(frame)
    x, width, center = 7.1, 3.25, 8.725
    ax.text(center, 7.15, "ingresso del blocco", ha="center", fontsize=10.5, color=GREY)
    if decoder:
        nodes = [
            (6.12, 0.43, "LayerNorm", GREY, PALE),
            (5.22, 0.62, "Self-attention causale\n12 teste", BLUE, BLUE_FILL),
            (4.38, 0.43, "Somma residua", GREY, PALE),
            (3.54, 0.43, "LayerNorm", GREY, PALE),
            (2.61, 0.62, "Feed-forward + GELU\n768 → 3.072 → 768", ORANGE, ORANGE_FILL),
            (1.76, 0.43, "Somma residua", GREY, PALE),
        ]
    else:
        nodes = [
            (5.83, 0.75, "Self-attention bidirezionale\n12 teste", BLUE, BLUE_FILL),
            (4.63, 0.70, "Somma residua\n+ LayerNorm", GREY, PALE),
            (3.43, 0.75, "Feed-forward + GELU\n768 → 3.072 → 768", ORANGE, ORANGE_FILL),
            (2.23, 0.70, "Somma residua\n+ LayerNorm", GREY, PALE),
        ]
    prior = 6.94
    for y, height, label, color, fill in nodes:
        box(ax, x, y, width, height, label, color=color, fill=fill, size=11.6)
        arrow(ax, (center, prior), (center, y + height))
        prior = y
    out_y = 1.14
    arrow(ax, (center, prior), (center, out_y + 0.16))
    ax.text(center, out_y - 0.02, "uscita del blocco", ha="center", fontsize=10.5, color=GREY)
    if decoder:
        residual(ax, (center, 6.88), 6.52, (x, 4.595))
        residual(ax, (center, 4.18), 10.94, (x + width, 1.975))
    else:
        residual(ax, (center, 6.88), 6.52, (x, 4.98))
        residual(ax, (center, 4.43), 10.94, (x + width, 2.58))


def diagram(output, model):
    decoder = model == "geppetto"
    names = {"bert": "BERT", "electra": "ELECTRA", "geppetto": "GePpeTto"}
    # A fixed canvas and common coordinates preserve exactly the same scale.
    fig, ax = plt.subplots(figsize=(8.5, 5.1))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.015, top=0.985)
    ax.set_xlim(0, 12)
    ax.set_ylim(0.05, 8.05)
    ax.axis("off")
    ax._node_labels = []
    title = ("Flusso del decoder " if decoder else "Flusso dell'encoder ") + names[model]
    ax.text(2.425, 7.91, title,
            ha="center", fontsize=12.7, fontweight="bold")
    ax.text(8.725, 7.91, "Struttura di ciascun blocco",
            ha="center", fontsize=12.7, fontweight="bold")
    stack(ax, decoder)
    detail(ax, decoder)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, label in ax._node_labels:
        outer, inner = patch.get_window_extent(renderer), label.get_window_extent(renderer)
        if (inner.x0 < outer.x0 + 2 or inner.x1 > outer.x1 - 2
                or inner.y0 < outer.y0 + 2 or inner.y1 > outer.y1 - 2):
            raise ValueError(f"Label does not fit: {label.get_text()}")
    name = f"{model}_{'decoder' if decoder else 'encoder'}_structure"
    target = output / f"{name}.pdf"
    fig.savefig(target,
                metadata={"Title": name.replace("_", " "), "Creator": "plot_architectures.py"})
    plt.close(fig)
    print(target)


def task_schema(output):
    """Three experimental conditions, each applied to the three model backbones."""
    fig, ax = plt.subplots(figsize=(7.4, 2.65))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.025, top=0.975)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax._node_labels = []
    conditions = (
        ("UPOS", "Testo originale", False),
        ("UPOS (solo minuscole)", "Testo in minuscolo", False),
        ("UPOS + FEATS", "Testo originale", True),
    )
    for index, (name, text_input, joint) in enumerate(conditions):
        x, width = 0.15 + 4 * index, 3.7
        center = x + width / 2
        ax.text(center, 6.22, name, ha="center", va="center",
                fontsize=12.3, fontweight="bold")
        box(ax, x, 5.18, width, 0.62, text_input, color=GREY, fill=PALE, size=10.7)
        box(ax, x, 3.67, width, 1.02,
            "BERT / ELECTRA / GePpeTto\npesi tutti addestrabili", size=10.7)
        box(ax, x, 2.55, width, 0.66, "Allineamento subword/token",
            color=ORANGE, fill=ORANGE_FILL, size=10.7)
        arrow(ax, (center, 5.18), (center, 4.69))
        arrow(ax, (center, 3.67), (center, 3.21))

        head_width = 1.75
        if not joint:
            box(ax, center - head_width / 2, 0.22, head_width, 1.45,
                "UPOS\n1 testa lineare\n17 categorie", size=9.7)
            arrow(ax, (center, 2.55), (center, 1.67))
            continue

        left_center, right_center = x + head_width / 2, x + width - head_width / 2
        box(ax, x, 0.22, head_width, 1.45,
            "UPOS\n1 testa lineare\n17 categorie", size=9.7)
        box(ax, x + width - head_width, 0.22, head_width, 1.45,
            "FEATS\n14 teste lineari",
            color=ORANGE, fill=ORANGE_FILL, size=9.7)

        # Both heads receive the same pooled word representation.
        fork_y = 2.17
        ax.plot([center, center], [2.55, fork_y], color=GREY, linewidth=0.95)
        ax.plot([center, left_center], [fork_y, fork_y], color=GREY, linewidth=0.95)
        ax.plot([center, right_center], [fork_y, fork_y],
                color=ORANGE, linewidth=0.95)
        ax.plot(center, fork_y, marker="o", markersize=2.6, color=GREY)
        arrow(ax, (left_center, fork_y), (left_center, 1.67))
        arrow(ax, (right_center, fork_y), (right_center, 1.67),
              color=ORANGE)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, label in ax._node_labels:
        outer, inner = patch.get_window_extent(renderer), label.get_window_extent(renderer)
        if (inner.x0 < outer.x0 + 2 or inner.x1 > outer.x1 - 2
                or inner.y0 < outer.y0 + 2 or inner.y1 > outer.y1 - 2):
            raise ValueError(f"Label does not fit: {label.get_text()}")
    target = output / "model_architectures.pdf"
    fig.savefig(target, metadata={
        "Title": "Condizioni di addestramento UPOS, minuscolo e UPOS + FEATS",
        "Creator": "plot_architectures.py",
    })
    plt.close(fig)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/report/figures")
    parser.add_argument("--task-schema", action="store_true",
                        help="Generate only the compact UPOS/FEATS pipeline diagram")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.task_schema:
        task_schema(args.out)
        return
    for model in ("bert", "electra", "geppetto"):
        diagram(args.out, model)


if __name__ == "__main__":
    main()
