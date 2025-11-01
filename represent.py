import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap

# Create a directed graph
G = nx.DiGraph()

# Define nodes for each layer and process
nodes = [
    "Cover Image", "Watermark Image", "Concatenate", 
    "Encoder (Conv1)", "Encoder (Conv2)", "Encoder (Conv3)", 
    "Bottleneck", "Decoder (Up5)", "Decoder (Up6)", "Decoder (Up7)", 
    "Output", "Watermarked Image", "Extracted Watermark"
]

# Add nodes to the graph
G.add_nodes_from(nodes)

# Define edges to represent the flow
edges = [
    ("Cover Image", "Concatenate"),
    ("Watermark Image", "Concatenate"),
    ("Concatenate", "Encoder (Conv1)"),
    ("Encoder (Conv1)", "Encoder (Conv2)"),
    ("Encoder (Conv2)", "Encoder (Conv3)"),
    ("Encoder (Conv3)", "Bottleneck"),
    ("Bottleneck", "Decoder (Up5)"),
    ("Decoder (Up5)", "Decoder (Up6)"),
    ("Decoder (Up6)", "Decoder (Up7)"),
    ("Decoder (Up7)", "Output"),
    ("Output", "Watermarked Image"),
    ("Watermarked Image", "Extracted Watermark")
]

# Add edges to the graph
G.add_edges_from(edges)

# Define positions for the nodes
pos = {
    "Cover Image": (0, 3),
    "Watermark Image": (0, 1),
    "Concatenate": (2, 2),
    "Encoder (Conv1)": (4, 3),
    "Encoder (Conv2)": (6, 3),
    "Encoder (Conv3)": (8, 3),
    "Bottleneck": (10, 2),
    "Decoder (Up5)": (12, 3),
    "Decoder (Up6)": (14, 3),
    "Decoder (Up7)": (16, 3),
    "Output": (18, 2),
    "Watermarked Image": (20, 3),
    "Extracted Watermark": (20, 1)
}

# Create a figure
plt.figure(figsize=(20, 8))
ax = plt.gca()

# Define a futuristic color gradient
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
cmap = LinearSegmentedColormap.from_list("futuristic", colors)

# Draw nodes with gradient colors
for node, (x, y) in pos.items():
    circle = Circle((x, y), radius=0.3, color=cmap(np.random.rand()), alpha=0.8, edgecolor="white", lw=2)
    ax.add_patch(circle)
    plt.text(x, y, node, ha="center", va="center", fontsize=10, fontweight="bold", color="white")

# Draw edges with gradient arrows
for (u, v) in edges:
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    arrow = FancyArrowPatch((x1 + 0.3, y1), (x2 - 0.3, y2), 
                            arrowstyle="->", color=cmap(np.random.rand()), 
                            mutation_scale=20, lw=2, alpha=0.8)
    ax.add_patch(arrow)

# Add a futuristic background gradient
ax.set_facecolor("#0e1a2f")
ax.set_xlim(-1, 21)
ax.set_ylim(-1, 5)
ax.axis("off")

# Add glowing effect to nodes
for node, (x, y) in pos.items():
    glow = Circle((x, y), radius=0.5, color=cmap(np.random.rand()), alpha=0.2, zorder=-1)
    ax.add_patch(glow)

# Add futuristic text annotations
plt.text(2, 4, "Input Layer", fontsize=12, fontweight="bold", color="white", ha="center")
plt.text(10, 4, "Bottleneck", fontsize=12, fontweight="bold", color="white", ha="center")
plt.text(18, 4, "Output Layer", fontsize=12, fontweight="bold", color="white", ha="center")

# Add a futuristic title
plt.title("Futuristic Dual-Input U-Net Architecture for Watermarking", 
          fontsize=18, fontweight="bold", color="white", pad=20)

# Save the diagram
plt.savefig("futuristic_architecture_diagram.png", dpi=300, bbox_inches="tight", facecolor="#0e1a2f")
plt.show()