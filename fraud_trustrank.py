"""
Fraud Detection using Weighted Trust-Based Ranking
--------------------------------------------------
Author: <Your Name>

Description:
Implements a Weighted TrustRank-based fraud detection framework.
Trust propagation is guided by transaction-based edge weights, allowing
stronger or frequent interactions to carry more influence in the trust network.

This version:
✔ Reads the dataset from /dataset folder
✔ Builds a directed weighted graph
✔ Computes Weighted TrustRank scores
✔ Flags suspicious entities based on low trust percentile
✔ Includes optional visualization for analysis
"""

import os
import pandas as pd
import networkx as nx
import numpy as np
import logging

# ----------------------------------------
# Step 1: Setup logging for better traceability
# ----------------------------------------
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# ----------------------------------------
# Step 2: Load dataset and build weighted graph
# ----------------------------------------
def load_weighted_graph(file_path: str) -> nx.DiGraph:
    """
    Reads a CSV dataset and constructs a directed weighted graph.

    Expected CSV columns:
        source, target, weight

    Returns:
        networkx.DiGraph
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)
    required_cols = {"source", "target", "weight"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    logging.info(f"Loaded dataset with {len(df)} edges.")

    G = nx.DiGraph()
    for _, row in df.iterrows():
        src, tgt, w = row["source"], row["target"], float(row["weight"])
        if w <= 0:
            continue
        G.add_edge(src, tgt, weight=w)
    logging.info(f"Constructed directed weighted graph with {len(G.nodes)} nodes and {len(G.edges)} edges.")
    return G

# Dataset path (reads from /dataset folder)
DATA_PATH = os.path.join("dataset", "transactions.csv")
G = load_weighted_graph(DATA_PATH)

# ----------------------------------------
# Step 3: Define trusted seed nodes
# ----------------------------------------
# Replace with verified users/entities from domain knowledge
trusted_nodes = {"A", "B"}  # Example trusted seeds

# Initialize trust vector
trust_vector = {node: (1.0 / len(trusted_nodes) if node in trusted_nodes else 0.0) for node in G.nodes}

# ----------------------------------------
# Step 4: Weighted TrustRank computation
# ----------------------------------------
def weighted_trust_rank(G, trust_vector, alpha=0.85, max_iter=100, tol=1e-6):
    """
    Weighted TrustRank algorithm implementation.

    Parameters:
    - G: networkx.DiGraph (weighted)
    - trust_vector: dict(node -> initial trust)
    - alpha: damping factor (0 < alpha < 1)
    - max_iter: maximum iterations
    - tol: tolerance for convergence

    Returns:
    - trust_scores: dict(node -> trust score)
    """
    nodes = list(G.nodes)
    n = len(nodes)
    idx = {node: i for i, node in enumerate(nodes)}
    trust = np.array([trust_vector.get(node, 0.0) for node in nodes])

    # Build column-normalized weighted adjacency matrix
    W = np.zeros((n, n))
    for u, v, data in G.edges(data=True):
        weight = data.get("weight", 1.0)
        total_weight = sum(G[u][nbr]["weight"] for nbr in G.successors(u))
        if total_weight > 0:
            W[idx[v], idx[u]] = weight / total_weight

    teleport = np.array([trust_vector.get(node, 0.0) for node in nodes])

    logging.info("Starting Weighted TrustRank iterations...")
    for iteration in range(max_iter):
        prev_trust = trust.copy()
        trust = alpha * (W @ trust) + (1 - alpha) * teleport

        delta = np.linalg.norm(trust - prev_trust, 1)
        if delta < tol:
            logging.info(f"TrustRank converged after {iteration + 1} iterations.")
            break
    else:
        logging.warning("TrustRank did not fully converge within the max iterations.")

    return {node: score for node, score in zip(nodes, trust)}

trust_scores = weighted_trust_rank(G, trust_vector)

# ----------------------------------------
# Step 5: Rank entities and flag potential fraud
# ----------------------------------------
sorted_scores = sorted(trust_scores.items(), key=lambda x: x[1], reverse=True)
threshold = np.percentile([s for _, s in sorted_scores], 25)  # bottom 25% suspicious

logging.info("Ranking entities and identifying suspicious nodes...")

results = []
for node, score in sorted_scores:
    label = "⚠️ Suspicious" if score <= threshold else "✅ Trusted"
    results.append((node, score, label))

# Print summary
print("\n=== Weighted TrustRank Results ===")
for node, score, label in results:
    print(f"{node:10s} | Score: {score:.5f} | {label}")

# ----------------------------------------
# Step 6: Save results to CSV
# ----------------------------------------
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "trustrank_scores.csv")
pd.DataFrame(results, columns=["Node", "TrustScore", "Status"]).to_csv(output_path, index=False)
logging.info(f"TrustRank results saved to {output_path}")

# ----------------------------------------
# Step 7: Visualization (optional)
# ----------------------------------------
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 8))
    node_colors = ["red" if trust_scores[n] <= threshold else "green" for n in G.nodes]
    edge_widths = [G[u][v]["weight"] * 0.3 for u, v in G.edges]  # weight-scaled edges

    pos = nx.spring_layout(G, k=0.4, seed=42)
    nx.draw_networkx(
        G, pos,
        with_labels=True,
        node_color=node_colors,
        node_size=900,
        width=edge_widths,
        font_size=10,
        arrows=True
    )
    plt.title("Fraud Detection using Weighted Trust-Based Ranking", fontsize=14)
    plt.tight_layout()
    plt.show()
except ImportError:
    logging.warning("Matplotlib not installed — skipping visualization.")
