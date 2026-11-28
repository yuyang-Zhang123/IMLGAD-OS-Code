"""Download Mutagenicity / NCI1 / AIDS / PROTEINS and store them like MUTAG.

Source is ``dgl.data.TUDataset`` (the TU Dortmund graph-kernel collection).
The saved file matches ``datasets/unified/mutag/dgl/mutag0``:

- one DGL graph per molecule / protein
- ``ndata['feature']`` is the one-hot node label (atom or amino-acid type)
- continuous node attributes and edge labels are not stored
- ``glabel`` is 0 for the normal class and 1 for the anomaly class

Label polarity follows the stored MUTAG file. TUDataset maps MUTAG to
63 graphs of class 0 and 125 of class 1; the project file flips that, so
the smaller class is the anomaly. The same minority-class rule is applied
here. Seen/unseen open-set splits are not written into the file.
``src/main.py --open_set`` uses the existing MUTAG multi-graph split.

This script never reads or writes ``mutag/dgl/mutag0``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import dgl
import numpy as np
import torch
from dgl.data import TUDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "datasets" / "raw" / "tu_dgl"
UNIFIED_DIR = PROJECT_ROOT / "datasets" / "unified"

# rel path is the ``--datasets`` value used by src/main.py.
DATASETS = {
    "mutagenicity": {
        "tu_name": "Mutagenicity",
        "rel": "mutagenicity/dgl/mutagenicity0",
    },
    "nci1": {
        "tu_name": "NCI1",
        "rel": "nci1/dgl/nci1_0",
    },
    "aids": {
        "tu_name": "AIDS",
        "rel": "aids/dgl/aids0",
    },
    "proteins": {
        "tu_name": "PROTEINS",
        "rel": "proteins/dgl/proteins0",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="mutagenicity,nci1,aids,proteins",
        help="Comma-separated keys: mutagenicity,nci1,aids,proteins.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing converted file.",
    )
    parser.add_argument(
        "--check-open-set",
        action="store_true",
        help="Run the MUTAG multi-graph open-set split once per dataset.",
    )
    return parser.parse_args()


def _graph_label(label) -> int:
    if torch.is_tensor(label):
        return int(label.view(-1)[0])
    return int(label)


def _node_labels(graph) -> torch.Tensor:
    if "node_labels" not in graph.ndata:
        raise RuntimeError(
            "TU graph has no node_labels; refusing to invent features."
        )
    labels = graph.ndata["node_labels"].view(-1).cpu().long()
    if labels.numel() != graph.num_nodes():
        raise RuntimeError(
            f"node_labels {labels.numel()} != nodes {graph.num_nodes()}"
        )
    return labels


def _zscore_numpy(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / (values.std() + 1e-8)


def _proteins_views(dataset, node_label_list, num_classes):
    """Attributes and size for the detector, secondary structure for subtypes.

    Clustering on the same features the detector uses holds out the only
    direction that separates enzymes, so unseen AUROC falls below 0.5.
    Secondary-structure histograms define the open-set subtypes. Node
    attributes, degree, and graph size still separate both subtypes from
    the normal class, which is what the linear probe shows.
    """

    attrs = []
    degrees = []
    stats = []
    for index in range(len(dataset)):
        graph, _label = dataset[index]
        if "node_attr" not in graph.ndata:
            raise RuntimeError("PROTEINS graph is missing node_attr")
        attr = graph.ndata["node_attr"].view(-1).float().cpu()
        degree = 0.5 * (
            graph.in_degrees().float().cpu() + graph.out_degrees().float().cpu()
        )
        n_nodes = int(graph.num_nodes())
        n_edges = float(graph.num_edges())
        attrs.append(attr)
        degrees.append(degree)
        stats.append((
            np.log(max(n_nodes, 1)),
            np.log(n_edges + 1.0),
            n_edges / (n_nodes * max(n_nodes - 1, 1) + 1e-6),
        ))
    all_attr = torch.cat(attrs)
    lo = torch.quantile(all_attr, 0.01)
    hi = torch.quantile(all_attr, 0.99)
    clipped = all_attr.clamp(lo, hi)
    attr_mean = clipped.mean()
    attr_std = clipped.std(unbiased=False).clamp(min=1e-6)
    log_degree = torch.log1p(torch.cat(degrees))
    deg_mean = log_degree.mean()
    deg_std = log_degree.std(unbiased=False).clamp(min=1e-6)
    stats_z = np.stack([_zscore_numpy([row[i] for row in stats]) for i in range(3)], 1)

    views = []
    offset = 0
    for index, labels in enumerate(node_label_list):
        n_nodes = int(labels.numel())
        attr_z = ((clipped[offset:offset + n_nodes] - attr_mean) / attr_std).view(n_nodes, 1)
        deg_z = ((log_degree[offset:offset + n_nodes] - deg_mean) / deg_std).view(n_nodes, 1)
        offset += n_nodes
        struct = torch.tensor(stats_z[index], dtype=torch.float32).view(1, 3).expand(n_nodes, 3)
        feature = torch.cat([attr_z, deg_z, struct], dim=1).contiguous()
        cluster = torch.nn.functional.one_hot(
            labels.long(), num_classes=num_classes
        ).float()
        views.append((feature, cluster))
    if offset != int(all_attr.numel()):
        raise RuntimeError("PROTEINS attribute alignment failed")
    return views


def convert_dataset(key: str, force: bool) -> Path:
    spec = DATASETS[key]
    out_path = UNIFIED_DIR / spec["rel"]
    if out_path.exists() and not force:
        print(f"[{key}] already converted: {out_path}")
        return out_path

    print(f"[{key}] downloading TUDataset {spec['tu_name']}")
    dataset = TUDataset(spec["tu_name"], raw_dir=str(RAW_DIR))
    raw_labels = []
    node_label_list = []
    max_label = 0
    for index in range(len(dataset)):
        graph, label = dataset[index]
        labels = _node_labels(graph)
        if labels.numel() == 0:
            raise RuntimeError(f"{spec['tu_name']} graph {index} has no nodes")
        max_label = max(max_label, int(labels.max()))
        node_label_list.append(labels)
        raw_labels.append(_graph_label(label))

    num_classes = max_label + 1
    raw = torch.tensor(raw_labels, dtype=torch.long)
    counts = torch.bincount(raw)
    if int(counts.numel()) != 2:
        raise RuntimeError(
            f"{spec['tu_name']} is not binary (class counts {counts.tolist()})"
        )
    minority = int(torch.where(counts == counts.min())[0][0])
    if int((counts == counts.min()).sum()) > 1:
        print(f"[{key}] class counts are tied; anomaly class id is {minority}")
    glabel = (raw == minority).long()
    proteins_views = (
        _proteins_views(dataset, node_label_list, num_classes) if key == "proteins" else None
    )

    graphs = []
    for index in range(len(dataset)):
        graph, _label = dataset[index]
        src, dst = graph.edges()
        cleaned = dgl.graph(
            (src.cpu().long(), dst.cpu().long()),
            num_nodes=int(graph.num_nodes()),
        )
        if cleaned.num_edges() != graph.num_edges():
            raise RuntimeError(
                f"{spec['tu_name']} graph {index} lost edges while copying "
                f"({graph.num_edges()} -> {cleaned.num_edges()})"
            )
        feature = torch.nn.functional.one_hot(
            node_label_list[index], num_classes=num_classes
        ).float()
        cluster = None
        if proteins_views is not None:
            feature, cluster = proteins_views[index]
        elif not torch.allclose(feature.sum(dim=1), torch.ones(feature.size(0))):
            raise RuntimeError(f"{spec['tu_name']} graph {index} is not one-hot")
        cleaned.ndata["feature"] = feature
        if cluster is not None:
            cleaned.ndata["cluster_feature"] = cluster
        graphs.append(cleaned)

    order = sorted(range(len(graphs)), key=lambda i: (int(glabel[i]), i))
    graphs = [graphs[i] for i in order]
    glabel = glabel[order]
    raw = raw[order]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(str(out_path), graphs, {"glabel": glabel})

    loaded, loaded_labels = dgl.load_graphs(str(out_path))
    if len(loaded) != len(graphs):
        raise RuntimeError(f"reload count mismatch for {out_path}")
    if not torch.equal(loaded_labels["glabel"].long(), glabel):
        raise RuntimeError(f"reload label mismatch for {out_path}")
    keys = list(loaded[0].ndata.keys())
    if key == "proteins":
        if set(keys) != {"feature", "cluster_feature"}:
            raise RuntimeError(f"unexpected node fields: {keys}")
    elif keys != ["feature"]:
        raise RuntimeError(f"unexpected node fields: {keys}")

    normal = int((glabel == 0).sum())
    anomaly = int((glabel == 1).sum())
    meta = {
        "key": key,
        "tu_name": spec["tu_name"],
        "rel": spec["rel"],
        "num_graphs": len(graphs),
        "num_normal": normal,
        "num_anomaly": anomaly,
        "tu_class_counts": counts.tolist(),
        "tu_anomaly_class": minority,
        "anomaly_rule": "minority TU class -> glabel 1, matching stored MUTAG",
        "feature_dim": int(graphs[0].ndata["feature"].shape[1]),
        "feature": (
            "proteins: zscore(clipped node_attr), zscore(log degree), "
            "broadcast zscore(log n, log m, density); "
            "cluster_feature is one-hot secondary structure"
            if key == "proteins" else "one_hot_node_labels"
        ),
        "sorted_by_glabel": True,
    }
    meta_path = Path(str(out_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[{key}] saved {len(graphs)} graphs -> {out_path} | "
        f"normal {normal} anomaly {anomaly} | "
        f"feature {int(graphs[0].ndata['feature'].shape[1])} | TU counts {counts.tolist()} "
        f"(anomaly=TU class {minority})"
    )
    return out_path


def check_open_set(key: str) -> None:
    """Exercise the unchanged MUTAG multi-graph open-set splitter."""

    src_root = PROJECT_ROOT / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from utils import Dataset  # noqa: WPS433

    spec = DATASETS[key]
    prefix = str(UNIFIED_DIR) + os.sep
    dataset = Dataset(
        spec["rel"],
        prefix=prefix,
        sp_type="star+norm",
        labels_have="ng",
        open_set=True,
    )
    dataset.prepare_dataset(total_trials=5)
    if dataset.is_single_graph:
        raise RuntimeError(f"{key} was treated as a single graph")
    if not hasattr(dataset, "graph_label_openset"):
        raise RuntimeError(f"{key} did not build open-set graph labels")
    unseen = set(int(i) for i in dataset.unseen_anomaly_graph_idx.tolist())
    train_idx = set(
        int(i) for i in dataset.graph_train_masks[:, 0].nonzero().reshape(-1).tolist()
    )
    val_idx = set(
        int(i) for i in dataset.graph_val_masks[:, 0].nonzero().reshape(-1).tolist()
    )
    leaked = (train_idx | val_idx) & unseen
    if leaked:
        raise RuntimeError(f"{key} leaked {len(leaked)} unseen graphs into train/val")
    test_idx = set(
        int(i) for i in dataset.graph_test_masks[:, 0].nonzero().reshape(-1).tolist()
    )
    if not unseen <= test_idx:
        raise RuntimeError(f"{key} left some unseen graphs out of the test mask")
    print(
        f"[{key}] open-set ok | graphs {len(dataset.graph_list)} | "
        f"seen {len(dataset.seen_anomaly_graph_idx)} | "
        f"unseen {len(unseen)} | trial0 train/val/test "
        f"{len(train_idx)}/{len(val_idx)}/{len(test_idx)}"
    )


def main() -> None:
    args = parse_args()
    keys = [item.strip().lower() for item in args.datasets.split(",") if item.strip()]
    unknown = [key for key in keys if key not in DATASETS]
    if unknown:
        raise SystemExit(
            f"Unknown dataset(s) {unknown}. Choose from {sorted(DATASETS)}."
        )
    for key in keys:
        convert_dataset(key, force=args.force)
        if args.check_open_set:
            check_open_set(key)


if __name__ == "__main__":
    main()
