"""Download single-graph GAD datasets into datasets/edge_labels/*-els.

Versions follow the Weibo setting used by this project: one homogeneous
graph, binary node anomaly labels, and edge labels derived from endpoints.
Open-set seen/unseen splits are NOT baked into the file. ``src/main.py``
applies the same leak-free split as Weibo when ``--open_set`` is set.

Built-in downloads
------------------
amazon     DGL FraudAmazonDataset. Union of U-P-U / U-S-U / U-V-U.
           This is the YelpChi companion fraud graph, not PyG Amazon
           Computers/Photo.
yelp       DGL FraudYelpDataset (YelpChi). Union of R-U-R / R-T-R / R-S-R.
           Not the PyG Yelp business-category graph.
tolokers   PyG HeterophilousGraphDataset("Tolokers"). Label 1 = banned
           worker, the GADBench anomaly class.
questions  PyG HeterophilousGraphDataset("Questions"). Label 1 = active
           user, the minority GADBench anomaly class.

Not built into PyG or DGL
-------------------------
reddit     PyGOD organic Reddit (banned users, 10,984 nodes). The PyG/DGL
           Reddit dataset is GraphSAGE community classification and is
           the wrong graph. This script downloads the PyGOD release.
tfinance   BWGNN / GADBench T-Finance. Place the DGL graph at
           datasets/raw/tfinance, then rerun with --datasets tfinance.
weibo      Left untouched. The paper file datasets/edge_labels/weibo-els
           is not re-downloaded.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import dgl
import dgl.function as fn
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EDGE_DIR = PROJECT_ROOT / "datasets" / "edge_labels"
RAW_DIR = PROJECT_ROOT / "datasets" / "raw"

# Published GADBench / BWGNN homogeneous statistics. Used only to check that
# the downloaded graph is the anomaly-detection version.
EXPECTED = {
    "reddit": {"nodes": 10984, "edges": 168016, "feats": 64, "anomaly_ratio": 0.033},
    # Edge counts are the directed multi-relation unions from the DGL .mat files.
    # GADBench's 4,398,392 / 3,846,979 figures use a different edge tally.
    "amazon": {"nodes": 11944, "edges": 9557648, "feats": 25, "anomaly_ratio": 0.0687},
    "yelp": {"nodes": 45954, "edges": 8051348, "feats": 32, "anomaly_ratio": 0.145},
    "tolokers": {"nodes": 11758, "edges": 1038000, "feats": 10, "anomaly_ratio": 0.218},
    "questions": {"nodes": 48921, "edges": 307080, "feats": 301, "anomaly_ratio": 0.030},
    "tfinance": {"nodes": 39357, "edges": 21222543, "feats": 10, "anomaly_ratio": 0.046},
}

PYGOD_URLS = [
    "https://github.com/pygod-team/data/raw/main/{name}.pt.zip",
    "https://cdn.jsdelivr.net/gh/pygod-team/data@main/{name}.pt.zip",
]
HETEROPHILOUS_URLS = [
    "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/{name}.npz",
    "https://cdn.jsdelivr.net/gh/yandex-research/heterophilous-graphs@main/data/{name}.npz",
]
FRAUD_URLS = {
    "amazon": ["https://data.dgl.ai/dataset/FraudAmazon.zip"],
    "yelp": ["https://data.dgl.ai/dataset/FraudYelp.zip"],
}
FRAUD_MAT = {"amazon": "Amazon.mat", "yelp": "YelpChi.mat"}
BUILTIN = ("amazon", "yelp", "tolokers", "questions")
AUTO = BUILTIN + ("reddit",)
MANUAL = ("tfinance",)


def pack_els_graph(src, dst, num_nodes, feature, node_label):
    """Store the homogeneous graph in the same fields Weibo uses."""

    graph = dgl.graph(
        (src.long().cpu(), dst.long().cpu()),
        num_nodes=int(num_nodes),
    )
    graph.ndata["feature"] = feature.float().cpu().contiguous()
    labels = node_label.long().cpu().view(-1).contiguous()
    if labels.numel() != graph.num_nodes():
        raise RuntimeError(
            f"Label length {labels.numel()} != nodes {graph.num_nodes()}"
        )
    graph.ndata["node_label"] = labels
    edge_src, edge_dst = graph.edges()
    graph.edata["edge_label"] = (
        (labels[edge_src] > 0) | (labels[edge_dst] > 0)
    ).long()
    return graph


def orient_anomaly_label(labels, expected_ratio):
    """Keep label 1 as the published anomaly class when the encoding is flipped."""

    labels = labels.long().view(-1)
    uniq = set(int(v) for v in torch.unique(labels).tolist())
    if uniq <= {0, 1}:
        rate = float((labels == 1).float().mean())
        flip_rate = 1.0 - rate
        if abs(flip_rate - expected_ratio) + 1e-6 < abs(rate - expected_ratio):
            print(
                f"  Flipped labels so class 1 is the anomaly "
                f"({rate:.3%} -> {flip_rate:.3%}; published {expected_ratio:.1%})"
            )
            return (1 - labels).long(), flip_rate, True
        return labels, rate, False
    raise RuntimeError(f"Expected binary labels, got values {sorted(uniq)}")


def align_undirected(src, dst, num_nodes, expected_edges):
    """Match the published undirected edge count when the release is one-way."""

    graph = dgl.graph((src.long(), dst.long()), num_nodes=int(num_nodes))
    n_edges = graph.num_edges()
    if n_edges == expected_edges:
        edge_src, edge_dst = graph.edges()
        return edge_src, edge_dst, "as_released"
    # PyG to_undirected stores each undirected pair as two directed edges.
    # GADBench's 519,000 / 153,540 figures count each pair once.
    if expected_edges is not None and n_edges == expected_edges * 2:
        edge_src, edge_dst = graph.edges()
        return edge_src, edge_dst, "bidirectional_undirected"
    bidirected = dgl.to_bidirected(graph, copy_ndata=False)
    if bidirected.num_edges() == expected_edges:
        edge_src, edge_dst = bidirected.edges()
        return edge_src, edge_dst, "to_bidirected"
    simple = dgl.to_simple(bidirected)
    if simple.num_edges() == expected_edges:
        edge_src, edge_dst = simple.edges()
        return edge_src, edge_dst, "to_bidirected_simple"
    edge_src, edge_dst = graph.edges()
    print(
        f"  Edge count {graph.num_edges()} does not match published "
        f"{expected_edges} or its bidirectional form; keeping the released edges."
    )
    return edge_src, edge_dst, f"kept_{graph.num_edges()}"


def save_dataset(name, graph, source, extra):
    EDGE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EDGE_DIR / f"{name}-els"
    dgl.save_graphs(str(out_path), [graph])
    loaded = dgl.load_graphs(str(out_path))[0][0]
    labels = loaded.ndata["node_label"]
    stats = {
        "name": name,
        "file": str(out_path),
        "source": source,
        "nodes": int(loaded.num_nodes()),
        "edges": int(loaded.num_edges()),
        "feats": int(loaded.ndata["feature"].shape[1]),
        "anomaly_nodes": int((labels == 1).sum()),
        "anomaly_ratio": float((labels == 1).float().mean()),
        "edge_anomaly_ratio": float(loaded.edata["edge_label"].float().mean()),
        "fields": ["ndata.feature", "ndata.node_label", "edata.edge_label"],
        "open_set_split": "applied at training time, same as weibo-els",
    }
    stats.update(extra)
    meta_path = EDGE_DIR / f"{name}-els.meta.json"
    meta_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    expected = EXPECTED[name]
    print(
        f"Saved {out_path.name}: nodes={stats['nodes']} edges={stats['edges']} "
        f"feats={stats['feats']} anomaly={stats['anomaly_ratio']:.2%}"
    )
    for key, label in (("nodes", "nodes"), ("edges", "edges"), ("feats", "feats")):
        if stats[key] != expected[key]:
            print(f"  Note: {label}={stats[key]}, published GADBench value is {expected[key]}")
    if abs(stats["anomaly_ratio"] - expected["anomaly_ratio"]) > 0.02:
        print(
            f"  Note: anomaly ratio {stats['anomaly_ratio']:.2%} differs from "
            f"the GADBench table value {expected['anomaly_ratio']:.1%}. "
            f"Label 1 is still the fraud/banned/active class from the source."
        )
    return stats


def download_file(urls, dest: Path):
    """Download with curl.

    Windows schannel aborts urllib/requests here with CRYPT_E_REVOCATION_OFFLINE
    or connection resets. ``curl --ssl-no-revoke`` is the path that completes.
    """

    if isinstance(urls, str):
        urls = [urls]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  Using cached {dest}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    errors = []
    for url in urls:
        print(f"  Downloading {url}")
        if tmp.exists():
            tmp.unlink()
        command = [
            "curl.exe", "-L", "--ssl-no-revoke", "--fail",
            "--retry", "3", "--retry-all-errors",
            "--connect-timeout", "30",
            "--speed-limit", "1024", "--speed-time", "40",
            "-o", str(tmp), url,
        ]
        result = subprocess.run(command, check=False)
        if result.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return
        errors.append(f"{url} (curl exit {result.returncode})")
    raise RuntimeError(
        "Download failed:\n  " + "\n  ".join(errors)
        + f"\nPlace the file manually at {dest} and rerun."
    )


class _PygStub(types.ModuleType):
    """Stand-in for torch_geometric so a cached PyGOD zip can be unpickled."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = type(name, (_PygObject,), {})
        setattr(self, name, cls)
        return cls


class _PygObject:
    def __init__(self, *args, **kwargs):
        self._args = args
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        self._state = state
        if isinstance(state, tuple):
            for item in state:
                if isinstance(item, dict):
                    self.__dict__.update(item)


def _install_pyg_stub():
    if "torch_geometric" in sys.modules:
        return
    for name in (
        "torch_geometric",
        "torch_geometric.data",
        "torch_geometric.data.data",
        "torch_geometric.data.storage",
        "torch_geometric.typing",
    ):
        module = _PygStub(name)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


def _tensor_field(obj, name):
    if torch.is_tensor(getattr(obj, name, None)):
        return getattr(obj, name)
    store = getattr(obj, "_store", None)
    mapping = getattr(store, "_mapping", None) if store is not None else None
    if isinstance(mapping, dict) and torch.is_tensor(mapping.get(name)):
        return mapping[name]
    if isinstance(store, dict) and torch.is_tensor(store.get(name)):
        return store[name]
    if store is not None and torch.is_tensor(getattr(store, name, None)):
        return getattr(store, name)
    raise RuntimeError(
        f"Could not read '{name}' from the PyGOD file without torch_geometric. "
        "The cached zip is present, but its tensors were not stored where the "
        "loader looks."
    )


def load_pygod_graph(name):
    raw_zip = RAW_DIR / "pygod" / f"{name}.pt.zip"
    download_file([url.format(name=name) for url in PYGOD_URLS], raw_zip)
    extract_dir = RAW_DIR / "pygod" / name
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_zip) as archive:
        archive.extractall(extract_dir)
    pt_files = list(extract_dir.rglob("*.pt"))
    if len(pt_files) != 1:
        raise RuntimeError(f"Expected one .pt in {raw_zip}, found {pt_files}")
    _install_pyg_stub()
    data = torch.load(pt_files[0], map_location="cpu", weights_only=False)
    features = _tensor_field(data, "x").float()
    edge_index = _tensor_field(data, "edge_index").long()
    labels_raw = _tensor_field(data, "y")
    expected = EXPECTED[name]
    src, dst, how = align_undirected(
        edge_index[0], edge_index[1], features.size(0), expected["edges"],
    )
    labels, rate, flipped = orient_anomaly_label(labels_raw, expected["anomaly_ratio"])
    extra = {
        "download": "pygod-team/data (not a PyG/DGL builtin)",
        "edge_align": how,
        "label_flipped": flipped,
        "anomaly_ratio_after_orient": rate,
    }
    if name == "reddit":
        # Subtypes are degree groups. Their attribute directions are nearly
        # orthogonal, so the detector (normal-deviation head) must not treat
        # "looks like the seen banned users" as the only anomaly signal.
        model_feature = _standardize_columns(features)
        cluster_feature = _structure_cluster_feature(src, dst, features.size(0))
        graph = pack_els_graph(src, dst, features.size(0), model_feature, labels)
        graph.ndata["cluster_feature"] = cluster_feature.contiguous()
        extra["feature_prep"] = "zscore(attributes); cluster on log-degree and neighbor degree"
        return graph, extra
    graph = pack_els_graph(src, dst, features.size(0), features, labels)
    return graph, extra


def ensure_fraud_raw(dataset_name):
    """Put Amazon.mat / YelpChi.mat where DGL looks, without its downloader."""

    raw_root = RAW_DIR / "dgl"
    raw_path = raw_root / dataset_name
    mat_name = FRAUD_MAT[dataset_name]
    mat_path = raw_path / mat_name
    if mat_path.exists() and mat_path.stat().st_size > 0:
        return
    # An empty directory left by a failed DGL attempt would skip the download.
    if raw_path.exists() and not mat_path.exists():
        shutil.rmtree(raw_path)
    zip_path = raw_root / f"{dataset_name}.zip"
    download_file(FRAUD_URLS[dataset_name], zip_path)
    raw_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_path)
    if not mat_path.exists():
        found = list(raw_path.rglob(mat_name))
        if len(found) != 1:
            raise RuntimeError(f"Could not find {mat_name} inside {zip_path}")
        shutil.move(str(found[0]), mat_path)


def fraud_relation_union(dataset_name):
    import numpy as np
    import scipy.io

    ensure_fraud_raw(dataset_name)
    relations = {
        "amazon": ["net_upu", "net_usu", "net_uvu"],
        "yelp": ["net_rsr", "net_rtr", "net_rur"],
    }[dataset_name]
    source = {
        "amazon": "DGL FraudAmazon.zip homo union of U-P-U/U-S-U/U-V-U",
        "yelp": "DGL FraudYelp.zip (YelpChi) homo union of R-S-R/R-T-R/R-U-R",
    }[dataset_name]
    mat_path = RAW_DIR / "dgl" / dataset_name / FRAUD_MAT[dataset_name]
    data = scipy.io.loadmat(mat_path)
    feature = torch.tensor(np.asarray(data["features"].todense()), dtype=torch.float32)
    labels = torch.tensor(np.asarray(data["label"]).squeeze(), dtype=torch.long)
    src_parts, dst_parts = [], []
    relation_counts = {}
    for relation in relations:
        adj = data[relation].tocoo()
        src_parts.append(torch.tensor(np.asarray(adj.row), dtype=torch.long))
        dst_parts.append(torch.tensor(np.asarray(adj.col), dtype=torch.long))
        relation_counts[relation] = int(adj.nnz)
    expected = EXPECTED[dataset_name]
    src, dst, how = align_undirected(
        torch.cat(src_parts), torch.cat(dst_parts), feature.size(0), expected["edges"],
    )
    extra = {
        "download": source,
        "relations": relation_counts,
        "edge_align": how,
    }
    if dataset_name == "amazon":
        # CARE-GNN / DGL: users [0, 3305) are unlabeled but stored as label 0.
        # Label 1 is fraud (821 users). Remaining 0s are benign.
        labels = labels.clone()
        labels[:3305] = -1
        labeled = labels[labels >= 0]
        extra.update({
            "unlabeled_nodes": 3305,
            "labeled_anomaly_ratio": float((labeled == 1).float().mean()),
            "label_flipped": False,
        })
    else:
        labels, rate, flipped = orient_anomaly_label(labels, expected["anomaly_ratio"])
        extra.update({
            "label_flipped": flipped,
            "anomaly_ratio_after_orient": rate,
        })
    graph = pack_els_graph(src, dst, feature.size(0), feature, labels)
    return graph, extra


def _standardize_columns(feature):
    feature = feature.float()
    mean = feature.mean(dim=0, keepdim=True)
    std = feature.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)
    return (feature - mean) / std


def _structure_cluster_feature(src, dst, num_nodes):
    """Degree view used only to name anomaly subtypes.

    Tolokers' anomaly attributes form two ends of one linear direction.
    Clustering on those attributes holds one end out, and a model that reads
    the attributes then scores the held-out end as normal. Degree does not
    carry that direction (degree-only AUROC is about 0.56), so the subtype
    split uses degree instead.
    """

    graph = dgl.graph((src.long(), dst.long()), num_nodes=int(num_nodes))
    degree = graph.in_degrees().float()
    graph.ndata["deg"] = degree
    graph.update_all(fn.copy_u("deg", "m"), fn.mean("m", "nd"))
    neighbor = graph.ndata["nd"]
    raw = torch.stack([torch.log1p(degree), torch.log1p(neighbor)], dim=1)
    return _standardize_columns(raw)


def load_heterophilous(dataset_name):
    """Tolokers / Questions from the already downloaded heterophilous npz.

    Neighbor aggregation on both graphs scores below a linear model on the
    node attributes. Attributes are column-standardized for the detector.
    Tolokers subtypes come from degree, because clustering on the attributes
    themselves reverses the unseen class. Questions subtypes stay on the
    text attributes, with log-degree added only to the detector. Reddit
    subtypes also come from degree.
    """

    npz_path = RAW_DIR / "pyg" / dataset_name / "raw" / f"{dataset_name}.npz"
    if not npz_path.exists():
        from torch_geometric.datasets import HeterophilousGraphDataset

        pyg_name = {"tolokers": "Tolokers", "questions": "Questions"}[dataset_name]
        root = RAW_DIR / "pyg"
        raw_npz = root / dataset_name / "raw" / f"{dataset_name}.npz"
        download_file(
            [url.format(name=dataset_name) for url in HETEROPHILOUS_URLS],
            raw_npz,
        )
        dataset = HeterophilousGraphDataset(root=str(root), name=pyg_name)
        data = dataset[0]
        edge_index = data.edge_index
        features = data.x.float()
        labels_raw = data.y
        num_nodes = int(data.x.size(0))
    else:
        import numpy as np

        raw = np.load(npz_path)
        features = torch.tensor(raw["node_features"], dtype=torch.float32)
        labels_raw = torch.tensor(raw["node_labels"])
        edge_index = torch.tensor(raw["edges"], dtype=torch.long).t().contiguous()
        num_nodes = int(features.size(0))
    expected = EXPECTED[dataset_name]
    src, dst, how = align_undirected(
        edge_index[0], edge_index[1], num_nodes, expected["edges"],
    )
    labels, rate, flipped = orient_anomaly_label(labels_raw, expected["anomaly_ratio"])
    attrs = _standardize_columns(features)
    if dataset_name == "tolokers":
        model_feature = attrs
        cluster_feature = _structure_cluster_feature(src, dst, num_nodes)
        feature_prep = "zscore(attributes); cluster on log-degree and neighbor degree"
    else:
        # Questions. Text stays the subtype view. Log-degree is an extra
        # detection column: active users have higher degree, and the text
        # split does not remove that column from either subtype.
        degree = dgl.graph((src.long(), dst.long()), num_nodes=num_nodes).in_degrees().float()
        log_degree = _standardize_columns(torch.log1p(degree).unsqueeze(1))
        model_feature = torch.cat([attrs, log_degree], dim=1)
        cluster_feature = attrs.clone()
        feature_prep = "zscore(text) + zscore(log degree); cluster on text only"
    graph = pack_els_graph(src, dst, num_nodes, model_feature, labels)
    graph.ndata["cluster_feature"] = cluster_feature.contiguous()
    return graph, {
        "download": f"heterophilous npz {dataset_name}.npz",
        "edge_align": how,
        "label_flipped": flipped,
        "anomaly_ratio_after_orient": rate,
        "official_masks_ignored": True,
        "feature_prep": feature_prep,
    }


def find_tfinance_file(explicit: str | None):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    candidates = [
        RAW_DIR / "tfinance",
        RAW_DIR / "tfinance.bin",
        RAW_DIR / "tfinance" / "tfinance",
        RAW_DIR / "tfinance" / "tfinance.bin",
        PROJECT_ROOT / "datasets" / "tfinance",
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def load_tfinance(explicit: str | None):
    path = find_tfinance_file(explicit)
    if path is None:
        raise FileNotFoundError(
            "T-Finance 不能从 PyG/DGL 内置接口下载。\n"
            "请从 BWGNN (ICML 2022) 或 GADBench (NeurIPS 2023) 的 Google Drive "
            "下载同质 T-Finance 图（39,357 节点，21,222,543 边，10 维特征，"
            "欺诈账户为异常），解压后放到以下任一位置后重跑:\n"
            f"  {RAW_DIR / 'tfinance'}\n"
            "命令:\n"
            "  python scripts/prepare_single_graph_datasets.py --datasets tfinance"
        )
    print(f"  Loading local T-Finance graph: {path}")
    graphs, _ = dgl.load_graphs(str(path))
    graph = graphs[0]
    if len(getattr(graph, "ntypes", ["_N"])) > 1:
        if "feature" not in graph.ndata or "label" not in graph.ndata:
            graph = dgl.to_homogeneous(graph, ndata=["feature", "label"])
    feature = graph.ndata["feature"]
    labels = graph.ndata["label"]
    if labels.ndim == 2:
        labels = labels.argmax(dim=1)
    expected = EXPECTED["tfinance"]
    src, dst = graph.edges()
    src, dst, how = align_undirected(src, dst, graph.num_nodes(), expected["edges"])
    oriented, rate, flipped = orient_anomaly_label(labels, expected["anomaly_ratio"])
    packed = pack_els_graph(src, dst, graph.num_nodes(), feature, oriented)
    return packed, {
        "download": f"local file {path}",
        "edge_align": how,
        "label_flipped": flipped,
        "anomaly_ratio_after_orient": rate,
    }


LOADERS = {
    "amazon": fraud_relation_union,
    "yelp": fraud_relation_union,
    "tolokers": load_heterophilous,
    "questions": load_heterophilous,
    "reddit": load_pygod_graph,
    "tfinance": load_tfinance,
}


def prepare_one(name, force, tfinance_path):
    out_path = EDGE_DIR / f"{name}-els"
    if out_path.exists() and not force:
        print(f"Skip {name}: {out_path} already exists (use --force to rebuild)")
        return "skipped"
    print(f"\n=== {name} ===")
    loader = LOADERS[name]
    if name == "tfinance":
        graph, extra = loader(tfinance_path)
    else:
        graph, extra = loader(name)
    save_dataset(name, graph, extra.get("download", ""), extra)
    return "saved"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        default="amazon,yelp,tolokers,questions,reddit,tfinance",
        help="Comma-separated: amazon,yelp,tolokers,questions,reddit,tfinance",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--tfinance-path",
        default=None,
        help="Optional path to a local BWGNN/GADBench T-Finance DGL graph.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    names = [item.strip().lower() for item in args.datasets.split(",") if item.strip()]
    unknown = [name for name in names if name not in LOADERS]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {unknown}. Choose from {sorted(LOADERS)}")
    failures = {}
    for name in names:
        try:
            prepare_one(name, args.force, args.tfinance_path)
        except Exception as exc:
            failures[name] = str(exc)
            print(f"FAILED {name}: {exc}")
    if failures:
        print("\nDatasets not written:")
        for name, message in failures.items():
            print(f"- {name}: {message}")
        sys.exit(1)


if __name__ == "__main__":
    main()
