"""Why oracle AUROC != detector AUROC on PROTEINS."""
from __future__ import annotations

import os
import sys
from argparse import Namespace
from pathlib import Path

import dgl
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from e2e_models import UnifyMLPDetector  # noqa: E402
from explain.oracle import OMGADOracle  # noqa: E402
from pretrain_models import GraphMAE  # noqa: E402
from utils import Dataset, set_seed  # noqa: E402


def clone_graph(g0: dgl.DGLGraph) -> dgl.DGLGraph:
    g = dgl.graph(g0.edges(), num_nodes=g0.num_nodes())
    for k, v in g0.ndata.items():
        g.ndata[k] = v.detach().cpu().clone()
    for k, v in g0.edata.items():
        g.edata[k] = v.detach().cpu().clone()
    return g


def main() -> None:
    rel = "proteins/dgl/proteins0"
    device = "cuda"
    trial = 0
    torch.use_deterministic_algorithms(False)
    ds = Dataset(
        rel,
        prefix=str(ROOT / "datasets" / "unified") + os.sep,
        sp_type="star+norm",
        labels_have="ng",
        open_set=True,
    )
    ds.prepare_dataset(total_trials=5)
    ds.make_sp_matrix_graph_list(khop=1, load_kg=True)
    set_seed(3407)
    args = Namespace(
        device=device,
        open_set=True,
        use_nsr=True,
        nsr_lambda=1.0,
        nsr_alpha=0.8,
        nsr_batch_size=32,
        nsr_sampler="auto",
        nsr_score_weight=0.0,
        nsr_head_lr_scale=0.5,
        batch_size=4,
        khop=1,
        act_ft="ReLU",
        stitch_mlp_layers=2,
        final_mlp_layers=3,
        dropout=0.2,
        node_loss_weight=1.0,
        edge_loss_weight=1.0,
        graph_loss_weight=1.0,
        metric="AUROC",
        lr_ft=0.001,
        l2=1e-4,
        decay_step=100,
        decay_rate=1.0,
        epoch_ft=300,
        patience=100,
        balance_classes=True,
        raw_feature_skip=True,
        balance_by_graph=True,
        graph_stat_logit=True,
    )
    pre = GraphMAE(
        in_dim=ds.in_dim,
        hid_dim=128,
        num_layer=2,
        drop_ratio=0.2,
        act="leakyrelu",
        norm="",
        residual=False,
        mask_ratio=0.5,
        encoder_type="gcn",
        decoder_type="gcn",
        replace_ratio=0.0,
        conv_self_loop=False,
    ).to(device)
    pre.load_state_dict(
        torch.load(
            ROOT
            / "pretrained_models"
            / "graphmae-gcn-gcn_proteins.dgl.proteins0_openset_improved_150.pt",
            map_location=device,
        )
    )
    loaders = ds.get_graph_and_sp_dataloaders(4, trial_id=trial)
    det = UnifyMLPDetector(pre, ds, loaders, cross_mode="ng2ng", args=args)
    sd = torch.load(
        ROOT
        / "pretrained_models"
        / (
            "e2e_graphmae-gcn-gcn_proteins.dgl.proteins0_"
            "openset_improved_nsr1.0_a0.8_bs32_auto_hlr0.5_300_trial0.pt"
        ),
        map_location=device,
    )
    det.model.load_state_dict(sd)
    det.model.eval()

    def build_sp(g):
        sp = ds._create_sp_matrix_for_graph(g.cpu(), khop=1)
        if "pw" in sp.edata:
            sp.edata["pw"] = torch.nan_to_num(sp.edata["pw"])
        return sp

    test_idx = ds.graph_test_masks[:, trial].nonzero().reshape(-1).tolist()
    labels = np.array(
        [1 if int(ds.graph_label_openset[gi]) > 0 else 0 for gi in test_idx]
    )

    # A) detector dataloader scores + labels (canonical)
    det_scores = []
    det_labs = []
    for bg, blabels, bsp in det.test_dataloader:
        bg = bg.to(device)
        bsp = bsp.to(device)
        with torch.inference_mode():
            p = torch.softmax(
                det.model(bg, bg.ndata["feature"], bsp, scen="test")["g"], dim=1
            )[:, 1]
        det_scores.extend(p.detach().cpu().numpy().tolist())
        det_labs.extend(blabels["graph_labels"].cpu().numpy().tolist())
    det_scores = np.array(det_scores)
    det_labs = np.array([1 if x > 0 else 0 for x in det_labs])
    print(
        "DET",
        roc_auc_score(det_labs, det_scores),
        det_scores.min(),
        det_scores.max(),
        det_scores.mean(),
    )

    # Inspect what dataloader yields vs graph_list
    # Peek first batch graphs' num_nodes vs test_idx order
    sample = next(iter(det.test_dataloader))
    bg0, lab0, sp0 = sample
    print("batch0 num_nodes", bg0.batch_num_nodes().tolist())
    print("batch0 labels", lab0["graph_labels"].tolist())
    print(
        "test_idx[0:4] n_nodes",
        [ds.graph_list[gi].num_nodes() for gi in test_idx[:4]],
        "labels",
        [int(ds.graph_label_openset[gi]) for gi in test_idx[:4]],
    )

    # What dataset object does dataloader iterate?
    test_ds = det.test_dataloader.dataset
    print("test dataset type", type(test_ds), "len", len(test_ds))
    item0 = test_ds[0]
    print("item0 type/len", type(item0), len(item0) if hasattr(item0, "__len__") else None)
    if isinstance(item0, tuple):
        g_item = item0[0]
        print(
            "item0 graph n",
            g_item.num_nodes(),
            "feat mean",
            float(g_item.ndata["feature"].float().mean()),
            "device",
            g_item.device,
        )
        g_list = ds.graph_list[test_idx[0]]
        print(
            "graph_list[test0] n",
            g_list.num_nodes(),
            "feat mean",
            float(g_list.ndata["feature"].float().mean()),
            "device",
            g_list.device,
        )
        print(
            "feat equal item vs list0",
            torch.equal(
                g_item.ndata["feature"].cpu(), g_list.ndata["feature"].cpu()
            )
            if g_item.num_nodes() == g_list.num_nodes()
            else "size mismatch",
        )

    # B) score via cloning every test graph (no mutate)
    clone_scores = []
    for gi in test_idx:
        g = clone_graph(ds.graph_list[gi]).to(device)
        sp = build_sp(ds.graph_list[gi]).to(device)
        with torch.inference_mode():
            p = float(
                torch.softmax(
                    det.model(g, g.ndata["feature"], sp, scen="test")["g"], dim=1
                )[0, 1]
            )
        clone_scores.append(p)
    clone_scores = np.array(clone_scores)
    print(
        "CLONE",
        roc_auc_score(labels, clone_scores),
        clone_scores.min(),
        clone_scores.max(),
        clone_scores.mean(),
    )

    # C) score using precomputed SP from ds.sp_matrix_graph_list
    if getattr(ds, "sp_matrix_graph_list", None) is not None:
        cache_scores = []
        for gi in test_idx:
            g = clone_graph(ds.graph_list[gi]).to(device)
            sp = ds.sp_matrix_graph_list[gi].clone()
            if "pw" in sp.edata:
                sp.edata["pw"] = torch.nan_to_num(sp.edata["pw"])
            sp = sp.to(device)
            with torch.inference_mode():
                p = float(
                    torch.softmax(
                        det.model(g, g.ndata["feature"], sp, scen="test")["g"],
                        dim=1,
                    )[0, 1]
                )
            cache_scores.append(p)
        cache_scores = np.array(cache_scores)
        print(
            "CACHE_SP",
            roc_auc_score(labels, cache_scores),
            cache_scores.min(),
            cache_scores.max(),
            cache_scores.mean(),
        )

    # D) oracle (mutates device)
    for g in ds.graph_list:
        if str(g.device) != "cpu":
            g.to("cpu")
    oracle = OMGADOracle(
        model=det.model, sp_builder=build_sp, device=device, route="g"
    )
    ora = np.array([oracle.score_graph(ds.graph_list[gi]) for gi in test_idx])
    print(
        "ORACLE",
        roc_auc_score(labels, ora),
        ora.min(),
        ora.max(),
        ora.mean(),
    )
    print("corr clone-ora", float(np.corrcoef(clone_scores, ora)[0, 1]))
    print("max|clone-ora|", float(np.abs(clone_scores - ora).max()))

    # E) Does test dataset wrap different graphs?
    # Score each test_ds item individually
    td_scores = []
    td_labs = []
    for i in range(len(test_ds)):
        item = test_ds[i]
        g, labdict, sp = item
        g = clone_graph(g).to(device)
        sp = sp.clone()
        if "pw" in sp.edata:
            sp.edata["pw"] = torch.nan_to_num(sp.edata["pw"])
        sp = sp.to(device)
        with torch.inference_mode():
            p = float(
                torch.softmax(
                    det.model(g, g.ndata["feature"], sp, scen="test")["g"], dim=1
                )[0, 1]
            )
        td_scores.append(p)
        td_labs.append(int(labdict["graph_labels"].item()))
    td_scores = np.array(td_scores)
    td_labs = np.array([1 if x > 0 else 0 for x in td_labs])
    print(
        "TEST_DS_ITEM",
        roc_auc_score(td_labs, td_scores),
        td_scores.min(),
        td_scores.max(),
        td_scores.mean(),
    )
    print("corr det-td", float(np.corrcoef(det_scores, td_scores)[0, 1]))
    print("max|det-td|", float(np.abs(det_scores - td_scores).max()))


if __name__ == "__main__":
    main()
