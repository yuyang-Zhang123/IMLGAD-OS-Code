"""Compare batched detector scores vs single-graph oracle scores."""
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


def main() -> None:
    rel = "proteins/dgl/proteins0"
    device = "cuda"
    trial = 0
    torch.use_deterministic_algorithms(False)
    prefix = str(ROOT / "datasets" / "unified") + os.sep
    ds = Dataset(
        rel, prefix=prefix, sp_type="star+norm", labels_have="ng", open_set=True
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

    def build(g):
        sp = ds._create_sp_matrix_for_graph(g, khop=1)
        if "pw" in sp.edata:
            sp.edata["pw"] = torch.nan_to_num(sp.edata["pw"])
        return sp

    oracle = OMGADOracle(
        model=det.model, sp_builder=build, device=device, route="g"
    )
    test_idx = ds.graph_test_masks[:, trial].nonzero().reshape(-1).tolist()
    labels = np.array(
        [1 if int(ds.graph_label_openset[gi]) > 0 else 0 for gi in test_idx]
    )
    ora = np.array([oracle.score_graph(ds.graph_list[gi]) for gi in test_idx])

    batch_scores = []
    batch_labs = []
    for batched_data in det.test_dataloader:
        bg, blabels, bsp = batched_data
        bg = bg.to(device)
        bsp = bsp.to(device)
        with torch.inference_mode():
            logits = det.model(bg, bg.ndata["feature"], bsp, scen="test")
            probs = torch.softmax(logits["g"], dim=1)[:, 1].detach().cpu().numpy()
        batch_scores.extend(probs.tolist())
        lab = None
        for k, v in blabels.items():
            if (isinstance(k, str) and k[0] == "g") or (
                isinstance(k, tuple) and k[0] == "g"
            ):
                lab = v
                break
        if lab is None:
            raise RuntimeError(f"label keys={list(blabels.keys())}")
        batch_labs.extend(lab.cpu().numpy().tolist())
    batch_scores = np.array(batch_scores)
    batch_labs = np.array([1 if x > 0 else 0 for x in batch_labs])

    single = []
    for gi in test_idx:
        g = ds.graph_list[gi].to(device)
        sp = build(ds.graph_list[gi]).to(device)
        with torch.inference_mode():
            logits = det.model(g, g.ndata["feature"], sp, scen="test")["g"]
            single.append(float(torch.softmax(logits, dim=1)[0, 1]))
    single = np.array(single)

    print(
        "oracle",
        roc_auc_score(labels, ora),
        float(ora.min()),
        float(ora.max()),
        float(ora.mean()),
    )
    print(
        "batched",
        roc_auc_score(batch_labs, batch_scores),
        float(batch_scores.min()),
        float(batch_scores.max()),
        float(batch_scores.mean()),
    )
    print(
        "single",
        roc_auc_score(labels, single),
        float(single.min()),
        float(single.max()),
        float(single.mean()),
    )
    print("corr ora vs single", float(np.corrcoef(ora, single)[0, 1]))
    print(
        "n",
        len(ora),
        len(batch_scores),
        "pos",
        int(labels.sum()),
        int(batch_labs.sum()),
    )

    gs = [ds.graph_list[gi] for gi in test_idx[:4]]
    sps = [build(g) for g in gs]
    bg = dgl.batch([g.to(device) for g in gs])
    bsp = dgl.batch([s.to(device) for s in sps])
    with torch.inference_mode():
        batch_p = (
            torch.softmax(
                det.model(bg, bg.ndata["feature"], bsp, scen="test")["g"], dim=1
            )[:, 1]
            .cpu()
            .numpy()
        )
    indiv = []
    for g, sp in zip(gs, sps):
        gg = g.to(device)
        ssp = sp.to(device)
        with torch.inference_mode():
            indiv.append(
                float(
                    torch.softmax(
                        det.model(gg, gg.ndata["feature"], ssp, scen="test")["g"],
                        dim=1,
                    )[0, 1]
                )
            )
    print("batch4", batch_p.tolist())
    print("indiv4", indiv)
    print("diff", (batch_p - np.array(indiv)).tolist())

    # Check whether dataloader graphs differ from dataset.graph_list (ndata)
    # Peek at one batch graph sizes vs test_idx order
    print("test_idx first8", test_idx[:8])
    print("dataloader does not guarantee same order as test_idx")


if __name__ == "__main__":
    main()
