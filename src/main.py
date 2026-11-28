from __future__ import annotations

import time
import json
import numpy as np
import pandas
import os
import sys
import warnings

warnings.filterwarnings("ignore")

from utils import *
from pretrain_models import *
from e2e_models import *
from edcoders import *

seed_list = list(range(3407, 10000, 10))


def _cuda_sync(device):
    import torch

    if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _param_used_by_output_level(name: str, output_level: str | None) -> bool:
    """Whether a named parameter/buffer is needed to produce one output level.

    Shared encoder / stitch MLPs / classifier / NSR count for every level.
    Graph pooling is graph-only. layer2/layer4 scalars are per (output, input) pair.
    """

    if output_level is None:
        return True
    if name.startswith("module."):
        name = name[7:]
    if name.startswith("graph_pool_proj"):
        return output_level == "g"
    parts = name.split(".")
    if parts and parts[0] in ("layer2", "layer4") and len(parts) >= 2:
        return parts[1].startswith(output_level)
    return True


def count_model_params_and_mb(model, output_level: str | None = None):
    """Return (NumParams, ModelSizeMB) for a torch nn.Module.

    If output_level is 'n'/'e'/'g', only count parameters used to score that level
    (shared backbone is included; unused sibling heads are excluded).
    """

    n_params = 0
    nbytes = 0
    for name, p in model.named_parameters():
        if not _param_used_by_output_level(name, output_level):
            continue
        n_params += int(p.numel())
        nbytes += p.numel() * p.element_size()
    for name, b in model.named_buffers():
        if not _param_used_by_output_level(name, output_level):
            continue
        nbytes += b.numel() * b.element_size()
    mb = float(nbytes) / (1024.0 ** 2)
    return n_params, mb


def _restrict_output_level(detector, output_level: str | None):
    """Temporarily restrict forward/loss routes to one output letter."""

    model = detector.model
    saved = (detector.output_route, model.output_route)
    if output_level is not None:
        detector.output_route = [output_level]
        model.output_route = output_level
    return saved


def _restore_output_level(detector, saved):
    detector.output_route, detector.model.output_route = saved


def measure_avg_infer_time_seconds(
    detector, warmup_passes: int = 1, output_level: str | None = None
) -> float:
    """Average wall-clock seconds per test graph (one timed test-loader pass).

    If output_level is set, only that detection head (and its struct-score, if any)
    is computed, matching the cost of serving that level from the joint model.
    """

    import torch

    device = detector.args.device
    model = detector.model
    model.eval()
    saved = _restrict_output_level(detector, output_level)

    def _batch_graph_count(batched_graph) -> int:
        bs = getattr(batched_graph, "batch_size", 1)
        try:
            return max(int(bs), 1)
        except (TypeError, ValueError):
            return 1

    def _one_pass() -> int:
        n_graphs = 0
        with torch.no_grad():
            for batched_data in detector.test_dataloader:
                batched_graph, _labels, batched_khop_graph = batched_data
                batched_graph = batched_graph.to(device)
                batched_khop_graph = batched_khop_graph.to(device)
                logits_dict = model(
                    batched_graph,
                    batched_graph.ndata["feature"],
                    batched_khop_graph,
                    scen="test",
                )
                _ = detector.get_probs(logits_dict)
                if getattr(detector, "use_struct_score", False):
                    detector._structural_scores(batched_graph, batched_khop_graph)
                n_graphs += _batch_graph_count(batched_graph)
        return n_graphs

    try:
        for _ in range(max(int(warmup_passes), 0)):
            _one_pass()
        _cuda_sync(device)
        st = time.time()
        n_graphs = _one_pass()
        _cuda_sync(device)
        elapsed = time.time() - st
        return float(elapsed) / max(int(n_graphs), 1)
    finally:
        _restore_output_level(detector, saved)


def _run_one_train_epoch(detector, output_level: str | None, optimizer):
    """One train-loader epoch (AD + NSR + backward), optionally one output head."""

    import torch

    device = detector.args.device
    detector.model.train()
    saved = _restrict_output_level(detector, output_level)
    try:
        for batched_data in detector.train_dataloader:
            batched_graph, batched_labels_dict, batched_khop_graph = batched_data
            batched_graph = batched_graph.to(device)
            for k, v in batched_labels_dict.items():
                batched_labels_dict[k] = v.to(device)
            batched_khop_graph = batched_khop_graph.to(device)

            logits_dict = detector.model(
                batched_graph,
                batched_graph.ndata["feature"],
                batched_khop_graph,
                scen="train",
            )
            if output_level is not None:
                logits_dict = {
                    k: v for k, v in logits_dict.items() if k == output_level
                }

            detector.set_graph_node_weight(batched_graph)
            loss_ad, _loss_items = detector.get_loss(
                logits_dict=logits_dict,
                labels_dict=batched_labels_dict,
                phase="train",
                epoch=0,
            )
            loss_nsr = torch.zeros((), device=device)
            if detector.args.use_nsr:
                node_embeds = detector.model.get_node_embeddings(
                    batched_graph,
                    batched_graph.ndata["feature"],
                    batched_khop_graph,
                    detach=False,
                )
                if detector.use_nsr_multi_runtime:
                    graph_labels_batch = batched_labels_dict.get("graph_labels", None)
                    if graph_labels_batch is not None:
                        node_counts = batched_graph.batch_num_nodes()
                        masks = []
                        for cnt, gl in zip(
                            node_counts.tolist(), graph_labels_batch.tolist()
                        ):
                            is_normal = int(gl) == 0
                            masks.append(
                                torch.full(
                                    (cnt,),
                                    is_normal,
                                    dtype=torch.bool,
                                    device=device,
                                )
                            )
                        normal_graph_node_mask = torch.cat(masks)
                        if int(normal_graph_node_mask.sum().item()) >= 2:
                            relations, nsr_labels = (
                                detector.model.nsr_multi_module.sample_relations_from_normal_graphs(
                                    node_embeds,
                                    normal_graph_node_mask,
                                    batched_graph,
                                    batch_size=detector.args.nsr_batch_size,
                                    device=device,
                                )
                            )
                            if relations is not None:
                                loss_nsr = detector.model.nsr_multi_module.compute_nsr_loss(
                                    node_embeds, relations, nsr_labels
                                )
                elif "n" in detector.model.output_route or "node_labels" in batched_labels_dict:
                    node_labels = batched_labels_dict.get("node_labels")
                    if node_labels is not None and (
                        detector.is_single_graph
                        and hasattr(detector.model, "mask_dicts")
                        and "n" in detector.model.mask_dicts
                    ):
                        mask_indices = detector.model.mask_dicts["n"]["train"].to(
                            node_labels.device
                        )
                        normal_local = torch.where(node_labels == 0)[0]
                        if len(normal_local) >= 10:
                            normal_nodes_idx = mask_indices[normal_local]
                            other_nodes_idx = None
                            if (
                                hasattr(detector.dataset, "node_label_openset")
                                and hasattr(detector.dataset, "train_node_id_mapping")
                            ):
                                mapping = detector.dataset.train_node_id_mapping
                                sub_labels = detector.dataset.node_label_openset[mapping]
                                other_nodes_idx = torch.where(sub_labels == 1)[0].to(
                                    device
                                )
                            if other_nodes_idx is None or len(other_nodes_idx) == 0:
                                seen_local = torch.where(node_labels == 1)[0]
                                other_nodes_idx = mask_indices[seen_local]
                            relations, labels = detector.model.nsr_module.sample_relations(
                                normal_nodes_idx=normal_nodes_idx,
                                all_nodes_idx=torch.arange(
                                    batched_graph.num_nodes(), device=device
                                ),
                                graph=batched_graph,
                                batch_size=detector.args.nsr_batch_size,
                                device=device,
                                other_nodes_idx=other_nodes_idx,
                            )
                            if relations is not None:
                                loss_nsr = detector.model.nsr_module.compute_nsr_loss(
                                    node_embeds, relations, labels
                                )

            total_loss = loss_ad + detector.args.nsr_lambda * loss_nsr
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(detector.model.parameters(), max_norm=1.0)
            optimizer.step()
    finally:
        _restore_output_level(detector, saved)


def measure_level_train_time_seconds(
    detector, n_epochs: int, output_level: str | None = None, warmup_epochs: int = 1
) -> float:
    """Estimate wall-clock train time for one output level.

    Times one isolated train epoch (only that head's AD loss + shared NSR) and
    scales by the number of epochs the joint run actually trained. Weights are
    restored afterwards so detection checkpoints are unchanged.
    """

    import torch

    n_epochs = int(max(n_epochs, 0))
    if n_epochs <= 0:
        return 0.0

    device = detector.args.device
    backup = {k: v.detach().cpu().clone() for k, v in detector.model.state_dict().items()}
    optimizer = torch.optim.Adam(
        detector.model.parameters(),
        lr=detector.args.lr_ft,
        weight_decay=detector.args.l2,
    )
    try:
        for _ in range(max(int(warmup_epochs), 0)):
            _run_one_train_epoch(detector, output_level, optimizer)
        _cuda_sync(device)
        st = time.time()
        _run_one_train_epoch(detector, output_level, optimizer)
        _cuda_sync(device)
        epoch_secs = time.time() - st
        return float(epoch_secs) * n_epochs
    finally:
        detector.model.load_state_dict(backup)
        detector.model.to(device)


def collect_level_efficiency(detector, args, last_train_epochs: int, measure_train: bool):
    """Per-output-route efficiency dicts: {level: {AvgTrainTime, AvgInferTime, ...}}."""

    levels = list(detector.output_route)
    need_infer = bool(getattr(args, "report_avg_infer_time", False))
    need_params = bool(getattr(args, "report_num_params", False))
    need_mb = bool(getattr(args, "report_model_size_mb", False))
    need_train = bool(getattr(args, "report_avg_train_time", False))
    if not (need_infer or need_params or need_mb or need_train):
        return {}
    if len(levels) <= 1:
        return {}

    out = {}
    for level in levels:
        rec = {}
        if need_params or need_mb:
            n_p, mb = count_model_params_and_mb(detector.model, output_level=level)
            if need_params:
                rec["NumParams"] = int(n_p)
            if need_mb:
                rec["ModelSizeMB"] = float(mb)
        if need_infer:
            rec["AvgInferTime"] = float(
                measure_avg_infer_time_seconds(detector, output_level=level)
            )
        if need_train and measure_train:
            rec["AvgTrainTime"] = float(
                measure_level_train_time_seconds(
                    detector, n_epochs=last_train_epochs, output_level=level
                )
            )
        elif need_train:
            rec["AvgTrainTime"] = 0.0
        out[level] = rec
    return out


def _merge_level_efficiency(model_result, trial_level_eff, args):
    """Average per-level efficiency across trials into CSV columns like 'AvgInferTime Node'."""

    if not trial_level_eff:
        return
    levels = trial_level_eff[0].keys()
    keys = []
    if getattr(args, "report_avg_train_time", False):
        keys.append("AvgTrainTime")
    if getattr(args, "report_avg_infer_time", False):
        keys.append("AvgInferTime")
    if getattr(args, "report_num_params", False):
        keys.append("NumParams")
    if getattr(args, "report_model_size_mb", False):
        keys.append("ModelSizeMB")
    for level in levels:
        lname = NAME_MAP[level]
        for key in keys:
            vals = [
                rec[level][key]
                for rec in trial_level_eff
                if level in rec and key in rec[level]
            ]
            if not vals:
                continue
            mean_v = float(np.mean(vals))
            if key == "NumParams":
                model_result[f"{key} {lname}"] = int(round(mean_v))
            else:
                model_result[f"{key} {lname}"] = mean_v
            if key == "AvgTrainTime":
                print(
                    f" AvgTrainTime {lname}: {mean_v:.4f}s "
                    f"(isolated-head epoch × trained epochs, mean over {len(vals)} trials)"
                )
            elif key == "AvgInferTime":
                print(
                    f" AvgInferTime {lname}: {mean_v:.6f}s / graph "
                    f"(mean over {len(vals)} trials)"
                )
            elif key == "NumParams":
                print(f" NumParams {lname}: {int(round(mean_v))}")
            elif key == "ModelSizeMB":
                print(f" ModelSizeMB {lname}: {mean_v:.4f}")


def pretrain(model, train_dataloader, args):
    print("start pre-training..")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_step, gamma=args.decay_rate)

    max_epoch = args.epoch_pretrain
    epoch_iter = tqdm(range(max_epoch))
    device = args.device

    for epoch in epoch_iter:
        model.train()
        loss_list = []

        for batched_data in train_dataloader:
            batched_graph = batched_data
            batched_graph = batched_graph.to(device)
            loss, loss_dict = model(batched_graph, batched_graph.ndata["feature"])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_list.append(loss.item())

        if scheduler is not None:
            scheduler.step()

        train_loss = np.mean(loss_list)
        loss_dict["lr"] = get_current_lr(optimizer)

        print(f"# Epoch {epoch} \n\t train_loss: {train_loss:.4f} \n\t {loss_dict}")

    return model


def work(dataset: Dataset, kernel='gcn', cross_mode='ng2ng', args=None):
    """主工作流程"""
    time_cost = 0
    trial_train_times = {}
    pretrain_model_name = args.pretrain_model
    if '-' in kernel:
        encoder_type, decoder_type = kernel.split('-')
    else:
        encoder_type = kernel
        decoder_type = kernel
        if encoder_type == 'bwgnn':
            decoder_type = "gcn"
    encoder_name = kernel
    full_model_name = pretrain_model_name + '-' + encoder_name
    hop = args.khop
    dataset_name = dataset.name.replace('/', '.')

    print(f"preparing the dataset for {args.trials} trials")
    dataset.prepare_dataset(total_trials=args.trials)

    print(f"making the subpooling matrix")
    dataset.make_sp_matrix_graph_list(khop=hop, load_kg=(not args.force_remake_sp))

    ####################### pretrain model start
    pretrain_seed = 42
    set_seed(pretrain_seed)
    torch.cuda.empty_cache()

    in_dim = dataset.in_dim
    if args.pretrain_model == 'graphmae':
        pretrain_model = GraphMAE(
            in_dim=in_dim,
            hid_dim=args.hid_dim,
            num_layer=args.num_layer_pretrain,
            drop_ratio=args.dropout,
            act=args.act,
            norm=args.norm,
            residual=args.residual,
            mask_ratio=args.mask_ratio,
            encoder_type=encoder_type,
            decoder_type=decoder_type,
            replace_ratio=args.replace_ratio,
            conv_self_loop=bool(getattr(args, "conv_self_loop", False)),
        ).to(args.device)
    else:
        raise NotImplementedError

    full_model_name += '-' + decoder_type

    openset_tag = "_openset_improved" if args.open_set else ""
    model_path = f"../pretrained_models/{full_model_name}_{dataset_name}{openset_tag}_{args.epoch_pretrain}.pt"

    # ──────────────────────────────────────────────────────────────
    # e2e 模型存储路径（每个 trial 单独保存，互不干扰）
    # 命名包含 λ/α/batch/sampler/tag，避免超参扫描互相覆盖
    # ──────────────────────────────────────────────────────────────
    if args.use_nsr:
        nsr_tag = (
            f"_nsr{args.nsr_lambda}"
            f"_a{args.nsr_alpha}"
            f"_bs{args.nsr_batch_size}"
            f"_{getattr(args, 'nsr_sampler', 'auto')}"
        )
        # 仅在非默认时追加，保证旧命令的权重名不变
        if float(getattr(args, 'nsr_score_weight', 0.0) or 0.0) > 0:
            nsr_tag += f"_w{args.nsr_score_weight}"
        if float(getattr(args, 'nsr_head_lr_scale', 1.0) or 1.0) != 1.0:
            nsr_tag += f"_hlr{args.nsr_head_lr_scale}"
    else:
        nsr_tag = "_nonsr"
    extra_tag = f"_{args.tag}" if getattr(args, 'tag', '') else ""
    e2e_model_dir = "../pretrained_models/"
    e2e_model_prefix = (
        f"e2e_{full_model_name}_{dataset_name}"
        f"{openset_tag}{nsr_tag}{extra_tag}_{args.epoch_ft}"
    )

    # ── demo_mode 时直接加载已有预训练权重，完全跳过预训练过程 ──────────────
    if args.demo_mode:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"\n demo_mode 下未找到预训练权重文件: {model_path}\n"
                f"   请先用正常模式（不加 --demo_mode）完整运行一次以生成该文件。"
            )
        print(f"\n  [demo_mode] 跳过预训练，直接加载预训练权重: {model_path}")
        pretrain_model.load_state_dict(torch.load(model_path, map_location=args.device))
        print(f"  预训练权重加载完成\n")
    elif args.load_model == "":
        print(pretrain_model)

        if args.open_set:
            print("\n" + "=" * 80)
            print(" IMPROVED OPEN-SET MODE: NSR-Enhanced Detection")
            print("=" * 80 + "\n")

        pretrain_dataloader = dataset.get_pretrain_dataloaders(args.batch_size, trial_id=0)
        pretrain_model = pretrain(pretrain_model, pretrain_dataloader, args)

        print(f"model saved to {model_path}")
        if not os.path.exists('../pretrained_models/'):
            os.mkdir('../pretrained_models/')
        torch.save(pretrain_model.state_dict(), model_path)
        del pretrain_dataloader
    else:
        pretrain_model.load_state_dict(torch.load(model_path))

    torch.cuda.empty_cache()
    #######################  pretrain model end

    # ──────────────────────────────────────────────────────────────
    # Demo 模式：跳过所有训练，直接加载已保存的 e2e 权重并测试
    # 使用方法：在原始命令后追加 --demo_mode 即可
    # ──────────────────────────────────────────────────────────────
    if args.demo_mode:
        print("\n" + "=" * 80)
        print("  DEMO MODE: 跳过训练，直接加载已保存的模型进行测试展示")
        print("=" * 80)

        result_score_dict_list = []
        trial_infer_times = []
        trial_level_eff = []
        num_params_val = None
        model_size_mb_val = None
        need_infer = bool(getattr(args, "report_avg_infer_time", False))
        need_params = bool(getattr(args, "report_num_params", False))
        need_mb = bool(getattr(args, "report_model_size_mb", False))
        e2e_model = None

        for t in range(args.trials):
            e2e_ckpt_path = os.path.join(
                e2e_model_dir, f"{e2e_model_prefix}_trial{t}.pt"
            )
            if not os.path.exists(e2e_ckpt_path):
                print(f"\n Trial {t}: 未找到已保存的 e2e 模型权重: {e2e_ckpt_path}")
                print("   请先用正常模式（不加 --demo_mode）完整运行一次以保存模型，再使用 --demo_mode。\n")
                continue

            print(f"\nDataset {dataset_name}, Model {full_model_name}, Trial {t} [DEMO]")

            seed = seed_list[t]
            set_seed(seed)

            _, val_dataloader, test_dataloader = dataset.get_graph_and_sp_dataloaders(
                args.batch_size, trial_id=t
            )
            # train_dataloader 在 demo 模式下不使用，用 val 代替占位
            e2e_model = UnifyMLPDetector(
                pretrain_model, dataset,
                (val_dataloader, val_dataloader, test_dataloader),
                cross_mode=cross_mode, args=args
            )

            # 加载已保存的 e2e 权重
            e2e_model.model.load_state_dict(
                torch.load(e2e_ckpt_path, map_location=args.device)
            )
            print(f" 已加载 e2e 模型权重: {e2e_ckpt_path}")

            # 直接运行测试
            score_test = e2e_model._test(epoch=0, improvement=0)
            if score_test is not None:
                result_score_dict_list.append(score_test)

            if need_params or need_mb:
                num_params_val, model_size_mb_val = count_model_params_and_mb(
                    e2e_model.model
                )
            if need_infer:
                infer_t = measure_avg_infer_time_seconds(e2e_model)
                trial_infer_times.append(float(infer_t))
                print(f" trial {t} AvgInferTime (joint): {infer_t:.6f}s / graph")
            level_eff = collect_level_efficiency(
                e2e_model, args, last_train_epochs=0, measure_train=False
            )
            if level_eff:
                trial_level_eff.append(level_eff)
                for lv, rec in level_eff.items():
                    inf = rec.get("AvgInferTime")
                    n_p = rec.get("NumParams")
                    mb = rec.get("ModelSizeMB")
                    extra = []
                    if inf is not None:
                        extra.append(f"infer={inf:.6f}s/graph")
                    if n_p is not None:
                        extra.append(f"params={n_p}")
                    if mb is not None:
                        extra.append(f"size={mb:.4f}MB")
                    print(f" trial {t} [{NAME_MAP[lv]}] " + ", ".join(extra))

        # 构建结果字典（与正常模式完全一致）
        model_result = {
            'dataset name': dataset_name,
            'model_name': full_model_name,
            'cross mode': cross_mode,
            'use_nsr': args.use_nsr,
            'nsr_lambda': args.nsr_lambda,
            'nsr_alpha': args.nsr_alpha,
            'nsr_batch_size': args.nsr_batch_size,
            'nsr_sampler': getattr(args, 'nsr_sampler', 'auto'),
            'nsr_score_weight': getattr(args, 'nsr_score_weight', 0.0),
            'nsr_head_lr_scale': getattr(args, 'nsr_head_lr_scale', 1.0),
            'open_set': args.open_set,
            'tag': getattr(args, 'tag', ''),
        }
        if getattr(args, 'report_avg_train_time', False):
            model_result['AvgTrainTime'] = 0.0
            model_result['time cost'] = 0.0
        if need_infer and trial_infer_times:
            model_result['AvgInferTime'] = float(np.mean(trial_infer_times))
        if need_params and num_params_val is not None:
            model_result['NumParams'] = int(num_params_val)
        if need_mb and model_size_mb_val is not None:
            model_result['ModelSizeMB'] = float(model_size_mb_val)
        _merge_level_efficiency(model_result, trial_level_eff, args)

        if len(result_score_dict_list) > 0:
            if args.open_set:
                for eval_type in ['all', 'unseen']:
                    for k in e2e_model.output_route:
                        for metric in ['MacroF1', 'AUROC', 'AUPRC']:
                            metric_result_list = [d[eval_type][k][metric] for d in result_score_dict_list]
                            model_result[f'{metric} {NAME_MAP[k]} {eval_type} mean'] = np.mean(metric_result_list)
                            model_result[f'{metric} {NAME_MAP[k]} {eval_type} std'] = np.std(metric_result_list)
                            print(f"{eval_type} - {metric} - {NAME_MAP[k]}")
                            print(metric_result_list)
                            print("avg: ", np.mean(metric_result_list))
            else:
                for k in e2e_model.output_route:
                    for metric in ['MacroF1', 'AUROC', 'AUPRC']:
                        metric_result_list = [d[k][metric] for d in result_score_dict_list]
                        model_result[f'{metric} {NAME_MAP[k]} mean'] = np.mean(metric_result_list)
                        model_result[f'{metric} {NAME_MAP[k]} std'] = np.std(metric_result_list)
                        print(metric)
                        print(metric_result_list)
                        print("avg: ", np.mean(metric_result_list))

        return pandas.DataFrame(model_result, index=[0])

    # ──────────────────────────────────────────────────────────────
    # 正常训练模式（与原代码完全一致，仅追加 e2e 模型保存逻辑）
    # ──────────────────────────────────────────────────────────────
    result_score_dict_list = []
    score_test = None
    trial_infer_times = []
    trial_level_eff = []
    trial_level_train_times = {}
    num_params_val = None
    model_size_mb_val = None
    need_infer = bool(getattr(args, "report_avg_infer_time", False))
    need_params = bool(getattr(args, "report_num_params", False))
    need_mb = bool(getattr(args, "report_model_size_mb", False))

    for t in range(args.trials):
        print("Dataset {}, Model {}, Trial {}".format(dataset_name, full_model_name, t))
        pretrain_model.load_state_dict(torch.load(model_path))
        seed = seed_list[t]
        set_seed(seed)

        train_dataloader, val_dataloader, test_dataloader = dataset.get_graph_and_sp_dataloaders(
            args.batch_size, trial_id=t
        )

        e2e_model = UnifyMLPDetector(
            pretrain_model, dataset,
            (train_dataloader, val_dataloader, test_dataloader),
            cross_mode=cross_mode, args=args
        )

        ST = time.time()
        print(f"training...")
        score_test = e2e_model.train()
        if score_test is not None:
            result_score_dict_list.append(score_test)

        ED = time.time()
        trial_secs = ED - ST
        time_cost += trial_secs
        trial_train_times[t] = float(trial_secs)
        print(f" trial {t} train time: {trial_secs:.2f}s")

        # ── 新增：训练完毕后保存 e2e 模型权重 ──────────────────────
        if not os.path.exists(e2e_model_dir):
            os.makedirs(e2e_model_dir, exist_ok=True)
        e2e_ckpt_path = os.path.join(
            e2e_model_dir, f"{e2e_model_prefix}_trial{t}.pt"
        )
        torch.save(e2e_model.model.state_dict(), e2e_ckpt_path)
        print(f" e2e 模型权重已保存: {e2e_ckpt_path}")
        # ── 保存结束 ─────────────────────────────────────────────

        if need_params or need_mb:
            num_params_val, model_size_mb_val = count_model_params_and_mb(e2e_model.model)
        if need_infer:
            infer_t = measure_avg_infer_time_seconds(e2e_model)
            trial_infer_times.append(float(infer_t))
            print(f" trial {t} AvgInferTime (joint): {infer_t:.6f}s / graph")
        n_ep = int(getattr(e2e_model, "last_train_epochs", 0) or 0)
        level_eff = collect_level_efficiency(
            e2e_model, args, last_train_epochs=n_ep, measure_train=True
        )
        if level_eff:
            trial_level_eff.append(level_eff)
            trial_level_train_times[t] = {
                lv: float(rec.get("AvgTrainTime", 0.0)) for lv, rec in level_eff.items()
            }
            for lv, rec in level_eff.items():
                bits = []
                if "AvgTrainTime" in rec:
                    bits.append(f"train={rec['AvgTrainTime']:.2f}s")
                if "AvgInferTime" in rec:
                    bits.append(f"infer={rec['AvgInferTime']:.6f}s/graph")
                if "NumParams" in rec:
                    bits.append(f"params={rec['NumParams']}")
                if "ModelSizeMB" in rec:
                    bits.append(f"size={rec['ModelSizeMB']:.4f}MB")
                print(f" trial {t} [{NAME_MAP[lv]}] " + ", ".join(bits))

    # Persist per-trial detector train times for efficiency tables.
    if trial_train_times:
        times_payload = {
            "e2e_prefix": e2e_model_prefix,
            "avg_seconds": float(time_cost / max(args.trials, 1)),
            "per_trial_seconds": {
                str(k): float(v) for k, v in sorted(trial_train_times.items())
            },
        }
        if trial_level_train_times:
            per_level = {}
            for lv in next(iter(trial_level_train_times.values())).keys():
                per_trial = {
                    str(t): float(rec[lv])
                    for t, rec in sorted(trial_level_train_times.items())
                    if lv in rec
                }
                vals = list(per_trial.values())
                per_level[NAME_MAP[lv]] = {
                    "avg_seconds": float(sum(vals) / max(len(vals), 1)),
                    "per_trial_seconds": per_trial,
                }
            times_payload["per_level"] = per_level
        times_path = os.path.join(
            e2e_model_dir, f"{e2e_model_prefix}_train_times.json"
        )
        with open(times_path, "w", encoding="utf-8") as handle:
            json.dump(times_payload, handle, indent=2)
        print(f" train times saved: {times_path}")

    # 构建结果字典
    avg_train_time = time_cost / args.trials
    model_result = {
        'dataset name': dataset_name,
        'model_name': full_model_name,
        'cross mode': cross_mode,
        'use_nsr': args.use_nsr,
        'nsr_lambda': args.nsr_lambda,
        'nsr_alpha': args.nsr_alpha,
        'nsr_batch_size': args.nsr_batch_size,
        'nsr_sampler': getattr(args, 'nsr_sampler', 'auto'),
        'nsr_score_weight': getattr(args, 'nsr_score_weight', 0.0),
        'nsr_head_lr_scale': getattr(args, 'nsr_head_lr_scale', 1.0),
        'open_set': args.open_set,
        'tag': getattr(args, 'tag', ''),
    }
    # 效率指标仅在显式请求时写入检测结果 CSV
    if getattr(args, 'report_avg_train_time', False):
        model_result['AvgTrainTime'] = float(avg_train_time)
        model_result['time cost'] = float(avg_train_time)
        print(f" AvgTrainTime (joint): {avg_train_time:.4f}s (mean over {args.trials} trials)")
    if need_infer and trial_infer_times:
        avg_infer = float(np.mean(trial_infer_times))
        model_result['AvgInferTime'] = avg_infer
        print(f" AvgInferTime (joint): {avg_infer:.6f}s / graph (mean over {len(trial_infer_times)} trials)")
    if need_params and num_params_val is not None:
        model_result['NumParams'] = int(num_params_val)
        print(f" NumParams (joint): {num_params_val}")
    if need_mb and model_size_mb_val is not None:
        model_result['ModelSizeMB'] = float(model_size_mb_val)
        print(f" ModelSizeMB (joint): {model_size_mb_val:.4f}")
    _merge_level_efficiency(model_result, trial_level_eff, args)

    # 计算多次试验的平均结果
    if len(result_score_dict_list) > 0:
        if args.open_set:
            for eval_type in ['all', 'unseen']:
                for k in e2e_model.output_route:
                    for metric in ['MacroF1', 'AUROC', 'AUPRC']:
                        metric_result_list = [d[eval_type][k][metric] for d in result_score_dict_list]
                        model_result[f'{metric} {NAME_MAP[k]} {eval_type} mean'] = np.mean(metric_result_list)
                        model_result[f'{metric} {NAME_MAP[k]} {eval_type} std'] = np.std(metric_result_list)
                        print(f"{eval_type} - {metric} - {NAME_MAP[k]}")
                        print(metric_result_list)
                        print("avg: ", np.mean(metric_result_list))
        else:
            for k in e2e_model.output_route:
                for metric in ['MacroF1', 'AUROC', 'AUPRC']:
                    metric_result_list = [d[k][metric] for d in result_score_dict_list]
                    model_result[f'{metric} {NAME_MAP[k]} mean'] = np.mean(metric_result_list)
                    model_result[f'{metric} {NAME_MAP[k]} std'] = np.std(metric_result_list)
                    print(metric)
                    print(metric_result_list)
                    print("avg: ", np.mean(metric_result_list))

    model_result = pandas.DataFrame(model_result, index=[0])
    return model_result


def main():
    args = get_args()

    if args.open_set and args.use_nsr:
        print("\n" + "=" * 80)
        if args.demo_mode:
            print("  DEMO MODE ENABLED - 直接加载已训练模型展示结果")
        else:
            print(" IMPROVED OPEN-SET DETECTION - NORMAL PATTERNS ONLY")
        print("=" * 80)
        print(f"   NSR Lambda: {args.nsr_lambda}")
        print(f"   NSR Alpha: {args.nsr_alpha}")
        print(f"   NSR Batch Size: {args.nsr_batch_size}")
        if not args.demo_mode:
            print("-" * 80)
            print("   Core Idea: Learn ONLY normal patterns during training")
            print("   Detection: Samples far from normal patterns are anomalies")
            print("   Advantage: Can detect unseen anomaly types")
        print("=" * 80 + "\n")

    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "detect"))
    os.makedirs(results_dir, exist_ok=True)
    all_results_list = []

    if args.kernels is not None:
        kernels = args.kernels.split(',')
        print('All kernels: ', kernels)

    if args.datasets is not None:
        if '-' in args.datasets:
            st, ed = args.datasets.split('-')
            dataset_names = DATASETS[int(st):int(ed) + 1]
        else:
            dataset_names = []
            for ds in args.datasets.split(','):
                if ds in DATASETS:
                    dataset_names.append(ds)
                else:
                    try:
                        dataset_names.append(DATASETS[int(ds)])
                    except (ValueError, IndexError):
                        raise ValueError(f"数据集 '{ds}' 不存在于 DATASETS 列表中")
        print('All Datasets: ', dataset_names)

    if args.cross_modes is not None:
        cross_modes = args.cross_modes.split(',')
        print('All Cross_modes: ', cross_modes)

    if args.khop == 1:
        sp_type = "star+norm"
    elif args.khop == 2:
        sp_type = "convtree+norm"
    else:
        raise NotImplementedError

    _recipe_keys = (
        "residual", "conv_self_loop", "balance_classes", "raw_feature_skip",
        "balance_by_graph", "graph_stat_logit", "dropout", "l2", "nsr_score_weight",
        "normal_deviation",
    )
    _recipe_saved = {key: getattr(args, key) for key in _recipe_keys}

    for dataset_name in dataset_names:
        for key, value in _recipe_saved.items():
            setattr(args, key, value)
        apply_detection_recipe(args, dataset_name)
        print('Evaluating dataset: ', dataset_name)

        open_set_mode = args.open_set

        if dataset_name in ['weibo', 'reddit', 'amazon', 'yelp', 'tfinace',
                            'tolokers', 'questions', 'tfinance']:
            els_path = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', 'datasets', 'edge_labels',
                dataset_name + '-els',
            ))
            if not os.path.exists(els_path):
                if dataset_name == 'weibo':
                    hint = (
                        "Weibo 继续使用已有的 weibo-els，准备脚本默认不会重新下载，"
                        "以免覆盖当前论文使用的版本。"
                    )
                elif dataset_name in ('tfinance', 'tfinace'):
                    hint = (
                        "T-Finance 不是 PyG/DGL 内置数据。请把 BWGNN/GADBench 的 "
                        "tfinance 图放到 datasets/raw/tfinance 后，在项目根目录运行:\n"
                        "  python scripts/prepare_single_graph_datasets.py --datasets tfinance"
                    )
                else:
                    hint = (
                        "在项目根目录运行:\n"
                        f"  python scripts/prepare_single_graph_datasets.py --datasets {dataset_name}"
                    )
                raise FileNotFoundError(
                    f"未找到单图数据文件: {els_path}\n{hint}"
                )
            dataset = Dataset(dataset_name + '-els', prefix='../datasets/edge_labels/',
                              sp_type=sp_type, labels_have='ne', open_set=open_set_mode)
        elif dataset_name in ['uni-tsocial', 'mnist/dgl/mnist0', 'mnist/dgl/mnist1',
                              'bm/dgl/bm_mn_dgl', 'bm/dgl/bm_ms_dgl', 'bm/dgl/bm_mt_dgl']:
            dataset = Dataset(dataset_name, prefix='../datasets/unified/',
                              sp_type=sp_type, open_set=open_set_mode)
        elif dataset_name in ['mutag/dgl/mutag0']:
            dataset = Dataset(dataset_name, prefix='../datasets/unified/',
                              sp_type=sp_type, labels_have='ng', open_set=open_set_mode)
        elif dataset_name in (
            'mutagenicity/dgl/mutagenicity0',
            'nci1/dgl/nci1_0',
            'aids/dgl/aids0',
            'proteins/dgl/proteins0',
        ):
            data_path = os.path.abspath(os.path.join(
                os.path.dirname(__file__), '..', 'datasets', 'unified',
                dataset_name,
            ))
            if not os.path.exists(data_path):
                raise FileNotFoundError(
                    f"未找到多图数据文件: {data_path}\n"
                    "在项目根目录运行:\n"
                    "  python scripts/prepare_tu_multi_graph_datasets.py "
                    "--datasets mutagenicity,nci1,aids,proteins"
                )
            dataset = Dataset(dataset_name, prefix='../datasets/unified/',
                              sp_type=sp_type, labels_have='ng', open_set=open_set_mode)
        else:
            dataset = Dataset(dataset_name, open_set=open_set_mode)

        columns = ['name']
        results = pandas.DataFrame(columns=columns)

        for kernel in kernels:
            print('Evaluating model: ', args.pretrain_model + kernel)

            for cross_mode in cross_modes:
                model_result = work(dataset, kernel, cross_mode, args)
                results = pandas.concat([results, model_result])
                all_results_list.append(model_result)

            full_model_name = args.pretrain_model + '-' + kernel

            nsr_tag = (
                f".nsr_{args.nsr_lambda}_a{args.nsr_alpha}"
                f"_bs{args.nsr_batch_size}_{getattr(args, 'nsr_sampler', 'auto')}"
                if args.use_nsr else ".nonsr"
            )
            openset_tag = ".openset_improved" if args.open_set else ""
            demo_tag = ".demo" if args.demo_mode else ""

            save_file_name = (
                f"{args.tag}{nsr_tag}{openset_tag}{demo_tag}"
                f".{args.act_ft}.dataset_{dataset_name}"
                f".premodel_{full_model_name}.preepochs_{args.epoch_pretrain}"
                f".hop_{args.khop}.sp_type_{sp_type}.lr_ft_{args.lr_ft}"
                f".epochft_{args.epoch_ft}.wd_{args.l2}.crossmode_{cross_mode}"
                f".mlplayers_{args.stitch_mlp_layers}_{args.final_mlp_layers}"
                f".lossweights_{str(args.node_loss_weight) + '-' + str(args.edge_loss_weight) + '-' + str(args.graph_loss_weight)}"
            )

            save_results(results, save_file_name)
            print(results)

    if all_results_list:
        all_merged_results = pandas.concat(all_results_list, ignore_index=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = "demo" if args.demo_mode else "improved"
        csv_save_path = os.path.join(results_dir, f"all_results_{suffix}_{timestamp}.csv")
        all_merged_results.to_csv(csv_save_path, index=False, encoding='utf-8-sig')
        print(f"\n 所有实验的重要指标已汇总保存至: {csv_save_path}")


if __name__ == "__main__":
    main()