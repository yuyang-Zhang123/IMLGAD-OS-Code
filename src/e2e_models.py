"""
严格按照论文实现的端到端模型

核心改进:
1. NSR损失严格按照论文Equation 6实现
2. 关系采样按照论文Section 3.3实现
3. 训练流程按照论文Algorithm 1实现

[MUTAG改进 修复C]: get_loss 中对多图开放集（is_multi_graph_openset）
  使用标准 BCE 代替 Focal Loss。Focal Loss 的 hard-example mining 在
  batch_size=4 的小样本场景下梯度高度集中，训练曲线抖动；BCE 更稳健。
  weibo 等单图数据集继续沿用原 Focal Loss 逻辑，完全不受影响。

[MUTAG改进 修复E]: _validate 中对多图开放集采用 AUROC*0.6 + MacroF1*0.4
  的综合得分作为早停依据，避免小数据集单一 AUROC 方差过大导致早停过早。
  单图数据集仍使用原来的 args.metric 单一指标，完全不受影响。

[MUTAG改进 修复F]: NSRMultiModule 按图内采样（见 predictors.py），本文件仅
  降低多图 NSR 触发阈值，并统计采样成功率；不改动 Weibo / NSRModule 路径。
"""

from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from torch.autograd import Variable
from torch.optim.lr_scheduler import StepLR
from utils import *
from predictors import *
from Pareto_fn import pareto_fn
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import pprint
import dgl


def get_best_f1(labels, probs):
    best_f1, best_thre = 0, 0
    unique_probs = np.unique(probs)
    # 当样本数较少时，用预测概率唯一值的中点作为候选阈值，
    # 精确覆盖每个真正的分割点，避免粗粒度扫描掩盖trial间的微小差异
    if len(unique_probs) <= 50:
        # 用相邻唯一概率值的中点作为阈值候选
        if len(unique_probs) > 1:
            thresholds = (unique_probs[:-1] + unique_probs[1:]) / 2
        else:
            thresholds = unique_probs
    else:
        thresholds = np.linspace(0.05, 0.95, 19)
    for thres in thresholds:
        preds = np.zeros_like(labels)
        preds[probs > thres] = 1
        mf1 = f1_score(labels, preds, average='macro')
        if mf1 > best_f1:
            best_f1 = mf1
            best_thre = thres
    return best_f1, best_thre


LABEL_DICT_KEYS = {
    'n': "node_labels",
    'e': 'edge_labels',
    'g': 'graph_labels',
}


def _balanced_class_weight(label_list):
    """sklearn-style balanced weights, indexed by class id 0 and 1."""

    parts = []
    for item in label_list:
        if item is None:
            continue
        if not torch.is_tensor(item):
            item = torch.tensor(item)
        parts.append(item.view(-1).long().cpu())
    if not parts:
        return torch.tensor([1.0, 1.0])
    labels = torch.cat(parts)
    labels = labels[labels >= 0].clamp(max=1)
    n_pos = labels.eq(1).sum().clamp(min=1).float()
    n_neg = labels.eq(0).sum().clamp(min=1).float()
    total = n_pos + n_neg
    return torch.stack([total / (2.0 * n_neg), total / (2.0 * n_pos)])


class UnifyMLPDetector(object):
    def __init__(self, pretrain_model, dataset, dataloaders, cross_mode, args):
        self.args = args
        self.train_dataloader = dataloaders[0]
        self.val_dataloader = dataloaders[1]
        self.test_dataloader = dataloaders[2]

        input_route, output_route = cross_mode.split('2')
        self.input_route = [c for c in input_route]
        self.output_route = [c for c in output_route]

        # 判断是否为多图开放集模式（如MUTAG）
        self.is_multi_graph_openset = (
            args.open_set
            and not dataset.is_single_graph
            and hasattr(dataset, 'graph_label_openset')
        )

        # NSR sampler 选择（消融用）:
        #   auto    -> 多图用 NSRMultiModule(按图内采样)，单图用 NSRModule（默认）
        #   multi   -> 强制 NSRMultiModule（需多图开放集；按图内采样）
        #   vanilla -> 强制论文 NSRModule（多图上仍为跨 batch 混采，作消融弱基线）
        nsr_sampler = getattr(args, 'nsr_sampler', 'auto')
        if not args.use_nsr:
            use_nsr_for_single = False
            use_nsr_multi = False
        elif nsr_sampler == 'vanilla':
            use_nsr_for_single = True
            use_nsr_multi = False
        elif nsr_sampler == 'multi':
            if not self.is_multi_graph_openset:
                print(" Warning: --nsr_sampler multi requires multi-graph open-set; "
                      "falling back to NSRModule.")
                use_nsr_for_single = True
                use_nsr_multi = False
            else:
                use_nsr_for_single = False
                use_nsr_multi = True
        else:  # auto
            use_nsr_for_single = not self.is_multi_graph_openset
            use_nsr_multi = self.is_multi_graph_openset

        self.use_nsr_multi_runtime = use_nsr_multi
        self.nsr_sampler = nsr_sampler

        self.model = UNIMLP_E2E(
            in_feats=pretrain_model.in_dim,
            embed_dims=pretrain_model.embed_dim,
            khop=args.khop,
            activation=args.act_ft,
            graph_batch_num=args.batch_size,
            stitch_mlp_layers=args.stitch_mlp_layers,
            final_mlp_layers=args.final_mlp_layers,
            pretrain_model=pretrain_model,
            output_route=output_route,
            input_route=input_route,
            dropout_rate=args.dropout,
            use_nsr=use_nsr_for_single,
            use_nsr_multi=use_nsr_multi,
            nsr_alpha=args.nsr_alpha,
            multi_graph_openset=self.is_multi_graph_openset,
            raw_feature_skip=bool(getattr(args, "raw_feature_skip", False)),
            graph_stat_logit=bool(getattr(args, "graph_stat_logit", False)),
            normal_deviation=bool(getattr(args, "normal_deviation", False)),
        ).to(args.device)

        # [修复H] 推理期结构正常性融合权重（仅多图 + NSRMulti 生效）
        self.nsr_score_weight = float(getattr(args, 'nsr_score_weight', 0.0) or 0.0)
        self.use_struct_score = (
            self.is_multi_graph_openset
            and use_nsr_multi
            and self.nsr_score_weight > 0
        )

        if args.open_set:
            mode_str = "Multi-Graph (MUTAG-style)" if self.is_multi_graph_openset else "Single-Graph (weibo-style)"
            nsr_mode = 'NSRMultiModule' if use_nsr_multi else (
                'NSRModule' if args.use_nsr else 'disabled')
            print(f'\n{"=" * 60}')
            print(f"   Open-set GAD - {mode_str}")
            print(f"   NSR enabled: {args.use_nsr}")
            print(f"   NSR sampler: {nsr_sampler} -> {nsr_mode}")
            print(f"   Lambda (λ): {args.nsr_lambda}")
            print(f"   Alpha (α): {args.nsr_alpha}")
            print(f"   NSR Batch Size: {args.nsr_batch_size}")
            print(f"   NSR grads through ψ: ENABLED (no detach)")
            if self.is_multi_graph_openset:
                print(f"   [MUTAG Fix C] Loss: BCE (not Focal) for small multi-graph batches")
                print(f"   [MUTAG Fix E] Val score: AUROC*0.6 + MacroF1*0.4 composite")
                print(f"   [MUTAG Fix F] NSRMulti: per-graph relation sampling (no cross-graph α)")
                print(f"   [MUTAG Fix G] NSR applied on shared projection ψ' (next to the heads)")
                print(f"   [MUTAG Fix H] Struct-normality fusion weight: {self.nsr_score_weight} "
                      f"({'ON' if self.use_struct_score else 'OFF'})")
                print(f"   [MUTAG Fix I] NSR head LR scale: "
                      f"{getattr(args, 'nsr_head_lr_scale', 1.0)}")
            print(f'{"=" * 60}\n')

        # ---- 损失权重计算（多图开放集需要clamp后再算）----
        self.loss_weight_dict = {}
        if 'n' in self.output_route:
            if self.is_multi_graph_openset:
                # 用 clamp(max=1) 后的标签，避免 unseen(=2) 影响权重
                node_labels_clamped = [l.clamp(max=1) for l in dataset.node_label]
                node_ab_count = sum([x.sum() for x in node_labels_clamped])
                node_total_count = sum(x.shape[0] for x in node_labels_clamped)
            else:
                node_ab_count = sum([x.sum() for x in dataset.node_label])
                node_total_count = sum(x.shape[0] for x in dataset.node_label)
            self.loss_weight_dict['n'] = (
                1 / (node_ab_count / node_total_count + 1e-8),
                args.node_loss_weight
            )
        if 'e' in self.output_route:
            edge_ab_count = sum([x.sum() for x in dataset.edge_label])
            edge_total_count = sum(x.shape[0] for x in dataset.edge_label)
            self.loss_weight_dict['e'] = (
                1 / (edge_ab_count / edge_total_count + 1e-8),
                args.edge_loss_weight
            )
        if 'g' in self.output_route:
            if self.is_multi_graph_openset:
                # clamp(max=1) 避免 unseen(=2) 影响权重
                gl = dataset.graph_label_openset.clamp(max=1).float()
            else:
                gl = dataset.graph_label.float() if hasattr(dataset.graph_label, 'float') else torch.tensor(dataset.graph_label).float()
            graph_ab_count = gl.sum()
            graph_total_count = gl.shape[0]
            self.loss_weight_dict['g'] = (
                1 / (graph_ab_count / graph_total_count + 1e-8),
                args.graph_loss_weight
            )

        self.balance_classes = bool(getattr(args, "balance_classes", False))
        self.class_weight_dict = {}
        if self.balance_classes:
            if 'n' in self.output_route:
                node_for_weight = dataset.node_label
                if self.is_multi_graph_openset:
                    node_for_weight = [t.clamp(max=1) for t in node_for_weight]
                self.class_weight_dict['n'] = _balanced_class_weight(node_for_weight)
            if 'e' in self.output_route and dataset.edge_label:
                self.class_weight_dict['e'] = _balanced_class_weight(dataset.edge_label)
            if 'g' in self.output_route:
                if self.is_multi_graph_openset:
                    graph_for_weight = [dataset.graph_label_openset.clamp(max=1)]
                else:
                    graph_for_weight = [dataset.graph_label]
                self.class_weight_dict['g'] = _balanced_class_weight(graph_for_weight)
            print(f"   [recipe] Class-balanced CE weights: "
                  + ", ".join(f"{k}={v.tolist()}" for k, v in self.class_weight_dict.items()))

        self._batch_node_weight = None

        self.is_single_graph = False
        if dataset.is_single_graph:
            mask_dicts = {}
            self.is_single_graph = True
            if 'n' in self.output_route:
                mask_dicts['n'] = {
                    'train': dataset.train_mask_node_cur.to(args.device),
                    'val': dataset.val_mask_node_cur.to(args.device),
                    'test': dataset.test_mask_node_cur.to(args.device),
                }
            if 'e' in self.output_route:
                mask_dicts['e'] = {
                    'train': dataset.train_mask_edge_cur.to(args.device),
                    'val': dataset.val_mask_edge_cur.to(args.device),
                    'test': dataset.test_mask_edge_cur.to(args.device),
                }
            if 'g' in self.output_route:
                raise NotImplementedError

            self.model.mask_dicts = mask_dicts
            self.model.single_graph = True

        self.best_score = -1
        self.patience_knt = 0
        self.open_set = args.open_set
        self.dataset = dataset
        self.last_train_epochs = 0

    def get_probs(self, logits_dict):
        """将logits转换为概率"""
        probs_dict = {}
        for k in logits_dict:
            probs = F.softmax(logits_dict[k], dim=1)[:, 1]
            probs_dict[k] = probs
        return probs_dict

    def _structural_scores(self, batched_graph, batched_khop_graph):
        """[修复H] 取 batch 的结构偏离度（node 级 / graph 级），越大越异常。"""
        node_embeds = self.model.get_node_embeddings(
            batched_graph,
            batched_graph.ndata['feature'],
            batched_khop_graph,
            detach=True,
        )
        return self.model.nsr_multi_module.structural_anomaly_scores(
            node_embeds, batched_graph)

    @staticmethod
    def _rank01(x):
        """把分数映射为 [0,1] 上的秩，消除两路分数量纲差异。

        在 CPU 上计算：deterministic 模式下 CUDA 的 index_put_ 会报错，
        且这里只在评估阶段对几十~几千个分数排序，开销可忽略。
        """
        x = x.detach().cpu().float()
        n = x.numel()
        if n < 2:
            return torch.zeros_like(x)
        order = torch.argsort(x)
        ranks = torch.empty_like(x)
        ranks[order] = torch.arange(n, dtype=x.dtype)
        return ranks / float(n - 1)

    def _fuse_structural(self, probs_dict, struct_dict):
        """按秩融合 AD 概率与 NSR 结构偏离度。

        p = (1-w) * rank(p_AD) + w * rank(structural deviation)

        结构分只由正常图结构训练而来，对 unseen 异常类型不依赖，因此融合能
        显著改善开放集指标；w=0 时完全退化为原 AD 概率（可作为“仅正则”消融）。
        """
        if not self.use_struct_score:
            return probs_dict
        w = self.nsr_score_weight
        fused = {}
        for k in probs_dict:
            s_list = struct_dict.get(k) or []
            if not s_list:
                fused[k] = probs_dict[k]
                continue
            s = torch.cat([t.detach().cpu().float() for t in s_list])
            if s.numel() != probs_dict[k].numel():
                print(f"  Warning: struct score size mismatch for '{k}' "
                      f"({s.numel()} vs {probs_dict[k].numel()}), fusion skipped.")
                fused[k] = probs_dict[k]
                continue
            fused[k] = (1.0 - w) * self._rank01(probs_dict[k]) + w * self._rank01(s)
        return fused

    def eval(self, labels_dict, probs_dict, eval_type='all'):
        """评估模型性能"""
        score_dict = {}

        for k in self.output_route:
            labels = labels_dict[k].cpu().numpy()
            probs = probs_dict[k].cpu().numpy()

            if self.open_set:
                if eval_type == 'all':
                    binary_labels = (labels > 0).astype(int)
                    valid_mask = (labels >= 0)
                elif eval_type == 'unseen':
                    binary_labels = (labels == 2).astype(int)
                    valid_mask = (labels == 0) | (labels == 2)
                else:
                    raise ValueError(f"Unknown eval_type: {eval_type}")

                labels = binary_labels[valid_mask]
                probs = probs[valid_mask]

            if len(labels) < 2 or len(np.unique(labels)) < 2:
                print(f"Warning: Not enough samples for {k} in {eval_type} evaluation")
                score_dict[k] = {'AUROC': 0.0, 'AUPRC': 0.0, 'MacroF1': 0.0}
                continue

            try:
                auroc = roc_auc_score(labels, probs)
                auprc = average_precision_score(labels, probs)
                macro_f1, _ = get_best_f1(labels, probs)
                score_dict[k] = {'AUROC': auroc, 'AUPRC': auprc, 'MacroF1': macro_f1}
            except Exception as e:
                print(f"Error computing metrics for {k} in {eval_type}: {e}")
                score_dict[k] = {'AUROC': 0.0, 'AUPRC': 0.0, 'MacroF1': 0.0}

        return score_dict

    def _fit_normal_deviation(self):
        """Fit Reddit's normal-feature center on the current trial's train nodes.

        Seen and unseen banned users deviate from normal users in different
        directions, so the center is estimated from normal training nodes
        only. The buffers travel with the checkpoint and are not refit at
        explanation time.
        """

        if not getattr(self.model, "normal_deviation", False):
            return
        dataset = self.dataset
        if not getattr(dataset, "graph_list_pretrain", None):
            raise RuntimeError(
                "Reddit normal-deviation scoring requires --open_set, "
                "so unseen banned users stay out of the training graph."
            )
        graph = dataset.graph_list_pretrain[0]
        local = dataset.train_mask_node_cur.long().cpu()
        mapping = dataset.train_node_id_mapping.long().cpu()
        openset = dataset.node_label_openset.detach().cpu()[mapping]
        normal_local = local[openset[local] == 0]
        self.model.fit_normal_deviation(graph.ndata["feature"], normal_local)
        print(
            f"   [recipe] Normal-deviation stats fit on "
            f"{int(normal_local.numel())} Reddit training normal nodes"
        )

    def set_graph_node_weight(self, batched_graph):
        """Give every graph the same total node-loss mass.

        PROTEINS ranges from 4 to 620 nodes. A flat mean lets the largest
        graphs decide the node head. Weibo is a single graph and does not
        set balance_by_graph, so this stays a no-op there.
        """

        self._batch_node_weight = None
        if not bool(getattr(self.args, "balance_by_graph", False)):
            return
        if not hasattr(batched_graph, "batch_num_nodes"):
            return
        counts = batched_graph.batch_num_nodes().to(batched_graph.device).long()
        if counts.numel() == 0:
            return
        per_graph = 1.0 / counts.float().clamp(min=1)
        self._batch_node_weight = torch.repeat_interleave(per_graph, counts)

    def get_loss(self, logits_dict={}, labels_dict={}, phase='train', epoch=0):
        """
        计算损失 (论文 Equation 6的第一项: LAD)

        这是标准的监督异常检测损失

        [修复C] 多图开放集（如MUTAG）使用标准 BCE 代替 Focal Loss：
          Focal Loss 在 batch_size=4 的小样本场景下，pt 统计噪声大，
          focal_weight 极端化，梯度高度集中于少数样本，训练不稳定。
          BCE 对小样本更鲁棒。weibo 等单图数据集完全不受影响。
        """
        loss_items_dict = {'n': 0, 'e': 0, 'g': 0}
        loss_list = []
        w_list = []
        c_list = []

        for o_r in logits_dict:
            labels = labels_dict[LABEL_DICT_KEYS[o_r]]
            logits = logits_dict[o_r]

            if self.open_set and phase == 'train':
                # 确保训练时没有unseen标签泄露
                # 多图开放集中训练标签已经在split时clamp(max=1)，正常不会有==2的情况
                # 单图开放集中严格assert
                if not self.is_multi_graph_openset:
                    assert (labels == 2).sum() == 0, " LEAK: Unseen labels found in training!"

            if self.open_set:
                labels_binary = (labels > 0).long()
            else:
                labels_binary = labels

            if len(labels_binary) == 0:
                continue

            # [修复C/NSR] 开放集 + NSR 时统一用 BCE：
            # Focal 的 hard-mining 会与正常结构正则抢梯度，削弱 NSR 对 ψ 的约束；
            # NSReg 原文 AD 项也是 BCE/CE。闭集或无 NSR 的单图仍可用 Focal。
            class_weight = None
            if self.balance_classes and o_r in self.class_weight_dict:
                class_weight = self.class_weight_dict[o_r].to(logits.device)
            node_weight = None
            if (
                o_r == "n"
                and self._batch_node_weight is not None
                and self._batch_node_weight.numel() == logits.shape[0]
            ):
                node_weight = self._batch_node_weight.to(logits.device)

            if self.is_multi_graph_openset or (self.open_set and self.args.use_nsr):
                if node_weight is None:
                    loss = F.cross_entropy(logits, labels_binary, weight=class_weight)
                else:
                    per_node = F.cross_entropy(
                        logits, labels_binary, weight=class_weight, reduction="none",
                    )
                    loss = (per_node * node_weight).sum() / node_weight.sum().clamp(min=1e-8)
            else:
                # 原 Focal Loss 逻辑（闭集 / 无 NSR 单图）
                ce_loss = F.cross_entropy(logits, labels_binary, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_weight = (1 - pt) ** 2
                loss = (focal_weight * ce_loss).mean()

            if loss.isnan() or loss.isinf():
                continue

            # 应用任务权重
            pos_weight, task_weight = self.loss_weight_dict[o_r]
            loss = loss * task_weight

            loss_list.append(loss)
            w_list.append(task_weight)
            c_list.append(task_weight)
            loss_items_dict[o_r] = loss.item()

        if not loss_list:
            return torch.tensor(0.0, device=self.args.device, requires_grad=True), loss_items_dict

        # 多任务损失聚合
        if len(loss_list) > 1:
            total_loss = sum(loss_list)
        else:
            total_loss = loss_list[0]

        return total_loss, loss_items_dict

    def train(self):
        """
        训练流程 (论文 Algorithm 1)

        关键步骤:
        1. 采样训练节点V (包含正常和seen异常)
        2. 采样关系R (仅从正常节点生成)
        3. 计算LAD损失并更新η
        4. 计算LNSR损失并更新NSR模块
        5. 联合损失更新ψ (共享的表示学习器)
        """
        print(f"\n{'=' * 80}")
        print(f"Training starts - Paper NSReg Implementation")
        print(f"{'=' * 80}\n")
        self._fit_normal_deviation()

        # [修复I] 关系头单独设学习率（对应 NSReg 的 lbl_lr 与 lr 分离）。
        # 关系头容量足够大时会“自己把关系标签解释掉”，留给 ψ' 的梯度趋近于 0，
        # NSR 就退化成只训练一个旁支头。压低关系头 LR 迫使 ψ' 承担正则约束。
        # 仅在多图 NSRMulti 下构造第二个参数组；weibo 路径参数组与原来等价。
        head_params = []
        if self.args.use_nsr and self.use_nsr_multi_runtime:
            head_params = list(self.model.nsr_multi_module.parameters())
        head_ids = {id(p) for p in head_params}
        base_params = [p for p in self.model.parameters() if id(p) not in head_ids]

        param_groups = [{'params': base_params, 'lr': self.args.lr_ft}]
        if head_params:
            head_scale = float(getattr(self.args, 'nsr_head_lr_scale', 1.0) or 1.0)
            param_groups.append({
                'params': head_params,
                'lr': self.args.lr_ft * head_scale,
            })

        optimizer = torch.optim.Adam(
            param_groups,
            lr=self.args.lr_ft,
            weight_decay=self.args.l2
        )

        scheduler = StepLR(
            optimizer,
            step_size=self.args.decay_step,
            gamma=self.args.decay_rate
        )

        warmup_epochs = 10
        no_improve_count = 0
        best_model_state = None
        score_test = None
        self.last_train_epochs = 0

        for epoch in range(self.args.epoch_ft):
            self.model.train()
            epoch_losses = []
            epoch_nsr_losses = []
            nsr_attempts = 0
            nsr_hit = 0

            for batched_data in self.train_dataloader:
                batched_graph, batched_labels_dict, batched_khop_graph = batched_data
                batched_graph = batched_graph.to(self.args.device)
                for k, v in batched_labels_dict.items():
                    batched_labels_dict[k] = v.to(self.args.device)
                batched_khop_graph = batched_khop_graph.to(self.args.device)

                # ============ Step 1: 计算LAD损失 (论文 Equation 6 第一项) ============
                logits_dict = self.model(batched_graph, batched_graph.ndata['feature'],
                                         batched_khop_graph, scen='train')

                self.set_graph_node_weight(batched_graph)
                loss_ad, loss_items = self.get_loss(
                    logits_dict=logits_dict,
                    labels_dict=batched_labels_dict,
                    phase='train',
                    epoch=epoch
                )

                # ============ Step 2: 计算LNSR损失 (论文 Equation 6 第二项) ============
                # L_NSR 必须对共享表示 ψ 反传（get_node_embeddings detach=False）
                loss_nsr = torch.zeros((), device=self.args.device)

                if self.args.use_nsr:
                    node_embeds = self.model.get_node_embeddings(
                        batched_graph,
                        batched_graph.ndata['feature'],
                        batched_khop_graph,
                        detach=False,
                    )

                    if self.use_nsr_multi_runtime:
                        # ===== NSRMultiModule: 按图内采样（修复F）=====
                        graph_labels_batch = batched_labels_dict.get('graph_labels', None)
                        if graph_labels_batch is not None:
                            node_counts = batched_graph.batch_num_nodes()
                            masks = []
                            for cnt, gl in zip(node_counts.tolist(),
                                               graph_labels_batch.tolist()):
                                # 训练标签已 clamp：0=正常图，>0=seen 异常图
                                is_normal = (int(gl) == 0)
                                masks.append(torch.full(
                                    (cnt,), is_normal, dtype=torch.bool,
                                    device=self.args.device))
                            normal_graph_node_mask = torch.cat(masks)

                            # 至少一张正常图且节点数≥2 即可尝试图内采样
                            n_normal_nodes = int(normal_graph_node_mask.sum().item())
                            if n_normal_nodes >= 2:
                                relations, nsr_labels = \
                                    self.model.nsr_multi_module.sample_relations_from_normal_graphs(
                                        node_embeds,
                                        normal_graph_node_mask,
                                        batched_graph,
                                        batch_size=self.args.nsr_batch_size,
                                        device=self.args.device
                                    )
                                if relations is not None:
                                    loss_nsr = self.model.nsr_multi_module.compute_nsr_loss(
                                        node_embeds, relations, nsr_labels)
                                    nsr_hit += 1
                            nsr_attempts += 1

                    else:
                        # ===== 论文 NSRModule（Weibo 默认 / --nsr_sampler vanilla）=====
                        if 'n' in self.output_route or 'node_labels' in batched_labels_dict:
                            node_labels = batched_labels_dict['node_labels']

                            if (self.is_single_graph
                                    and hasattr(self.model, 'mask_dicts')
                                    and 'n' in self.model.mask_dicts):
                                # Weibo 开放集关键修复:
                                #   V_n = train-mask 正常节点
                                #   other = 训练子图中的 seen 异常（label=1）
                                # 旧实现用 all_nodes - normals，会把 val/test 正常节点
                                # 标成 normality=0，抵消 R(n,u,n) 的正常结构信号。
                                mask_indices = self.model.mask_dicts['n']['train'].to(
                                    node_labels.device
                                )
                                normal_local = torch.where(node_labels == 0)[0]
                                if len(normal_local) >= 10:
                                    normal_nodes_idx = mask_indices[normal_local]

                                    other_nodes_idx = None
                                    if (hasattr(self.dataset, 'node_label_openset')
                                            and hasattr(self.dataset, 'train_node_id_mapping')):
                                        mapping = self.dataset.train_node_id_mapping
                                        # mapping: subgraph local id -> original nid
                                        sub_labels = self.dataset.node_label_openset[mapping]
                                        other_nodes_idx = torch.where(sub_labels == 1)[0].to(
                                            self.args.device
                                        )
                                    if other_nodes_idx is None or len(other_nodes_idx) == 0:
                                        # 回退: 仅用当前 train-mask 中的 seen 异常
                                        seen_local = torch.where(node_labels == 1)[0]
                                        other_nodes_idx = mask_indices[seen_local]

                                    relations, labels = self.model.nsr_module.sample_relations(
                                        normal_nodes_idx=normal_nodes_idx,
                                        all_nodes_idx=torch.arange(
                                            batched_graph.num_nodes(),
                                            device=self.args.device,
                                        ),
                                        graph=batched_graph,
                                        batch_size=self.args.nsr_batch_size,
                                        device=self.args.device,
                                        other_nodes_idx=other_nodes_idx,
                                    )
                                    if relations is not None:
                                        loss_nsr = self.model.nsr_module.compute_nsr_loss(
                                            node_embeds, relations, labels
                                        )
                            else:
                                # 多图 vanilla: 正常节点 label=0，其它=异常图节点
                                if node_labels.numel() == node_embeds.shape[0]:
                                    normal_nodes_idx = torch.where(node_labels == 0)[0]
                                    other_nodes_idx = torch.where(node_labels > 0)[0]
                                    min_normal = 4 if self.is_multi_graph_openset else 10
                                    if len(normal_nodes_idx) >= min_normal:
                                        relations, labels = self.model.nsr_module.sample_relations(
                                            normal_nodes_idx=normal_nodes_idx,
                                            all_nodes_idx=torch.arange(
                                                node_embeds.shape[0],
                                                device=self.args.device,
                                            ),
                                            graph=batched_graph,
                                            batch_size=self.args.nsr_batch_size,
                                            device=self.args.device,
                                            other_nodes_idx=other_nodes_idx,
                                        )
                                        if relations is not None:
                                            loss_nsr = self.model.nsr_module.compute_nsr_loss(
                                                node_embeds, relations, labels
                                            )

                # ============ Step 3: 联合优化 (论文 Equation 6) ============
                # L = LAD + λ * LNSR  （同时更新 η、NSR 头、以及共享 ψ）
                total_loss = loss_ad + self.args.nsr_lambda * loss_nsr
                if (
                    getattr(self.model, "normal_deviation", False)
                    and not total_loss.requires_grad
                ):
                    # Reddit deviation logits are a fixed function of the
                    # features. Keep backward well-typed when NSR contributes
                    # no gradient either; the anchor term is exactly zero.
                    anchor = next(p for p in self.model.parameters() if p.requires_grad)
                    total_loss = total_loss + anchor.sum() * 0.0

                optimizer.zero_grad()
                total_loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()

                epoch_losses.append(loss_ad.item())
                if self.args.use_nsr:
                    epoch_nsr_losses.append(float(loss_nsr.detach().item()))

            if scheduler is not None:
                scheduler.step()

            self.last_train_epochs = epoch + 1

            # 打印训练信息
            avg_loss = np.mean(epoch_losses) if epoch_losses else 0
            avg_nsr_loss = np.mean(epoch_nsr_losses) if epoch_nsr_losses else 0

            print(f"Epoch {epoch:3d} | "
                  f"LAD Loss: {avg_loss:.4f} | "
                  f"NSR Loss: {avg_nsr_loss:.4f} | "
                  f"Total: {avg_loss + self.args.nsr_lambda * avg_nsr_loss:.4f}")
            if self.args.use_nsr and self.use_nsr_multi_runtime and nsr_attempts > 0:
                hit_rate = nsr_hit / max(nsr_attempts, 1)
                print(f"  NSRMulti sample hit-rate: {hit_rate:.2%} "
                      f"({nsr_hit}/{nsr_attempts} batches)")
            if self.args.use_nsr and avg_nsr_loss < 1e-8:
                print("  Warning: NSR loss ≈ 0 — relation sampling may have failed this epoch.")

            # 验证和早停
            if epoch % 5 == 0 or epoch >= warmup_epochs:
                score_val = self._validate(epoch)

                improvement = score_val - self.best_score

                if improvement > 0:
                    self.best_score = score_val
                    no_improve_count = 0
                    best_model_state = {k: v.cpu().clone()
                                        for k, v in self.model.state_dict().items()}
                    score_test = self._test(epoch, improvement)
                else:
                    no_improve_count += 1
                    if epoch >= warmup_epochs and no_improve_count > self.args.patience:
                        print(f"\n{'=' * 60}")
                        print(f"Early stopping at epoch {epoch}")
                        print(f"Best validation score: {self.best_score:.4f}")
                        print(f"{'=' * 60}\n")

                        if best_model_state is not None:
                            self.model.load_state_dict(best_model_state)
                        break

        # 加载最佳模型
        if best_model_state is not None and no_improve_count <= self.args.patience:
            self.model.load_state_dict(best_model_state)

        return score_test

    def _validate(self, epoch):
        """
        验证

        [修复E] 多图开放集（如MUTAG）采用综合得分 AUROC*0.6 + MacroF1*0.4 作为
        早停依据。理由：MUTAG 测试集规模小，单一 AUROC 方差大，容易在局部最优点
        附近振荡，导致过早触发早停或保存了并非最优的模型权重。综合两个互补指标
        使早停信号更稳健。
        单图数据集（weibo 等）继续沿用原来的 args.metric 单一指标，完全不受影响。
        """
        with torch.no_grad():
            labels_dict_val = {k: [] for k in self.output_route}
            probs_dict_val = {k: [] for k in self.output_route}
            struct_dict_val = {k: [] for k in self.output_route}

            for batched_data in self.val_dataloader:
                batched_graph, batched_labels_dict, batched_khop_graph = batched_data
                batched_graph = batched_graph.to(self.args.device)
                for k, v in batched_labels_dict.items():
                    batched_labels_dict[k] = v.to(self.args.device)
                    if k[0] in self.output_route:
                        labels_dict_val[k[0]].append(v)
                batched_khop_graph = batched_khop_graph.to(self.args.device)

                self.model.eval()
                logits_dict = self.model(batched_graph, batched_graph.ndata['feature'],
                                         batched_khop_graph, scen='val')
                probs = self.get_probs(logits_dict)
                for k in probs:
                    probs_dict_val[k].append(probs[k])

                if self.use_struct_score:
                    node_s, graph_s = self._structural_scores(
                        batched_graph, batched_khop_graph)
                    if 'n' in self.output_route:
                        struct_dict_val['n'].append(node_s)
                    if 'g' in self.output_route:
                        struct_dict_val['g'].append(graph_s)

            for k in self.output_route:
                labels_dict_val[k] = torch.cat(labels_dict_val[k])
                probs_dict_val[k] = torch.cat(probs_dict_val[k])

            probs_dict_val = self._fuse_structural(probs_dict_val, struct_dict_val)

            score_val = self.eval(labels_dict_val, probs_dict_val, eval_type='all')

            if self.is_multi_graph_openset:
                # [修复E] 综合得分：AUROC 权重 0.6，MacroF1 权重 0.4
                # 两个指标互补：AUROC 度量排序能力，MacroF1 度量阈值决策质量
                auroc_sum = sum(score_val[k]['AUROC'] for k in self.output_route)
                f1_sum = sum(score_val[k]['MacroF1'] for k in self.output_route)
                score_overall = (auroc_sum * 0.6 + f1_sum * 0.4) / len(self.output_route)
            else:
                # 原逻辑（weibo 等单图数据集保持不变）
                score_overall = sum(score_val[k][self.args.metric] for k in self.output_route) / len(self.output_route)

        return score_overall

    def _test(self, epoch, improvement):
        """测试"""
        torch.cuda.empty_cache()

        labels_dict_test = {k: [] for k in self.output_route}
        probs_dict_test = {k: [] for k in self.output_route}
        struct_dict_test = {k: [] for k in self.output_route}

        for batched_data in self.test_dataloader:
            batched_graph, batched_labels_dict, batched_khop_graph = batched_data
            batched_graph = batched_graph.to(self.args.device)
            for k, v in batched_labels_dict.items():
                batched_labels_dict[k] = v.to(self.args.device)
                if k[0] in self.output_route:
                    labels_dict_test[k[0]].append(v)
            batched_khop_graph = batched_khop_graph.to(self.args.device)
            self.model.eval()

            with torch.no_grad():
                logits_dict = self.model(batched_graph, batched_graph.ndata['feature'],
                                         batched_khop_graph, scen='test')
                probs = self.get_probs(logits_dict)
                for k in probs:
                    probs_dict_test[k].append(probs[k])

                if self.use_struct_score:
                    node_s, graph_s = self._structural_scores(
                        batched_graph, batched_khop_graph)
                    if 'n' in self.output_route:
                        struct_dict_test['n'].append(node_s)
                    if 'g' in self.output_route:
                        struct_dict_test['g'].append(graph_s)

        for k in self.output_route:
            labels_dict_test[k] = torch.cat(labels_dict_test[k])
            probs_dict_test[k] = torch.cat(probs_dict_test[k])

        # 诊断用：保留纯结构分，便于判断 NSR 关系头本身是否有判别力
        struct_probs = {}
        if self.use_struct_score:
            for k in self.output_route:
                s_list = struct_dict_test.get(k) or []
                if not s_list:
                    continue
                s = torch.cat([t.detach().cpu().float() for t in s_list])
                if s.numel() == probs_dict_test[k].numel():
                    struct_probs[k] = s

        probs_dict_test = self._fuse_structural(probs_dict_test, struct_dict_test)

        score_test_all = self.eval(labels_dict_test, probs_dict_test, eval_type='all')

        if self.open_set:
            score_test_unseen = self.eval(labels_dict_test, probs_dict_test, eval_type='unseen')
            print(f'\n{"=" * 60}')
            print(f'Epoch {epoch}: Best Val score = {self.best_score:.4f} (↑{improvement:.4f})')
            print(f'{"=" * 60}')
            print('All Anomalies (Seen + Unseen):')
            print(pprint.pformat(score_test_all))
            print('\nUnseen Anomalies Only:')
            print(pprint.pformat(score_test_unseen))

            if struct_probs:
                # 只看 NSR 关系头的结构偏离度能到多少 AUROC。
                # 若明显高于 0.5，说明正常结构信号真实存在，可加大 --nsr_score_weight；
                # 若贴近 0.5，则应调小该权重并优先靠正则（λ / head_lr_scale）。
                s_all = self.eval(labels_dict_test, struct_probs, eval_type='all')
                s_unseen = self.eval(labels_dict_test, struct_probs, eval_type='unseen')
                print('\n[NSR struct-score only] AUROC — '
                      + ', '.join(f"{k}: all={s_all[k]['AUROC']:.4f} "
                                  f"unseen={s_unseen[k]['AUROC']:.4f}"
                                  for k in struct_probs))
            print(f'{"=" * 60}\n')

            score_test = {'all': score_test_all, 'unseen': score_test_unseen}
        else:
            print(f'Epoch {epoch}: Best Val {self.args.metric} = {self.best_score:.4f}')
            print(pprint.pformat(score_test_all))
            score_test = score_test_all

        torch.cuda.empty_cache()

        return score_test