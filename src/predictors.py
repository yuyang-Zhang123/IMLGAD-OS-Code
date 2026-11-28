"""
严格按照论文实现的NSR模块

核心改进点:
1. 实现论文中的3种关系类型: R(n,c,n), R(n,u,n), R(n,u,u)
2. 使用论文定义的标签函数 C(r) with α=0.8
3. 使用论文公式的关系建模: hr = σ(zv) · WE ⊙ σ(zu)
4. 使用论文的损失函数: Binary Cross Entropy

[MUTAG改进] 修复A: UNIMLP_E2E.forward 中图嵌入改为 mean+max 拼接后投影，
           保留更丰富的图级结构信息，避免 mean_nodes 过度平滑。
[MUTAG改进] 修复B/F: NSRMultiModule 改为「按图内采样」(per-graph)，对齐
           NSReg 的 within-graph 关系构造。旧实现在 DGL batched graph 上把
           所有正常图节点混在一起采样 R(n,u,n)：图间无边 ⇒ 跨图对几乎全是
           “不相连”，却被标成 α，严重污染正常结构信号，导致 MUTAG 上 NSR
           与 no-NSR / vanilla 几乎无差别。本修复仅影响 NSRMultiModule
           （多图开放集 / --nsr_sampler auto|multi），不改 NSRModule（Weibo）。
"""

import torch
import torch.nn.functional as F
import dgl.function as fn
import dgl
from torch import nn
import math
import numpy as np
from functools import reduce

EPS = 1e-5


def apply_edges_distance(edges):
    h_edge = torch.linalg.norm(edges.src['h_tmp'] - edges.dst['h_tmp'], dim=1, ord=2)
    return {'h_edge': h_edge}


def SubgraphPooling(h, sg):
    with sg.local_scope():
        sg.ndata['h_tmp'] = h
        sg.update_all(fn.u_mul_e('h_tmp', 'pw', 'm'), fn.sum('m', 'h_tmp'))
        h = sg.ndata['h_tmp'] + h
        return h


class MLP(nn.Module):
    def __init__(self, in_feats, h_feats=32, num_classes=2, num_layers=2, dropout_rate=0, activation='ReLU', **kwargs):
        super(MLP, self).__init__()
        self.layers = nn.ModuleList()
        self.act = getattr(nn, activation)()
        if num_layers == 0:
            return
        if num_layers == 1:
            self.layers.append(nn.Linear(in_feats, num_classes))
        else:
            self.layers.append(nn.Linear(in_feats, h_feats))
            for i in range(1, num_layers - 1):
                self.layers.append(nn.Linear(h_feats, h_feats))
            self.layers.append(nn.Linear(h_feats, num_classes))
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, h, is_graph=True):
        if is_graph:
            h = h.ndata['feature']
        for i, layer in enumerate(self.layers):
            if i != 0:
                h = self.dropout(h)
            h = layer(h)
            if i != len(self.layers) - 1:
                h = self.act(h)
        return h


class NSRModule(nn.Module):
    """
    Normal Structure Regularisation (NSR) Module

    严格按照论文实现:

    1. 关系类型 (Equation 3):
       - R(n,c,n): Connected normal relations (label=1)
       - R(n,u,n): Unconnected normal relations (label=α, default 0.8)
       - R(n,u,u): Unconnected normal to other nodes (label=0)

    2. 关系建模 (Equation 4):
       hr = σ(zv) · WE ⊙ σ(zu)

    3. 损失函数 (Equation 5):
       LNSR = -[cr · log(FC(hr)) + (1-cr) · log(1-FC(hr))]
    """

    def __init__(self, embed_dim, alpha=0.8):
        super(NSRModule, self).__init__()
        self.embed_dim = embed_dim
        self.alpha = alpha  # 论文中的α参数

        # WE: 可学习权重矩阵 (Equation 4)
        self.WE = nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        nn.init.xavier_uniform_(self.WE, gain=1.0)

        # FC: 归一化预测网络 (Equation 5)
        # 论文中说是 "a learner layer followed by the Sigmoid function"
        self.FC = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )

    def sample_relations(self, normal_nodes_idx, all_nodes_idx, graph,
                         batch_size=512, device='cuda', other_nodes_idx=None):
        """
        采样三种关系类型 (论文 Equation 3)

        Args:
            normal_nodes_idx: 标记的正常训练节点 V_n^train
            all_nodes_idx: 候选节点全集（兼容旧接口；若提供 other_nodes_idx 则忽略）
            graph: DGL图
            batch_size: 每种关系类型的采样数量上限
            other_nodes_idx: R(n,u,u) 的“其它”节点。开放集单图场景应传入
                **seen 异常节点**，切勿把 held-out 正常节点算进去，否则会把
                “正常–正常”对标成 normality=0，严重污染 NSR 信号。

        Returns:
            relations: (v_indices, u_indices)
            labels: 对应的归一化标签
        """
        relations = []
        labels = []

        normal_set = set(normal_nodes_idx.detach().cpu().numpy().tolist())
        if len(normal_set) < 2:
            return None, None

        if other_nodes_idx is not None:
            other_nodes = [
                int(x) for x in other_nodes_idx.detach().cpu().numpy().tolist()
                if int(x) not in normal_set
            ]
        else:
            all_set = set(all_nodes_idx.detach().cpu().numpy().tolist())
            other_nodes = list(all_set - normal_set)

        # 获取图的边
        src, dst = graph.edges()
        src_np = src.cpu().numpy()
        dst_np = dst.cpu().numpy()
        edge_set = set(zip(src_np.tolist(), dst_np.tolist()))

        # 1. R(n,c,n): Connected normal relations (label=1)
        connected_normal = [
            (int(s), int(d)) for s, d in zip(src_np, dst_np)
            if int(s) in normal_set and int(d) in normal_set
        ]
        if len(connected_normal) > batch_size:
            sampled_idx = np.random.choice(len(connected_normal), batch_size, replace=False)
            connected_normal = [connected_normal[i] for i in sampled_idx]
        relations.extend(connected_normal)
        labels.extend([1.0] * len(connected_normal))

        # 2. R(n,u,n): Unconnected normal relations (label=α)
        unconnected_normal = []
        normal_list = list(normal_set)
        attempts = 0
        max_attempts = batch_size * 20
        while len(unconnected_normal) < batch_size and attempts < max_attempts:
            v = int(np.random.choice(normal_list))
            u = int(np.random.choice(normal_list))
            if v != u and (v, u) not in edge_set and (u, v) not in edge_set:
                unconnected_normal.append((v, u))
            attempts += 1
        relations.extend(unconnected_normal)
        labels.extend([self.alpha] * len(unconnected_normal))

        # 3. R(n,u,u): Unconnected normal → other (label=0)
        # other 应为异常/未标注节点，不能是其它正常节点
        if len(other_nodes) > 0:
            unconnected_to_others = []
            attempts = 0
            while len(unconnected_to_others) < batch_size and attempts < max_attempts:
                v = int(np.random.choice(normal_list))
                u = int(np.random.choice(other_nodes))
                if (v, u) not in edge_set and (u, v) not in edge_set:
                    unconnected_to_others.append((v, u))
                attempts += 1
            relations.extend(unconnected_to_others)
            labels.extend([0.0] * len(unconnected_to_others))

        if len(relations) == 0:
            return None, None

        v_indices = torch.tensor([r[0] for r in relations], dtype=torch.long, device=device)
        u_indices = torch.tensor([r[1] for r in relations], dtype=torch.long, device=device)
        labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device)

        return (v_indices, u_indices), labels_tensor

    def compute_relation_representation(self, node_embeds, v_idx, u_idx):
        """
        计算关系表示 (论文 Equation 4)

        hr = σ(zv) · WE ⊙ σ(zu)

        其中:
        - σ 是sigmoid函数
        - · 是矩阵乘法
        - ⊙ 是element-wise乘法
        """
        zv = node_embeds[v_idx]  # [N, D]
        zu = node_embeds[u_idx]  # [N, D]

        # σ(zv) · WE
        sigma_zv = torch.sigmoid(zv)  # [N, D]
        weighted = torch.matmul(sigma_zv, self.WE)  # [N, D]

        # ⊙ σ(zu)
        sigma_zu = torch.sigmoid(zu)  # [N, D]
        hr = weighted * sigma_zu  # element-wise product, [N, D]

        return hr

    def compute_nsr_loss(self, node_embeds, relations, labels):
        """
        计算NSR损失 (论文 Equation 5)

        LNSR = -[cr · log(FC(hr)) + (1-cr) · log(1-FC(hr))]

        Args:
            node_embeds: 节点嵌入 [N, D]
            relations: (v_indices, u_indices)
            labels: 关系标签 cr
        """
        if relations is None or labels is None:
            return torch.tensor(0.0, device=node_embeds.device, requires_grad=True)

        v_idx, u_idx = relations

        # 计算关系表示 (Equation 4)
        hr = self.compute_relation_representation(node_embeds, v_idx, u_idx)

        # 预测归一化分数 (Equation 5)
        qr = self.FC(hr).squeeze()  # [N]

        # Binary Cross Entropy Loss
        # LNSR = -[cr · log(qr) + (1-cr) · log(1-qr)]
        loss = -(labels * torch.log(qr + EPS) + (1 - labels) * torch.log(1 - qr + EPS))

        return loss.mean()


class NSRMultiModule(nn.Module):
    """
    多图数据集专用的NSR模块 (NSR_multi) — 对齐 NSReg 的多图适配

    与NSRModule(单图/Weibo)的关键区别:
    1. 仅从正常图(graph_label=0)构造 R(n,c,n) / R(n,u,n)
    2. **按图内采样**：R(n,c,n)、R(n,u,n) 必须落在同一张正常图内
       （DGL batch 图间无边，跨图“不相连”对不能标成 α）
    3. R(n,u,u) 对齐 NSReg structured negative：以正常图正边的 src 为锚，
       随机替换为目标节点（优先异常图节点，否则 batch 内其它节点），label=0
    4. 关系头与 NSReg EdgeLabellerFusedOri 一致：logits + BCEWithLogitsLoss

    不改动 NSRModule，因此 Weibo 单图路径完全不受影响。
    """

    def __init__(self, embed_dim, alpha=0.8):
        super(NSRMultiModule, self).__init__()
        self.embed_dim = embed_dim
        self.alpha = alpha

        # WE: 可学习权重矩阵 (Equation 4) — 与 NSReg EdgeLabeller 同用 kaiming
        self.WE = nn.Parameter(torch.Tensor(embed_dim, embed_dim))
        nn.init.kaiming_uniform_(self.WE)

        # 关系打分头：输出 logits（无 Sigmoid），配合 BCEWithLogits
        self.linear = nn.Linear(embed_dim, 1)

    def sample_relations_from_normal_graphs(self, node_embeds, normal_graph_node_mask,
                                             graph, batch_size=32, device='cuda'):
        """
        按图内采样三种关系（修复跨图 α 污染）。

        Args:
            node_embeds: batch 节点嵌入 [N, D]
            normal_graph_node_mask: bool [N]，True = 来自正常图
            graph: DGL batched graph
            batch_size: 每种关系类型的采样上限（对齐 NSReg 的均衡子采样）
            device: 设备
        """
        if not hasattr(graph, 'batch_num_nodes'):
            return None, None

        node_counts = graph.batch_num_nodes()
        if isinstance(node_counts, torch.Tensor):
            node_counts = node_counts.tolist()
        else:
            node_counts = list(node_counts)

        if len(node_counts) < 1:
            return None, None

        if sum(node_counts) != int(normal_graph_node_mask.numel()):
            return None, None

        src, dst = graph.edges()
        src_np = src.detach().cpu().numpy()
        dst_np = dst.detach().cpu().numpy()
        # 全局边集仅用于「图内」邻接判断；图间本就无边
        edge_set = set(zip(src_np.tolist(), dst_np.tolist()))

        mask_np = normal_graph_node_mask.detach().cpu().numpy().astype(bool)

        connected = []          # R(n,c,n) label=1
        unconnected_nn = []     # R(n,u,n) label=α
        negatives = []          # R(n,u,u) label=0

        # 收集异常图 / 非正常图节点，供 negative 采样（NSReg: 任意非邻接目标）
        other_nodes = np.where(~mask_np)[0].tolist()

        offset = 0
        for n_nodes in node_counts:
            start, end = offset, offset + n_nodes
            offset = end
            if n_nodes < 2:
                continue

            # 同一张图内节点的 normal 标记应一致
            graph_is_normal = bool(mask_np[start:end].all())
            if not graph_is_normal:
                continue

            local_nodes = list(range(start, end))
            local_set = set(local_nodes)

            # --- R(n,c,n): 该正常图内的真实边 ---
            graph_edges = [
                (int(s), int(d))
                for s, d in zip(src_np, dst_np)
                if int(s) in local_set and int(d) in local_set and int(s) != int(d)
            ]
            connected.extend(graph_edges)

            # --- R(n,u,n): 仅在该图内采样不相连对 ---
            # 小图：最多 O(n^2) 对，穷举更稳；大图：随机采样
            max_un_this = max(4, min(batch_size, n_nodes * (n_nodes - 1)))
            if n_nodes <= 24:
                candidates = []
                for i in range(n_nodes):
                    for j in range(n_nodes):
                        if i == j:
                            continue
                        v, u = local_nodes[i], local_nodes[j]
                        if (v, u) not in edge_set and (u, v) not in edge_set:
                            candidates.append((v, u))
                if candidates:
                    k = min(max_un_this, len(candidates))
                    pick = np.random.choice(len(candidates), k, replace=False)
                    unconnected_nn.extend(candidates[i] for i in pick)
            else:
                attempts, got = 0, []
                max_attempts = max_un_this * 30
                while len(got) < max_un_this and attempts < max_attempts:
                    v = int(np.random.choice(local_nodes))
                    u = int(np.random.choice(local_nodes))
                    if v != u and (v, u) not in edge_set and (u, v) not in edge_set:
                        got.append((v, u))
                    attempts += 1
                unconnected_nn.extend(got)

            # --- R(n,u,u): 对齐 NSReg structured_negative_sampling ---
            # NSReg 对每条正常正边 (i,j) 采一个与 i 不相邻的 k（k 取自全体节点），
            # 标 0。多图版本里「与 i 不相邻」自然等价于「来自另一张图」。
            # 若 batch 内存在 seen 异常图节点，则一半负样本取自异常图（保留论文
            # R(n,u,u) 中 u=已知异常的强信号），另一半取自其它图（NSReg 原味）。
            anomaly_pool = [x for x in other_nodes if x < start or x >= end]
            generic_pool = [i for i in range(mask_np.shape[0])
                            if i < start or i >= end]
            if graph_edges and generic_pool:
                for k_edge, (s, _) in enumerate(graph_edges):
                    if anomaly_pool and (k_edge % 2 == 0):
                        t = int(np.random.choice(anomaly_pool))
                    else:
                        t = int(np.random.choice(generic_pool))
                    if (s, t) not in edge_set:
                        negatives.append((int(s), t))

        if len(connected) == 0 and len(unconnected_nn) == 0 and len(negatives) == 0:
            return None, None

        # 与 NSReg 一致：三类关系数量对齐后再合并，再整体子采样到 ~3*batch_size
        n_pos = len(connected)
        target = min(batch_size, max(n_pos, 8)) if n_pos > 0 else min(batch_size, 8)

        def _subsample(pairs, k):
            if len(pairs) == 0:
                return []
            if len(pairs) <= k:
                return list(pairs)
            idx = np.random.choice(len(pairs), k, replace=False)
            return [pairs[i] for i in idx]

        connected = _subsample(connected, target)
        unconnected_nn = _subsample(unconnected_nn, target)
        negatives = _subsample(negatives, target)

        relations = []
        labels = []
        relations.extend(connected)
        labels.extend([1.0] * len(connected))
        relations.extend(unconnected_nn)
        labels.extend([float(self.alpha)] * len(unconnected_nn))
        relations.extend(negatives)
        labels.extend([0.0] * len(negatives))

        if len(relations) == 0:
            return None, None

        # 最终再随机打乱并限制总量，避免某一类在极小 batch 上主导梯度
        order = np.random.permutation(len(relations))
        max_total = max(3 * target, 24)
        if len(order) > max_total:
            order = order[:max_total]

        v_indices = torch.tensor(
            [relations[i][0] for i in order], dtype=torch.long, device=device)
        u_indices = torch.tensor(
            [relations[i][1] for i in order], dtype=torch.long, device=device)
        labels_tensor = torch.tensor(
            [labels[i] for i in order], dtype=torch.float32, device=device)

        return (v_indices, u_indices), labels_tensor

    def compute_relation_representation(self, node_embeds, v_idx, u_idx):
        """hr = σ(zv) · WE ⊙ σ(zu)  (NSReg EdgeLabellerFusedOri)"""
        zv = node_embeds[v_idx]
        zu = node_embeds[u_idx]
        return torch.matmul(torch.sigmoid(zv), self.WE) * torch.sigmoid(zu)

    def compute_nsr_loss(self, node_embeds, relations, labels):
        """L_NSR = BCEWithLogits(linear(hr), cr)  — 与 NSReg lbl_criterion 一致"""
        if relations is None or labels is None:
            return torch.tensor(0.0, device=node_embeds.device, requires_grad=True)
        v_idx, u_idx = relations
        hr = self.compute_relation_representation(node_embeds, v_idx, u_idx)
        logits = self.linear(hr).view(-1)
        targets = labels.view(-1).float()
        return F.binary_cross_entropy_with_logits(logits, targets)

    def structural_anomaly_scores(self, node_embeds, graph):
        """[修复H] 用训练好的关系头给出「正常结构偏离度」，越大越异常。

        关系头只在正常图上被训成 R(n,c,n)=1，因此它度量的是“这条边看起来
        有多像正常图内部的连接”，与具体异常类别无关 —— 正是论文强调的
        class-agnostic 正常性，对 unseen 异常同样有效。

        Returns:
            (node_scores [N], graph_scores [B])，CPU 张量，均在 (0,1)，越大越异常。

        注意：聚合刻意放在 CPU 上完成。本项目 set_seed 里开了
        torch.use_deterministic_algorithms(True)，而 index_add_/scatter_add_
        在 CUDA 上是原子累加、会直接抛错；MUTAG 每个 batch 只有几十个节点，
        搬到 CPU 的开销可以忽略。
        """
        num_nodes = node_embeds.shape[0]

        node_counts = graph.batch_num_nodes()
        edge_counts = graph.batch_num_edges()
        if isinstance(node_counts, torch.Tensor):
            node_counts = node_counts.tolist()
        if isinstance(edge_counts, torch.Tensor):
            edge_counts = edge_counts.tolist()

        src, dst = graph.edges()
        if src.numel() == 0:
            return (torch.full((num_nodes,), 0.5),
                    torch.full((len(node_counts),), 0.5))

        hr = self.compute_relation_representation(node_embeds, src.long(), dst.long())
        q_edge = torch.sigmoid(self.linear(hr)).view(-1)   # 每条真实边的 normality
        anom_edge = (1.0 - q_edge).detach().cpu().float()   # 越大越异常

        # ---- 节点级：入射边的平均偏离度（CPU 上确定性累加）----
        src_cpu = src.long().cpu()
        dst_cpu = dst.long().cpu()
        node_sum = torch.zeros(num_nodes)
        node_cnt = torch.zeros(num_nodes)
        ones = torch.ones_like(anom_edge)
        for idx in (src_cpu, dst_cpu):
            node_sum.index_add_(0, idx, anom_edge)
            node_cnt.index_add_(0, idx, ones)
        node_scores = node_sum / node_cnt.clamp(min=1.0)

        # ---- 图级：图内边的平均偏离度；孤立节点回填所属图的图级分数 ----
        graph_scores = torch.full((len(node_counts),), 0.5)
        e_off = 0
        n_off = 0
        for gi, (n_cnt, e_cnt) in enumerate(zip(node_counts, edge_counts)):
            if e_cnt > 0:
                graph_scores[gi] = anom_edge[e_off:e_off + e_cnt].mean()
            n_start, n_end = n_off, n_off + n_cnt
            isolated = node_cnt[n_start:n_end] < 1.0
            if bool(isolated.any()):
                node_scores[n_start:n_end] = torch.where(
                    isolated,
                    graph_scores[gi].expand(n_cnt),
                    node_scores[n_start:n_end],
                )
            e_off += e_cnt
            n_off += n_cnt

        return node_scores, graph_scores


class UNIMLP_E2E(nn.Module):
    """
    端到端异常检测模型，集成论文NSR模块以及多图NSRMultiModule

    [MUTAG改进 修复A]: 当 output_route 包含 'g' 时，图嵌入从单一 mean_nodes
    改为 mean+max 拼接后经线性投影降回 embed_dims，保留更多图级结构信息，
    缓解小图中 mean pooling 过度平滑的问题。该改动仅在 'g' in output_route
    分支中生效，对 weibo 等单图数据集完全无影响。
    """

    def __init__(self, in_feats, embed_dims=32, num_classes=2, stitch_mlp_layers=1, final_mlp_layers=2,
                 dropout_rate=0, khop=0, activation='ReLU', graph_batch_num=1, pretrain_model=None,
                 output_route='n', input_route='n', use_nsr=False, nsr_alpha=0.8,
                 use_nsr_multi=False, multi_graph_openset=False, raw_feature_skip=False,
                 graph_stat_logit=False, normal_deviation=False, **kwargs):
        super().__init__()
        self.graph_batch_num = graph_batch_num
        self.num_classes = num_classes
        self.embed_dims = embed_dims
        self.pretrain_model = pretrain_model
        self.dropout = nn.Dropout(dropout_rate, inplace=True) if dropout_rate > 0 else nn.Identity()
        self.input_route = input_route
        self.output_route = output_route
        self.use_nsr = use_nsr
        self.use_nsr_multi = use_nsr_multi
        self.multi_graph_openset = multi_graph_openset
        self.raw_feature_skip = bool(raw_feature_skip)
        if self.raw_feature_skip:
            # Additive skip around the encoder. Width of every head stays
            # embed_dims, so Weibo/MUTAG (flag off) keep the same modules.
            self.raw_skip_norm = nn.LayerNorm(embed_dims)
            self.raw_skip = nn.Linear(in_feats, embed_dims, bias=False)
            print(f"   [recipe] Raw-feature skip: Linear({in_feats}, {embed_dims}) added to encoder output")

        self.normal_deviation = bool(normal_deviation)
        if self.normal_deviation:
            # Fixed center of the training normal features. Node and edge
            # logits are a monotone function of distance to this center, so
            # both degree-subtypes score high when they leave the normal
            # cloud, even though those directions are orthogonal.
            self.register_buffer("normal_mu", torch.zeros(in_feats))
            self.register_buffer("normal_sd", torch.ones(in_feats))
            self.register_buffer("normal_deviation_ready", torch.zeros((), dtype=torch.long))
            print(
                "   [recipe] Normal-deviation head: "
                f"distance of raw features (dim {in_feats}) to train-normal center"
            )

        self.graph_stat_logit = bool(graph_stat_logit)
        if self.graph_stat_logit:
            # Graph-only logit. The shared stitch MLP is trained mostly by the
            # node loss, which drives PROTEINS graph scores to a constant.
            # This map is added after that MLP and is trained by the graph loss.
            self.graph_stat_fc = nn.Linear(in_feats, num_classes)
            print(f"   [recipe] Graph-stat logit: Linear({in_feats}, {num_classes}) added to graph scores")

        scaling_cross = 1.0
        self.act = getattr(nn, activation)()

        import itertools

        self.layer1 = nn.ModuleDict({k: nn.Sequential() for k in input_route})
        for k in input_route:
            for _ in range(stitch_mlp_layers):
                self.layer1[k].append(nn.Linear(embed_dims, embed_dims))
                self.layer1[k].append(self.act)

        self.layer2 = nn.ParameterDict({
            ''.join(k): nn.Parameter(data=torch.ones(1), requires_grad=True) if k[0] == k[1]
            else nn.Parameter(data=torch.rand(1) * scaling_cross, requires_grad=True)
            for k in itertools.product(output_route, input_route)})

        self.layer3 = nn.ModuleDict({k: nn.Sequential() for k in input_route})
        for k in input_route:
            for _ in range(stitch_mlp_layers):
                self.layer3[k].append(nn.Linear(embed_dims, embed_dims))
                self.layer3[k].append(self.act)

        self.layer4 = nn.ParameterDict({
            ''.join(k): nn.Parameter(data=torch.ones(1), requires_grad=True) if k[0] == k[1]
            else nn.Parameter(data=torch.rand(1) * scaling_cross, requires_grad=True)
            for k in itertools.product(output_route, input_route)})

        self.layer56 = nn.Sequential(self.dropout)
        for k in input_route:
            for _ in range(final_mlp_layers):
                self.layer56.append(nn.Linear(embed_dims, embed_dims))
                self.layer56.append(self.act)
        self.layer56.append(nn.Linear(embed_dims, num_classes))

        self.layers = nn.ModuleList([self.layer1, self.layer2, self.layer3, self.layer4, self.layer56])

        self.khop = khop
        self.pooling_act = nn.LeakyReLU()
        self.mask_dicts = {}
        self.single_graph = False

        # [修复G] 多图开放集：共享投影 ψ' = proj(ψ(x))，对齐 NSReg 的 `proj`
        # NSReg 中 AD 分类器与关系标注器都直接挂在 proj 输出上，正则与决策只隔
        # 一两层；而本项目原来把 NSR 加在 ψ 原始输出上，检测头却在 11 层 MLP
        # 之后（stitch 2+2、final 6、classifier 1），下游有足够容量把 NSR 塑造
        # 的几何重新映射掉 —— 这是 MUTAG 上 NSR 形同虚设的关键原因。
        # 现在 node 路由与 graph 池化都从 ψ' 出发，NSR 直接作用在 ψ' 上。
        # 注意：该投影对所有 MUTAG 开放集实验（含 no_nsr 消融）都存在，
        # 保证消融只差 NSR 本身，不掺入结构差异。weibo 单图不会创建。
        if self.multi_graph_openset:
            self.nsr_proj = nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                getattr(nn, activation)(),
                nn.Linear(embed_dims, embed_dims),
            )
            print(f"\n{'=' * 60}")
            print(f"   [MUTAG Fix G] Shared NSR projection ψ' enabled")
            print(f"   Both node route and graph pooling consume ψ' = proj(ψ(x))")
            print(f"{'=' * 60}\n")

        # [修复A] 仅在需要图级输出时初始化 mean+max 投影层
        # 输入维度 = embed_dims * 2（mean 拼接 max），输出降回 embed_dims
        if 'g' in output_route:
            self.graph_pool_proj = nn.Linear(embed_dims * 2, embed_dims)
            print(f"\n{'=' * 60}")
            print(f"   Graph pooling: mean+max concat -> Linear({embed_dims*2}, {embed_dims})")
            print(f"   Replaces single mean_nodes to preserve structural extrema")
            print(f"{'=' * 60}\n")

        if self.use_nsr:
            # 使用论文的NSR模块（针对单图数据集，如weibo）
            self.nsr_module = NSRModule(embed_dims, alpha=nsr_alpha)
            print(f"\n{'=' * 60}")
            print(f"   NSR Module initialized with paper's implementation")
            print(f"   Alpha (α) = {nsr_alpha}")
            print(f"   Relation types: R(n,c,n), R(n,u,n), R(n,u,u)")
            print(f"{'=' * 60}\n")

        if self.use_nsr_multi:
            # 多图数据集专用NSR模块（如MUTAG）：按图内采样，对齐 NSReg
            self.nsr_multi_module = NSRMultiModule(embed_dims, alpha=nsr_alpha)
            print(f"\n{'=' * 60}")
            print(f"   NSRMultiModule initialized (multi-graph open-set mode)")
            print(f"   Alpha (α) = {nsr_alpha}")
            print(f"   Per-graph sampling: R(n,c,n)/R(n,u,n) stay inside each normal graph")
            print(f"   R(n,u,u): structured negatives (NSReg-style), label=0")
            print(f"   Relation head: EdgeLabeller-style logits + BCEWithLogits")
            print(f"{'=' * 60}\n")

    def apply_edges(self, edges):
        return {'h_edge': (edges.src['h'] + edges.dst['h']) / 2}

    def _add_raw_skip(self, h, x):
        if not self.raw_feature_skip:
            return h
        return self.raw_skip_norm(h) + self.raw_skip(x)

    def fit_normal_deviation(self, features, normal_index):
        """Store the mean and std of normal training-node features."""

        if not self.normal_deviation:
            return
        index = normal_index.long().cpu()
        rows = features.detach().float().cpu()[index]
        if rows.size(0) < 2:
            raise RuntimeError(
                "Normal-deviation head needs at least 2 normal training nodes."
            )
        mu = rows.mean(dim=0)
        sd = rows.std(dim=0, unbiased=False).clamp(min=1e-3)
        self.normal_mu.copy_(mu.to(device=self.normal_mu.device, dtype=self.normal_mu.dtype))
        self.normal_sd.copy_(sd.to(device=self.normal_sd.device, dtype=self.normal_sd.dtype))
        self.normal_deviation_ready.fill_(1)

    def _deviation_energy(self, features):
        if int(self.normal_deviation_ready.item()) != 1:
            raise RuntimeError(
                "Normal-deviation statistics are not fit. Train Reddit before explaining."
            )
        mu = self.normal_mu.to(device=features.device, dtype=features.dtype)
        sd = self.normal_sd.to(device=features.device, dtype=features.dtype)
        return ((features - mu) / sd).pow(2).mean(dim=-1)

    def _deviation_logits(self, energy):
        # softmax[:, 1] = sigmoid(0.5 * log1p(energy)). The log keeps large
        # feature outliers from saturating every score at 1 and tying the rank.
        half = 0.25 * torch.log1p(energy.clamp(min=0))
        return torch.stack((-half, half), dim=-1)

    def _apply_normal_deviation(self, graph, features, scen, inner_state):
        energy = self._deviation_energy(features)
        if "n" in self.output_route and "n" in self.mask_dicts:
            node_index = self.mask_dicts["n"][scen].to(energy.device)
            inner_state["n"] = self._deviation_logits(energy[node_index])
        if "e" in self.output_route and "e" in self.mask_dicts:
            edge_index = self.mask_dicts["e"][scen].to(energy.device)
            if edge_index.numel() == 0:
                inner_state["e"] = energy.new_zeros((0, self.num_classes))
            else:
                src, dst = graph.edges()
                edge_energy = torch.maximum(energy[src], energy[dst])
                inner_state["e"] = self._deviation_logits(edge_energy[edge_index])
        return inner_state

    def get_node_embeddings(self, g, h, sg_matrix, detach=False):
        """获取共享表示学习器 ψ 的节点嵌入。

        NSReg Algorithm 1 / Eq.(2,5): L_NSR 必须对 ψ 反传，才能把正常结构
        正则真正写入检测所用的嵌入空间。因此训练时默认 **不** detach。

        Args:
            detach: True 时断开梯度（仅用于纯推理/诊断）；训练 NSR 必须为 False。
        """
        self.pretrain_model.eval()  # 冻结 BN/Dropout 统计，但仍允许权重梯度

        # [修复G] 多图开放集：返回共享投影 ψ' = proj(ψ(x))，与 forward 中
        # node 路由/graph 池化所消费的表示完全同一份，NSR 才能真正约束决策空间。
        if self.multi_graph_openset:
            if detach:
                with torch.no_grad():
                    return self.nsr_proj(self.pretrain_model.embed(g, h))
            return self.nsr_proj(self.pretrain_model.embed(g, h))

        if detach:
            with torch.no_grad():
                h = self.pretrain_model.embed(g, h)
                if self.khop != 0:
                    h = SubgraphPooling(h, sg_matrix)
            return h
        h = self.pretrain_model.embed(g, h)
        if self.khop != 0:
            h = SubgraphPooling(h, sg_matrix)
        return h

    def forward(self, g, h, sg_matrix, scen='train', return_nsr_scores=False):
        """前向传播"""
        if not self.single_graph:
            self.pretrain_model.eval()
            with g.local_scope():
                inner_state = {}
                x_in = h
                h = self.pretrain_model.embed(g, x_in)

                # [修复G] 共享投影：NSR 正则与两个检测头共用同一表示 ψ'
                if self.multi_graph_openset:
                    h = self.nsr_proj(h)

                if 'g' in self.output_route:
                    # [修复A] mean+max 拼接后线性投影，替代原来的单一 mean_nodes
                    # 保留节点嵌入中的极值信息，对结构差异大的小图更具判别力
                    # Raw-feature skip is applied before pooling so graph size
                    # and attributes are not mixed away by neighbor aggregation.
                    h_g = self._add_raw_skip(h, x_in)
                    g.ndata['h'] = h_g
                    h_mean = dgl.mean_nodes(g, 'h')
                    h_max = dgl.max_nodes(g, 'h')
                    inner_state['g'] = self.graph_pool_proj(torch.cat([h_mean, h_max], dim=-1))
                    g.ndata.pop('h')
                    if self.graph_stat_logit:
                        g.ndata['x_stat'] = x_in
                        graph_raw_mean = dgl.mean_nodes(g, 'x_stat')
                        g.ndata.pop('x_stat')
                    else:
                        graph_raw_mean = None
                else:
                    graph_raw_mean = None

                if self.khop != 0:
                    h = SubgraphPooling(h, sg_matrix)
                # Node and edge heads see the raw features after pooling, so
                # the skip is not diluted by the subgraph weights.
                h = self._add_raw_skip(h, x_in)

                if 'n' in self.output_route:
                    inner_state['n'] = h

                if 'e' in self.output_route:
                    g.ndata['h'] = h
                    g.apply_edges(self.apply_edges)
                    g.ndata.pop('h')
                    inner_state['e'] = g.edata['h_edge']

                for idx, layer in enumerate(self.layers):
                    if isinstance(layer, nn.ParameterDict):
                        models_last = self.layers[idx - 1]
                        for o_r in self.output_route:
                            inner_state[o_r] = reduce(
                                torch.Tensor.add_,
                                [layer[''.join((o_r, i_r))] * models_last[i_r](inner_state[o_r]) for i_r in
                                 self.input_route]
                            )
                    elif idx == 0 or idx == 2:
                        continue
                    else:
                        for o_r in self.output_route:
                            inner_state[o_r] = layer(inner_state[o_r])

                if graph_raw_mean is not None:
                    inner_state['g'] = inner_state['g'] + self.graph_stat_fc(graph_raw_mean)

                return inner_state
        else:
            # 单图模式（weibo等）：此分支完全不受修复A影响
            self.pretrain_model.eval()
            with g.local_scope():
                inner_state = {}
                x_in = h
                h = self.pretrain_model.embed(g, x_in)

                if 'g' in self.output_route:
                    g.ndata['h'] = self._add_raw_skip(h, x_in)
                    inner_state['g'] = dgl.mean_nodes(g, 'h')
                    g.ndata.pop('h')

                if self.khop != 0:
                    h = SubgraphPooling(h, sg_matrix)
                h = self._add_raw_skip(h, x_in)

                if 'n' in self.output_route:
                    inner_state['n'] = h[self.mask_dicts['n'][scen], :]

                if 'e' in self.output_route:
                    g.ndata['h'] = h
                    g.apply_edges(self.apply_edges)
                    g.ndata.pop('h')
                    inner_state['e'] = g.edata['h_edge'][self.mask_dicts['e'][scen], :]

                for idx, layer in enumerate(self.layers):
                    if isinstance(layer, nn.ParameterDict):
                        models_last = self.layers[idx - 1]
                        for o_r in self.output_route:
                            inner_state[o_r] = reduce(
                                torch.Tensor.add_,
                                [layer[''.join((o_r, i_r))] * models_last[i_r](inner_state[o_r]) for i_r in
                                 self.input_route]
                            )
                    elif idx == 0 or idx == 2:
                        continue
                    else:
                        for o_r in self.output_route:
                            inner_state[o_r] = layer(inner_state[o_r])

                if self.normal_deviation:
                    inner_state = self._apply_normal_deviation(
                        g, x_in, scen, inner_state
                    )
                return inner_state