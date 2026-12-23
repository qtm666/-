"""Chen 等人（WSDM 2024）第 4.3 节的 nCLG，用训练图中的共同邻居分簇。"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from models.general.LightGCN import LightGCN


def coding_rate(gram, mass, dimension, eps2):
    """原文式（5）、（6）。Cholesky 分解后，对角元对数之和就是对数行列式的一半。"""
    eye = torch.eye(dimension, dtype=gram.dtype, device=gram.device)
    scale = dimension / (mass * eps2)
    chol = torch.linalg.cholesky_ex(eye + scale[..., None, None] * gram)[0]
    return chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def compactness(embeddings, membership, eps2):
    """簇内平均编码率减整体编码率。输入为单位向量，每行一个节点。"""
    count, dimension = embeddings.shape
    mass = membership.sum(dim=0)
    global_rate = coding_rate(embeddings.T @ embeddings, embeddings.new_tensor(count), dimension, eps2)
    # 每个中心都属于自己的簇，簇权重不会为零。
    weighted = embeddings.unsqueeze(0) * membership.T.sqrt().unsqueeze(-1)
    cluster_grams = weighted.transpose(-2, -1) @ weighted
    cluster_rates = coding_rate(cluster_grams, mass, dimension, eps2)
    # 本批没被中心覆盖的节点各自成簇，单点的编码率可直接计算。
    uncovered = (membership.sum(dim=1) == 0).sum()
    singleton_rate = 0.5 * torch.log1p(embeddings.new_tensor(dimension / eps2))
    local_rate = (mass @ cluster_rates + uncovered * singleton_rate) / count
    return local_rate - global_rate


def threshold_graphs(corpus, eta):
    train = corpus.data_df['train']
    rows, cols = train.user_id.to_numpy(), train.item_id.to_numpy()
    matrix = sp.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)),
                           shape=(corpus.n_users, corpus.n_items))
    matrix.data.fill(1)
    graphs = []
    for cooccurrence in (matrix @ matrix.T, matrix.T @ matrix):
        cooccurrence.data = (cooccurrence.data >= eta).astype(bool)
        cooccurrence.eliminate_zeros()
        cooccurrence.setdiag(True)
        graphs.append(torch.from_numpy(cooccurrence.toarray()))
    return graphs


def sample_membership(ids, graph, n_clusters):
    # 从本批不同节点中抽取中心，避免活跃用户重复成为中心。
    centers = ids[torch.randperm(len(ids), device=ids.device)[:n_clusters]]
    membership = graph[ids[:, None], centers].float()
    # 同时属于两个簇时，两边各占一半，避免同一个节点被重复计数。
    return membership / membership.sum(dim=1, keepdim=True).clamp_min(1)


class NCLG(LightGCN):
    extra_log_args = LightGCN.extra_log_args + ['alpha', 'eps2', 'eta', 'clusters']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--alpha', type=float, default=0.1)
        parser.add_argument('--eps2', type=float, default=0.1)
        parser.add_argument('--eta', type=int, default=2)
        parser.add_argument('--clusters', type=int, default=50)
        return LightGCN.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.alpha < 0 or args.eps2 <= 0 or args.eta < 1 or args.clusters < 1:
            raise ValueError('Expected alpha >= 0, eps2 > 0, eta >= 1 and clusters >= 1.')
        self.alpha, self.eps2, self.clusters = args.alpha, args.eps2, args.clusters
        if self.alpha:
            graphs = getattr(args, 'cooccurrence_graphs', None)
            user_graph, item_graph = threshold_graphs(corpus, args.eta) if graphs is None else graphs
            self.register_buffer('user_neighbors', user_graph, persistent=False)
            self.register_buffer('item_neighbors', item_graph, persistent=False)

    def positive_objective(self, users, items, all_users, all_items):
        user_rows, item_rows = all_users[users], all_items[items]
        # 对齐按交互对求均值，编码率按去重后的用户和物品分别计算。
        align = (F.normalize(user_rows) - F.normalize(item_rows)).square().sum(-1).mean()
        total = align
        if self.alpha:
            for ids, embeddings, graph in ((users, all_users, self.user_neighbors),
                                           (items, all_items, self.item_neighbors)):
                unique_ids = ids.unique()
                membership = sample_membership(unique_ids, graph, self.clusters)
                total = total + self.alpha * compactness(F.normalize(embeddings[unique_ids]), membership, self.eps2)
        return total

    def forward(self, feed_dict):
        if feed_dict['phase'] != 'train':
            return super().forward(feed_dict)
        users, items = feed_dict['user_id'], feed_dict['item_id'][:, 0]
        all_users, all_items = self.encoder.encode_all()
        loss = self.positive_objective(users, items, all_users, all_items)
        prediction = (all_users[users] * all_items[items]).sum(-1, keepdim=True)
        return {'prediction': prediction, 'ncl_loss': loss}

    def loss(self, out_dict):
        return out_dict['ncl_loss']

    class Dataset(LightGCN.Dataset):
        def actions_before_epoch(self):
            self.data['neg_items'] = [()] * len(self)
