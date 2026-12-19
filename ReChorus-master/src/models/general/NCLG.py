"""ReChorus implementation of the graph-membership variant in Chen et al., WSDM 2024."""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from models.general.LightGCN import LightGCN


def coding_rate(gram, mass, dimension, eps2):
    """Half log-det of the regularized d by d Gram matrix (paper Eq. 5/6)."""
    eye = torch.eye(dimension, dtype=gram.dtype, device=gram.device)
    scale = dimension / (mass * eps2)
    chol = torch.linalg.cholesky_ex(eye + scale[..., None, None] * gram)[0]
    return chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def compactness(embeddings, membership, eps2):
    """Within-cluster coding rate minus global coding rate, for unit vectors."""
    count, dimension = embeddings.shape
    mass = membership.sum(dim=0)
    global_rate = coding_rate(embeddings.T @ embeddings, embeddings.new_tensor(count), dimension, eps2)
    # Each selected center is a member of its own cluster, so its mass is positive.
    weighted = embeddings.unsqueeze(0) * membership.T.sqrt().unsqueeze(-1)
    cluster_grams = weighted.transpose(-2, -1) @ weighted
    cluster_rates = coding_rate(cluster_grams, mass, dimension, eps2)
    # Uncovered points form singleton clusters. Their Gram matrices have rank one.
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
    # The sampled centers are drawn from distinct nodes present in this mini-batch.
    centers = ids[torch.randperm(len(ids), device=ids.device)[:n_clusters]]
    membership = graph[ids[:, None], centers].float()
    # Overlapping neighborhoods are soft memberships with total weight one.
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
