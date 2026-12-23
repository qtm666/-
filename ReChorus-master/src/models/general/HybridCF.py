"""在 LightGCN 的 BPR 排序损失上加一项 nCLG 辅助损失。"""
from models.general.LightGCN import LightGCN
from models.general.NCLG import NCLG


class HybridCF(NCLG):
    needs_training_negatives = True
    extra_log_args = NCLG.extra_log_args + ['aux_weight']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--aux_weight', type=float, default=0.02)
        return NCLG.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.aux_weight = args.aux_weight

    def forward(self, feed_dict):
        if feed_dict['phase'] != 'train':
            return super().forward(feed_dict)
        users, items = feed_dict['user_id'], feed_dict['item_id']
        all_users, all_items = self.encoder.encode_all()
        prediction = (all_users[users, None] * all_items[items]).sum(-1)
        # 负例只参与 BPR。nCLG 的对齐项始终使用正交互。
        positives = feed_dict.get('positive_item_id', items[:, 0])
        ncl_loss = self.positive_objective(users, positives, all_users, all_items)
        return {'prediction': prediction, 'ncl_loss': ncl_loss}

    def loss(self, out_dict):
        return LightGCN.loss(self, out_dict) + self.aux_weight * out_dict['ncl_loss']

    class Dataset(LightGCN.Dataset):
        def _get_feed_dict(self, index):
            batch = super()._get_feed_dict(index)
            batch['positive_item_id'] = self.data['item_id'][index]
            return batch
