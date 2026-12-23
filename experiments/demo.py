"""与讲稿配套的虚构例子。只演示共现和排名，不训练模型，不计入实验。"""
from math import log2, sqrt

# 甲的第三部电影事先藏起来，计算共现时不能看到它。
HISTORY = {'甲': 'AB', '乙': 'ABC', '丙': 'AC', '丁': 'BD'}
TARGET = 'C'


def viewers(movie):
    return {user for user, movies in HISTORY.items() if movie in movies}


def similarity(a, b):
    left, right = viewers(a), viewers(b)
    common = len(left & right)
    if not common:
        return 0.0
    return common / sqrt(len(left) * len(right)) * common / (common + 10)


def scores():
    return {m: sum(similarity(m, seen) for seen in HISTORY['甲']) for m in 'CD'}


def top_k(ranking, target, k):
    """一个目标时，理想排序得分为 1，故 NDCG 等于命中位置的折扣。"""
    for position, movie in enumerate(ranking[:k], start=1):
        if movie == target:
            return 1, 1 / log2(position + 1)
    return 0, 0.0


if __name__ == '__main__':
    print('教学示例。甲只见过 A、B，目标 C 已从训练历史藏起。')
    for a in 'AB':
        for b in 'CD':
            print(f'{a} 和 {b} 共同用户数 {len(viewers(a) & viewers(b))}，相似度 {similarity(a, b):.4f}')
    values = scores()
    for movie in values:
        print(f'候选 {movie} 的共现分 {values[movie]:.4f}')
    print('仅按共现排序', sorted(values, key=values.get, reverse=True))
    print('换一个有 11 个候选的榜单，单独看名次的作用。')
    for position in (1, 3, 11):
        ranking = list('DEFGHIJKLM')
        ranking.insert(position - 1, TARGET)
        recall, ndcg = top_k(ranking, TARGET, 10)
        print(f'C 排第 {position}，Recall@10 = {recall}，NDCG@10 = {ndcg:.2f}')
