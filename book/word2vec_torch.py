"""Word2Vec skip-gram với negative sampling (Mikolov et al., 2013), tự cài đặt bằng PyTorch.

Các thành phần giống bài báo gốc: bỏ ngẫu nhiên từ quá phổ biến (subsampling), cửa sổ ngữ cảnh
có bán kính ngẫu nhiên 1..window, từ "âm" lấy theo phân phối tần suất mũ 0,75.
"""
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class WordVectors:
    """Bảng vector từ đã huấn luyện."""

    def __init__(self, words, vectors):
        self.words = list(words)
        self.index = {w: i for i, w in enumerate(self.words)}
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.vector_size = self.vectors.shape[1]
        self._unit = self.vectors / np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-12)

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        return word in self.index

    def __getitem__(self, word):
        return self.vectors[self.index[word]]

    def most_similar(self, word, topn=6):
        """Các từ có cosine similarity lớn nhất với `word`."""
        i = self.index[word]
        sims = self._unit @ self._unit[i]
        sims[i] = -np.inf
        return [(self.words[j], float(sims[j])) for j in np.argsort(-sims)[:topn]]


def skipgram_pairs(ids, doc_id, window, rng):
    """Mọi cặp (từ trung tâm, từ ngữ cảnh) trong cùng văn bản, bán kính cửa sổ của mỗi tâm ngẫu nhiên 1..window."""
    radius = rng.integers(1, window + 1, size=len(ids))
    centers, contexts = [], []
    for d in range(1, window + 1):
        same_doc = doc_id[:-d] == doc_id[d:]
        right = same_doc & (radius[:-d] >= d)   # tâm ở vị trí i, ngữ cảnh ở i + d
        left = same_doc & (radius[d:] >= d)     # tâm ở vị trí i + d, ngữ cảnh ở i
        centers += [ids[:-d][right], ids[d:][left]]
        contexts += [ids[d:][right], ids[:-d][left]]
    return np.concatenate(centers), np.concatenate(contexts)


def train_word2vec(sentences, vector_size=100, window=5, min_count=5, negative=5, sample=1e-3,
                   epochs=5, batch_size=8192, lr=0.005, seed=42):
    """Huấn luyện trên danh sách văn bản đã tách từ. Trả về (WordVectors, loss trung bình mỗi epoch)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    counts = Counter(w for s in sentences for w in s)
    words = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    index = {w: i for i, w in enumerate(words)}
    docs = [[index[w] for w in s if w in index] for s in sentences]
    ids = np.fromiter((i for d in docs for i in d), dtype=np.int64)
    doc_id = np.repeat(np.arange(len(docs)), [len(d) for d in docs])

    freq = np.array([counts[w] for w in words], dtype=float)
    share = freq / freq.sum()
    keep_prob = np.minimum(1.0, np.sqrt(sample / share) + sample / share)          # subsampling
    noise = freq ** 0.75
    noise_cdf = np.cumsum(noise / noise.sum())                                      # phân phối lấy mẫu âm

    center_emb = nn.Embedding(len(words), vector_size, sparse=True)
    context_emb = nn.Embedding(len(words), vector_size, sparse=True)
    nn.init.uniform_(center_emb.weight, -0.5 / vector_size, 0.5 / vector_size)
    nn.init.zeros_(context_emb.weight)
    optimizer = torch.optim.SparseAdam([*center_emb.parameters(), *context_emb.parameters()], lr=lr)

    losses = []
    for epoch in range(epochs):
        keep = rng.random(len(ids)) < keep_prob[ids]
        centers, contexts = skipgram_pairs(ids[keep], doc_id[keep], window, rng)
        order = rng.permutation(len(centers))
        total = 0.0
        n_batches = int(np.ceil(len(order) / batch_size))
        for b in range(n_batches):
            batch = order[b * batch_size:(b + 1) * batch_size]
            progress = (epoch + b / n_batches) / epochs
            optimizer.param_groups[0]["lr"] = lr * (1 - 0.9 * progress)            # giảm tốc độ học tuyến tính
            negatives = np.minimum(np.searchsorted(noise_cdf, rng.random((len(batch), negative))), len(words) - 1)
            v = center_emb(torch.from_numpy(centers[batch]))
            u_pos = context_emb(torch.from_numpy(contexts[batch]))
            u_neg = context_emb(torch.from_numpy(negatives))
            pos_score = (v * u_pos).sum(dim=1)
            neg_score = torch.bmm(u_neg, v.unsqueeze(2)).squeeze(2)
            loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(dim=1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        losses.append(total / n_batches)
    return WordVectors(words, center_emb.weight.detach().numpy().copy()), losses


if __name__ == "__main__":
    # Tự kiểm tra: hai nhóm từ chỉ đồng xuất hiện trong nhóm → vector cùng nhóm phải gần nhau hơn.
    gen = np.random.default_rng(0)
    groups = [["cat", "dog", "pet", "fur", "paw"], ["car", "road", "engine", "wheel", "fuel"]]
    corpus = [list(gen.choice(groups[i % 2], size=12)) for i in range(600)]
    model, history = train_word2vec(corpus, vector_size=16, min_count=1, sample=1.0, epochs=8, batch_size=256, lr=0.01)
    cos = lambda a, b: float(model._unit[model.index[a]] @ model._unit[model.index[b]])
    assert cos("cat", "dog") > cos("cat", "car") + 0.3 and history[-1] < history[0]
    assert {w for w, _ in model.most_similar("engine", topn=4)} == {"car", "road", "wheel", "fuel"}
    print("word2vec_torch self-check OK", [round(x, 3) for x in history])
