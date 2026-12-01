"""Các công cụ thống kê và mã hoá tự cài đặt (không có trong các thư viện được phép dùng).

- little_mcar_test : Little's MCAR test (Little, 1988), ước lượng μ, Σ bằng EM.
- cramers_v        : Cramér's V có hiệu chỉnh độ chệch (Bergsma, 2013).
- vif              : Variance Inflation Factor qua nghịch đảo ma trận tương quan.
- BinaryEncoder    : Binary Encoding cho thuộc tính high-cardinality.
- FrequencyEncoder : Frequency Encoding.
- jaccard, knee_point, duplicate_groups : hàm phụ trợ.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin


# --------------------------------------------------------------------------- Little's MCAR
def _patterns(X):
    mask = ~np.isnan(X)
    patterns, inverse = np.unique(mask, axis=0, return_inverse=True)
    return patterns, np.asarray(inverse).ravel()


def em_mvn(X, max_iter=500, tol=1e-6):
    """Ước lượng hợp lý cực đại (μ, Σ) của phân phối chuẩn nhiều chiều khi dữ liệu thiếu, bằng EM."""
    n, p = X.shape
    patterns, inverse = _patterns(X)
    mu = np.nanmean(X, axis=0)
    sigma = np.diag(np.nanvar(X, axis=0))
    for _ in range(max_iter):
        sum_x, sum_xx = np.zeros(p), np.zeros((p, p))
        for k, obs in enumerate(patterns):
            rows = X[inverse == k]
            filled, cond_cov = rows.copy(), np.zeros((p, p))
            mis = ~obs
            if mis.any():
                if obs.any():
                    beta = sigma[np.ix_(mis, obs)] @ np.linalg.pinv(sigma[np.ix_(obs, obs)])
                    filled[:, mis] = mu[mis] + (rows[:, obs] - mu[obs]) @ beta.T
                    cond_cov[np.ix_(mis, mis)] = sigma[np.ix_(mis, mis)] - beta @ sigma[np.ix_(obs, mis)]
                else:
                    filled[:, mis] = mu[mis]
                    cond_cov[np.ix_(mis, mis)] = sigma[np.ix_(mis, mis)]
            sum_x += filled.sum(axis=0)
            sum_xx += filled.T @ filled + len(rows) * cond_cov
        mu_new = sum_x / n
        sigma_new = sum_xx / n - np.outer(mu_new, mu_new)
        delta = max(np.abs(mu_new - mu).max(), np.abs(sigma_new - sigma).max())
        mu, sigma = mu_new, sigma_new
        if delta < tol:
            break
    return mu, sigma


def little_mcar_test(X):
    """Trả về dict: statistic d², df, p_value, n_patterns. H0: dữ liệu thiếu hoàn toàn ngẫu nhiên (MCAR)."""
    X = np.asarray(X, dtype=float)
    X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)  # kiểm định bất biến với phép biến đổi affine
    mu, sigma = em_mvn(X)
    patterns, inverse = _patterns(X)
    d2, df = 0.0, 0
    for k, obs in enumerate(patterns):
        if not obs.any():
            continue
        rows = X[inverse == k][:, obs]
        diff = rows.mean(axis=0) - mu[obs]
        d2 += len(rows) * diff @ np.linalg.pinv(sigma[np.ix_(obs, obs)]) @ diff
        df += int(obs.sum())
    df -= X.shape[1]
    return {"statistic": d2, "df": df, "p_value": stats.chi2.sf(d2, df), "n_patterns": len(patterns)}


# --------------------------------------------------------------------------- normality → scaler choice
def normality_table(df, continuous_cols, count_cols, alpha=0.05):
    """Kiểm định chuẩn cho từng cột (Shapiro-Wilk nếu n ≤ 5000, ngược lại D'Agostino-Pearson) và đề xuất scaler.

    Quy tắc chọn scaler:
      p ≥ α → StandardScaler;  IQR = 0 (dồn tại một giá trị) → MinMaxScaler;  |skew| ≤ 1 → StandardScaler;
      liên tục và |skew| > 1 → QuantileTransformer(normal);  còn lại (đếm, lệch) → RobustScaler.
    """
    rows = []
    for col in list(continuous_cols) + list(count_cols):
        x = df[col].dropna().to_numpy(dtype=float)
        n = len(x)
        test, (stat, p) = ("Shapiro-Wilk", stats.shapiro(x)) if n <= 5000 else ("D'Agostino-Pearson", stats.normaltest(x))
        skew, kurt = stats.skew(x), stats.kurtosis(x)
        iqr = np.subtract(*np.percentile(x, [75, 25]))
        if p >= alpha:
            scaler = "StandardScaler"
        elif iqr == 0:
            scaler = "MinMaxScaler"
        elif abs(skew) <= 1:
            scaler = "StandardScaler"
        elif col in continuous_cols:
            scaler = "QuantileTransformer(normal)"
        else:
            scaler = "RobustScaler"
        rows.append({"cột": col, "loại": "liên tục" if col in continuous_cols else "đếm", "n": n, "kiểm định": test,
                     "statistic": stat, "p_value": p, "skewness": skew, "kurtosis_dư": kurt, "IQR": iqr,
                     "kết luận": "chuẩn" if p >= alpha else "không chuẩn", "scaler đề xuất": scaler})
    return pd.DataFrame(rows).set_index("cột")


# --------------------------------------------------------------------------- association / collinearity
def cramers_v(x, y):
    """Cramér's V hiệu chỉnh độ chệch giữa hai biến phân loại, nằm trong [0, 1]."""
    table = pd.crosstab(x, y).to_numpy()
    n = table.sum()
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr, k_corr = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def vif(X):
    """VIF_j = [R⁻¹]_jj với R là ma trận tương quan. Trả về np.inf cho mọi cột nếu R suy biến (đa cộng tuyến hoàn hảo)."""
    X = np.asarray(X, dtype=float)
    X = X[:, X.std(axis=0) > 0]
    R = np.corrcoef(X, rowvar=False)
    if np.linalg.matrix_rank(R, tol=1e-10) < R.shape[0]:
        return np.full(R.shape[0], np.inf)
    return np.diag(np.linalg.inv(R))


# --------------------------------------------------------------------------- encoders
class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Mã mỗi giá trị bằng số thứ tự 1..k (0 dành cho giá trị chưa thấy khi fit), rồi viết ra ⌈log₂(k+1)⌉ bit."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.categories_ = [pd.Index(X[c].dropna().unique()) for c in X.columns]
        self.n_bits_ = [max(1, int(np.ceil(np.log2(len(cats) + 1)))) for cats in self.categories_]
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        blocks = []
        for c, cats, n_bits in zip(X.columns, self.categories_, self.n_bits_):
            codes = cats.get_indexer(X[c]) + 1
            blocks.append((codes[:, None] >> np.arange(n_bits)[::-1]) & 1)
        return np.hstack(blocks).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_bit{i}" for c, n in zip(self.feature_names_in_, self.n_bits_) for i in range(n)], dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Thay mỗi giá trị bằng tần suất tương đối của nó trong tập fit (0 nếu chưa thấy)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.freqs_ = [X[c].value_counts(normalize=True) for c in X.columns]
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        return np.column_stack([X[c].map(f).fillna(0).to_numpy(float) for c, f in zip(X.columns, self.freqs_)])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.feature_names_in_], dtype=object)


# --------------------------------------------------------------------------- misc
def jaccard(a, b):
    """Jaccard giữa hai mặt nạ boolean: |A ∩ B| / |A ∪ B|."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def knee_point(values):
    """Chỉ số điểm khuỷu của đường cong tăng dần: điểm xa nhất so với đoạn nối hai đầu mút."""
    y = np.sort(np.asarray(values, dtype=float))
    x = np.arange(len(y))
    dx, dy = x[-1] - x[0], y[-1] - y[0]
    d = np.abs(dx * (y - y[0]) - dy * (x - x[0])) / np.hypot(dx, dy)  # khoảng cách tới đường thẳng nối hai đầu mút
    return int(np.argmax(d)), y


def duplicate_groups(df):
    """Mã nhóm: các dòng giống hệt nhau nhận cùng một mã (dùng cho chia train/test theo nhóm)."""
    return df.groupby(list(df.columns), dropna=False, sort=False).ngroup().to_numpy()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    data = rng.multivariate_normal([0, 0, 0], [[1, .6, .3], [.6, 1, .2], [.3, .2, 1]], size=3000)
    mcar = data.copy(); mcar[rng.random(3000) < 0.2, 2] = np.nan
    mar = data.copy(); mar[data[:, 0] > 0.5, 2] = np.nan
    assert little_mcar_test(mcar)["p_value"] > 0.05 and little_mcar_test(mar)["p_value"] < 1e-6
    enc = BinaryEncoder().fit(pd.DataFrame({"c": list("abcde")}))
    assert enc.transform(pd.DataFrame({"c": ["a", "e", "z"]})).tolist() == [[0, 0, 1], [1, 0, 1], [0, 0, 0]]
    assert np.isinf(vif(np.column_stack([data, data[:, 0] + data[:, 1]]))).all()
    assert knee_point([1] * 90 + list(range(2, 12)))[0] == 89
    print("prep_utils self-check OK")
