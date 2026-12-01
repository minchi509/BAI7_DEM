# -*- coding: utf-8 -*-
"""
AS3179 Mô hình thống kê - Bài 7: Mô hình tuyến tính tổng quát cho dữ liệu đếm

Mã nguồn tái lập toàn bộ bảng, hình và con số của báo cáo "Bài 7. Mô hình tuyến tính
tổng quát cho dữ liệu đếm" trên hai bộ dữ liệu:
  (ii)  Yêu cầu bồi thường bảo hiểm: hồi quy Poisson với số hạng bù (offset)
  (iii) Số khiếu nại tuần mô phỏng tại 200 cửa hàng: quá phân tán, tựa Poisson, nhị thức âm

Bố cục mã theo đúng bố cục báo cáo:
  1. Mô tả dữ liệu            2.1-2.6 Kiểm chứng trên dữ liệu (ii)
  3.1-3.6 Kiểm chứng trên dữ liệu (iii)        4. Đối chiếu hai bài toán số đếm

Cách chạy:   python bai7_count_models.py
Thư viện:    numpy, scipy, pandas, matplotlib
Kết quả ghi vào thư mục outputs/ (cùng cấp với tệp này):
  data/     dữ liệu gốc và đã xử lý
  figures/  Hình 1-3 của báo cáo (hinh1_..., hinh2_..., hinh3_..., dạng PDF)
  results/  Bảng 2-6 của báo cáo (bang2_... đến bang6_...), results.json (mọi con số
            trong báo cáo), run_log.txt (nhật ký lần chạy)
"""

import atexit
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

import matplotlib
IN_NOTEBOOK = "ipykernel" in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use("Agg")                # chạy bằng lệnh python: chỉ vẽ ra tệp
import matplotlib.pyplot as plt

# ============================================================================
# 0. Thiết lập: thư mục, hạt giống ngẫu nhiên, kiểu hình
# ============================================================================
try:
    BASE = Path(__file__).resolve().parent
except NameError:                        # khi chạy trong Jupyter / Colab
    BASE = Path.cwd()
OUT = BASE / "outputs"
DIR_DATA, DIR_FIG, DIR_RES = OUT / "data", OUT / "figures", OUT / "results"
for d in (DIR_DATA, DIR_FIG, DIR_RES):
    d.mkdir(parents=True, exist_ok=True)

SEED_DATA = 7            # sinh dữ liệu (iii)
SEED_RQR = 2026          # ngẫu nhiên hóa phần dư phân vị (Mục 3.5)
SEED_INS_SIM = 2027      # mô phỏng từ mô hình đã khớp cho dữ liệu (ii) (Mục 2.4 đến 2.6)
SEED_MIX = 2028          # hỗn hợp Poisson-gamma (Mục 3.1)
SEED_X2 = 2029           # phân phối của X^2 khi Poisson đúng (Mục 3.2)
SEED_MC = 2030           # mô phỏng độ bao phủ (Mục 3.6)
SEED_AGG = 2033          # tổng số khiếu nại tuần (Mục 4)
N_MC = 1000              # số lần lặp cho mỗi kịch bản mô phỏng
Z975 = stats.norm.ppf(0.975)

R = {}                   # mọi con số dùng trong báo cáo được lưu vào đây


class Tee:
    """Ghi đồng thời ra màn hình và tệp nhật ký."""
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        atexit.register(self.close)           # đóng tệp nhật ký khi chương trình kết thúc

    def write(self, s):
        self.stdout.write(s)
        if not self.file.closed:
            self.file.write(s)

    def flush(self):
        self.stdout.flush()
        if not self.file.closed:
            self.file.flush()

    def close(self):
        if sys.stdout is self:
            sys.stdout = self.stdout
        self.file.close()


try:                                     # Windows: tránh lỗi mã hóa khi in tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass
sys.stdout = Tee(DIR_RES / "run_log.txt")
print(f"Python {sys.version.split()[0]}, numpy {np.__version__}, scipy {__import__('scipy').__version__},"
      f" pandas {pd.__version__}, matplotlib {matplotlib.__version__}")


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
C_INK, C_GRAY, C_GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": C_GRAY, "axes.labelcolor": C_INK, "xtick.color": C_GRAY,
    "ytick.color": C_GRAY, "axes.grid": True, "grid.color": C_GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.8, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200, "pdf.fonttype": 42,
    "axes.axisbelow": True,
})


def save_fig(fig, name):
    fig.savefig(DIR_FIG / f"{name}.pdf", metadata={"CreationDate": None})  # không ghi giờ: chạy lại ra tệp giống hệt
    if IN_NOTEBOOK:                      # Jupyter / Colab: hiện hình ngay dưới ô lệnh
        from IPython.display import display
        display(fig)
    plt.close(fig)
    print(f"  [hình] {name}.pdf")


# ============================================================================
# Các hàm cài đặt từ công thức bài giảng
# ============================================================================
def poisson_loglik(y, mu):
    """Log-hàm hợp lý Poisson: l(mu; y) = sum{ y log mu - mu - log y! }."""
    return np.sum(special.xlogy(y, mu) - mu - special.gammaln(y + 1))


def poisson_deviance(y, mu):
    """Độ lệch Poisson: D = 2 sum{ y log(y/mu) - (y - mu) }, quy ước 0 log 0 = 0."""
    return 2.0 * np.sum(special.xlogy(y, y) - special.xlogy(y, mu) - (y - mu))


# >>> excerpt: irls
def irls_poisson(y, X, offset=None, mu_start=None, tol=1e-8, max_iter=100):
    """IRLS = chấm điểm Fisher cho GLM Poisson, liên kết log.
    Với V(mu) = mu, g'(mu) = 1/mu:  W = diag(mu),  z = eta - o + (y - mu)/mu."""
    y = np.asarray(y, float)
    o = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    mu = y + 0.1 if mu_start is None else np.asarray(mu_start, float)  # như glm()
    eta = np.log(mu)
    dev_old = np.inf
    for it in range(1, max_iter + 1):
        W = mu                                   # trọng số IRLS
        z = (eta - o) + (y - mu) / mu            # đáp ứng làm việc, đã trừ log t
        XtW = X.T * W
        beta = np.linalg.solve(XtW @ X, XtW @ z)  # beta = (X'WX)^{-1} X'Wz
        eta = o + X @ beta
        mu = np.exp(eta)
        dev = poisson_deviance(y, mu)
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:   # tiêu chí dừng của glm()
            break
        dev_old = dev
    return beta, mu, it
# <<< excerpt


def fit_poisson(y, X, offset=None, names=None):
    """Khớp GLM Poisson; trả về các đại lượng cần cho suy luận và chẩn đoán."""
    y = np.asarray(y, float)
    n, p = X.shape
    beta, mu, n_iter = irls_poisson(y, X, offset)
    cov = np.linalg.inv(X.T @ (mu[:, None] * X))  # I(beta)^{-1} = (X' diag(mu) X)^{-1}
    df = n - p
    r_pear = (y - mu) / np.sqrt(mu)
    d_i = 2.0 * (special.xlogy(y, y) - special.xlogy(y, mu) - (y - mu))
    r_dev = np.sign(y - mu) * np.sqrt(np.maximum(d_i, 0))
    X2 = np.sum(r_pear ** 2)
    hat = mu * np.einsum("ij,jk,ik->i", X, cov, X)   # đòn bẩy từ trọng số IRLS cuối
    ll = poisson_loglik(y, mu)
    return dict(beta=beta, cov=cov, se=np.sqrt(np.diag(cov)), mu=mu, eta=np.log(mu),
                n=n, p=p, df=df, deviance=poisson_deviance(y, mu), X2=X2,
                phi=X2 / df if df > 0 else np.nan, loglik=ll, aic=-2 * ll + 2 * p,
                r_pear=r_pear, r_dev=r_dev, hat=hat, n_iter=n_iter, names=names, X=X, y=y)


def coef_table(fit, scale=1.0):
    """Bảng hệ số: ước lượng, SE, z, p, RR và KTC Wald 95%."""
    se = fit["se"] * np.sqrt(scale)
    z = fit["beta"] / se
    tab = pd.DataFrame({"beta": fit["beta"], "se": se, "z": z,
                        "p": 2 * stats.norm.sf(np.abs(z))}, index=fit["names"])
    tab["RR"] = np.exp(tab["beta"])
    tab["RR_lo"] = np.exp(tab["beta"] - Z975 * se)
    tab["RR_hi"] = np.exp(tab["beta"] + Z975 * se)
    return tab


def numerical_hessian(f, x, h=1e-4):
    """Ma trận Hessian bằng sai phân trung tâm (để đối chiếu công thức giải tích)."""
    x = np.asarray(x, float)
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej)
                       + f(x - ei - ej)) / (4 * h * h)
    return H


def profile_ci_poisson(y, X, offset, j, level=0.95):
    """Khoảng hàm hợp lý hồ sơ cho beta_j: {b : D(b) - D(beta_hat) <= chi2_1(level)};
    với mỗi b cố định, b * x_j được đưa vào số hạng bù và khớp lại các hệ số còn lại."""
    full = fit_poisson(y, X, offset)
    q = stats.chi2.ppf(level, 1)
    X_rest = np.delete(X, j, axis=1)

    def excess_dev(b):
        _, mu_b, _ = irls_poisson(y, X_rest, offset + b * X[:, j])
        return poisson_deviance(y, mu_b) - full["deviance"] - q

    b_hat, se = full["beta"][j], full["se"][j]
    lo = optimize.brentq(excess_dev, b_hat - 8 * se, b_hat)
    hi = optimize.brentq(excess_dev, b_hat, b_hat + 8 * se)
    return lo, hi


# >>> excerpt: nb_loglik
def nb_loglik(y, mu, kappa):
    """Log-hàm hợp lý nhị thức âm, phương sai V(mu) = mu + mu^2/kappa."""
    return np.sum(special.gammaln(y + kappa) - special.gammaln(kappa)
                  - special.gammaln(y + 1) + kappa * np.log(kappa / (kappa + mu))
                  + special.xlogy(y, mu / (kappa + mu)))
# <<< excerpt


def nb_negloglik_and_grad(par, y, X):
    """Âm log-hàm hợp lý và gradient theo (beta, log kappa)."""
    beta, log_k = par[:-1], par[-1]
    k = np.exp(log_k)
    mu = np.exp(X @ beta)
    ll = nb_loglik(y, mu, k)
    g_beta = X.T @ ((y - mu) / (1 + mu / k))          # hàm điểm, liên kết log không chính tắc
    g_k = np.sum(special.digamma(y + k) - special.digamma(k)
                 + np.log(k / (k + mu)) + (mu - y) / (k + mu))
    return -ll, -np.r_[g_beta, g_k * k]


def fit_negbin(y, X, names=None):
    """MLE đồng thời (beta, kappa) bằng L-BFGS-B; SE từ thông tin quan sát."""
    y = np.asarray(y, float)
    n, p = X.shape
    b0 = fit_poisson(y, X)["beta"]
    mu0 = np.exp(X @ b0)
    k0 = np.sum(mu0 ** 2) / max(np.sum((y - mu0) ** 2 - mu0), 1e-3)  # ước lượng moment
    start = np.r_[b0, np.log(np.clip(k0, 1e-2, 1e5))]
    res = optimize.minimize(nb_negloglik_and_grad, start, args=(y, X), jac=True,
                            method="L-BFGS-B", bounds=[(None, None)] * p + [(-6.0, 16.0)],
                            options=dict(maxiter=2000, gtol=1e-10, ftol=1e-14))
    par = res.x
    grad = lambda q: nb_negloglik_and_grad(q, y, X)[1]
    H = np.zeros((p + 1, p + 1))                       # Hessian của -l (sai phân gradient)
    for i in range(p + 1):
        e = np.zeros(p + 1); e[i] = 1e-5
        H[:, i] = (grad(par + e) - grad(par - e)) / 2e-5
    H = (H + H.T) / 2
    beta, kappa = par[:-1], np.exp(par[-1])
    mu = np.exp(X @ beta)
    ll = -res.fun
    if np.min(np.linalg.eigvalsh(H)) > 1e-8:          # thông tin quan sát xác định dương
        cov = np.linalg.inv(H)
        se_beta, se_lk = np.sqrt(np.diag(cov))[:-1], np.sqrt(cov[-1, -1])
    else:   # kappa_hat ở biên (dữ liệu gần Poisson): dùng thông tin kỳ vọng của beta
        cov_b = np.linalg.inv(X.T @ ((mu / (1 + mu / kappa))[:, None] * X))
        cov = np.full((p + 1, p + 1), np.nan); cov[:p, :p] = cov_b
        se_beta, se_lk = np.sqrt(np.diag(cov_b)), np.nan
    return dict(beta=beta, kappa=kappa, log_kappa=par[-1], cov=cov, se=se_beta,
                se_log_kappa=se_lk, mu=mu, loglik=ll, aic=-2 * ll + 2 * (p + 1),
                X2=np.sum((y - mu) ** 2 / (mu + mu ** 2 / kappa)), names=names)


def rqr_poisson(y, mu, rng):
    """Phần dư phân vị ngẫu nhiên hóa cho Poisson."""
    lo, hi = stats.poisson.cdf(y - 1, mu), stats.poisson.cdf(y, mu)  # F(y-), F(y)
    u = rng.uniform(lo, hi)
    return stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)), u


# >>> excerpt: rqr_negbin
def rqr_negbin(y, mu, kappa, rng):
    """Phần dư phân vị ngẫu nhiên hóa cho NB:
    scipy nbinom(n = kappa, p = kappa/(kappa + mu)) có kỳ vọng mu."""
    p = kappa / (kappa + mu)
    lo, hi = stats.nbinom.cdf(y - 1, kappa, p), stats.nbinom.cdf(y, kappa, p)
    u = rng.uniform(lo, hi)
    return stats.norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)), u
# <<< excerpt


# >>> excerpt: sandwich
def sandwich_cov_poisson(fit):
    """SE vững (sandwich, dạng của White): A^{-1} B A^{-1}, A = X' diag(mu) X,
    B = X' diag{(y - mu)^2} X. Chỉ cần mô hình kỳ vọng đúng."""
    X, r = fit["X"], fit["y"] - fit["mu"]
    A_inv = fit["cov"]
    B = X.T @ ((r ** 2)[:, None] * X)
    return A_inv @ B @ A_inv
# <<< excerpt


def garwood_ci(y, level=0.95):
    """KTC chính xác cho kỳ vọng Poisson (dùng để vẽ tỷ suất quan sát, Hình 1)."""
    a = 1 - level
    lo = np.where(y > 0, stats.chi2.ppf(a / 2, 2 * y) / 2, 0.0)
    hi = stats.chi2.ppf(1 - a / 2, 2 * (y + 1)) / 2
    return lo, hi


T_START = time.time()

# ============================================================================
# 1. MÔ TẢ VÀ XỬ LÝ DỮ LIỆU
# ============================================================================
# --- 1.1 Dữ liệu (ii): yêu cầu bồi thường bảo hiểm ------------------------------
header("1.1 DỮ LIỆU (ii) - YÊU CẦU BỒI THƯỜNG BẢO HIỂM")
ins = pd.DataFrame({
    "cell":         ["trẻ, đô thị", "trẻ, nông thôn", "lớn tuổi, đô thị", "lớn tuổi, nông thôn"],
    "age_group":    ["young", "young", "older", "older"],
    "area":         ["urban", "rural", "urban", "rural"],
    "claims":       [64, 24, 90, 40],          # y: số yêu cầu bồi thường
    "policy_years": [400, 200, 1200, 800],     # t: mức phơi nhiễm (năm-hợp đồng)
})
ins["young"] = (ins["age_group"] == "young").astype(int)
ins["urban"] = (ins["area"] == "urban").astype(int)
ins["log_t"] = np.log(ins["policy_years"])                   # số hạng bù
ins["rate_per_100"] = 100 * ins["claims"] / ins["policy_years"]
ins[["cell", "age_group", "area", "claims", "policy_years"]].to_csv(
    DIR_DATA / "insurance_claims_raw.csv", index=False, encoding="utf-8-sig")
ins.to_csv(DIR_DATA / "insurance_claims_processed.csv", index=False, encoding="utf-8-sig")
print(ins.to_string(index=False))

y_ins = ins["claims"].to_numpy(float)
t_ins = ins["policy_years"].to_numpy(float)
o_ins = np.log(t_ins)
X_main = np.column_stack([np.ones(4), ins["young"], ins["urban"]])
names_main = ["hệ số chặn", "trẻ", "đô thị"]

# Phân tích khám phá: tỷ số tỷ suất thô và cơ cấu phơi nhiễm
crude_age = (y_ins[ins.young == 1].sum() / t_ins[ins.young == 1].sum()) / (
    y_ins[ins.young == 0].sum() / t_ins[ins.young == 0].sum())
crude_area = (y_ins[ins.urban == 1].sum() / t_ins[ins.urban == 1].sum()) / (
    y_ins[ins.urban == 0].sum() / t_ins[ins.urban == 0].sum())
urban_share = [t_ins[(ins.young == g) & (ins.urban == 1)].sum() / t_ins[ins.young == g].sum()
               for g in (1, 0)]
print(f"RR thô: tuổi {crude_age:.4f}, khu vực {crude_area:.4f}; tỷ lệ phơi nhiễm đô thị:"
      f" trẻ {urban_share[0]:.3f}, lớn tuổi {urban_share[1]:.3f}")
R["ins_crude"] = [crude_age, crude_area]
R["ins_urban_share"] = urban_share

# --- 1.2 Dữ liệu (iii): số khiếu nại tuần mô phỏng -----------------------------
header("1.2 DỮ LIỆU (iii) - SỐ KHIẾU NẠI TUẦN TẠI 200 CỬA HÀNG (MÔ PHỎNG)")
rng = np.random.default_rng(SEED_DATA)          # hạt giống 7
n = 200
x = rng.uniform(-1, 1, n)                       # quy mô cửa hàng chuẩn hóa về [-1, 1]
mu_true = np.exp(1.5 + 0.6 * x)                 # kỳ vọng thật
lam = rng.gamma(2.0, mu_true / 2.0)             # tỷ suất riêng: Gamma(dạng 2, tỷ lệ mu/2)
y = rng.poisson(lam)                            # số khiếu nại quan sát
KAPPA_TRUE = 2.0
cmp_df = pd.DataFrame({"store_id": np.arange(1, n + 1), "store_size_x": x, "complaints_y": y})
cmp_df.to_csv(DIR_DATA / "complaints_simulated.csv", index=False)
cmp_df.assign(true_mu=mu_true, latent_rate_lambda=lam).to_csv(
    DIR_DATA / "complaints_simulated_with_latent_truth.csv", index=False)
X = np.column_stack([np.ones(n), x])
names_c = ["hệ số chặn", "x (quy mô)"]
E_mu = np.exp(1.5) * np.sinh(0.6) / 0.6                     # E mu(x), x ~ U(-1, 1)
E_mu2 = np.exp(3.0) * np.sinh(1.2) / 1.2
desc = dict(mean_y=y.mean(), var_y=y.var(ddof=1), ratio=y.var(ddof=1) / y.mean(),
            ratio_pois_theory=1 + (E_mu2 - E_mu ** 2) / E_mu,   # nếu Y ~ Poisson(mu(x))
            zeros=int((y == 0).sum()), zero_frac=(y == 0).mean(), max_y=int(y.max()),
            # mức khiếu nại chung của mẫu: sum Lambda / sum mu, kỳ vọng 1,
            # SD = sqrt(sum mu^2 / kappa) / sum mu (vì Var Lambda_i = mu_i^2 / kappa)
            frailty_ratio=lam.sum() / mu_true.sum(),
            frailty_ratio_sd=np.sqrt(np.sum(mu_true ** 2 / KAPPA_TRUE)) / mu_true.sum())
print({k: round(float(v), 4) for k, v in desc.items()})
R["B_desc"] = desc


# ============================================================================
# 2. KIỂM CHỨNG TRÊN DỮ LIỆU (ii)
# ============================================================================
# --- 2.1 Phân phối Poisson thuộc họ phân tán mũ ------------------------------------
header("2.1 Poisson thuộc họ mũ: theta = log mu, b(theta) = e^theta, a(phi) = 1")
# >>> excerpt: expfam
# Họ mũ: f(y) = exp{y*theta - b(theta) + c(y)}
# Poisson: theta = log mu, b(theta) = exp(theta), c(y) = -log y!
mu_ef = y_ins                                  # 4 mức kỳ vọng: số đếm của 4 ô
theta = np.log(mu_ef)                          # tham số tự nhiên
yg = np.arange(0, 400)[:, None]
pmf_ef = np.exp(yg * theta - np.exp(theta) - special.gammaln(yg + 1))
h = 1e-4                                       # bước sai phân
b1 = (np.exp(theta + h) - np.exp(theta - h)) / (2 * h)                     # b'
b2 = (np.exp(theta + h) - 2 * np.exp(theta) + np.exp(theta - h)) / h ** 2  # b''
mean_pmf = (yg * pmf_ef).sum(0)                       # E(Y) tính từ hàm khối
var_pmf = ((yg - mean_pmf) ** 2 * pmf_ef).sum(0)      # Var(Y) tính từ hàm khối
# <<< excerpt
R["E1"] = dict(pmf_diff=float(np.max(np.abs(pmf_ef - stats.poisson.pmf(yg, mu_ef)))),
               b1_rel=float(np.max(np.abs(b1 - mu_ef) / mu_ef)),
               b2_rel=float(np.max(np.abs(b2 - mu_ef) / mu_ef)),
               mean_err=float(np.max(np.abs(mean_pmf - mu_ef))),
               var_err=float(np.max(np.abs(var_pmf - mu_ef))))
print({k: f"{v:.2e}" for k, v in R["E1"].items()})

# --- 2.2 Hồi quy Poisson với số hạng bù và tỷ số tỷ suất -----------------------
header("2.2 Hồi quy Poisson: log mu = log t + b0 + b1*trẻ + b2*đô thị")
# >>> excerpt: fit_main
fit_ins = fit_poisson(y_ins, X_main, offset=o_ins, names=names_main)
tab_ins = coef_table(fit_ins)                 # beta, SE, z, p, RR, KTC Wald 95%
prof = [profile_ci_poisson(y_ins, X_main, o_ins, j) for j in range(3)]
tab_ins["RR_prof_lo"] = np.exp([c[0] for c in prof])
tab_ins["RR_prof_hi"] = np.exp([c[1] for c in prof])
# <<< excerpt
print(tab_ins.round(4).to_string())
tab_ins.to_csv(DIR_RES / "bang2_hoi_quy_poisson_bao_hiem.csv", encoding="utf-8-sig")
R["A2"] = {k: tab_ins[k].tolist() for k in tab_ins.columns}
R["A2_RR_combined"] = float(np.exp(fit_ins["beta"][1] + fit_ins["beta"][2]))
R["A2_n_iter"] = fit_ins["n_iter"]
# Dự báo cho 50 năm-hợp đồng nhóm trẻ, nông thôn; KTC lập trên thang liên kết
x0 = np.array([1.0, 1.0, 0.0])
eta0 = np.log(50) + x0 @ fit_ins["beta"]
se_eta0 = np.sqrt(x0 @ fit_ins["cov"] @ x0)
mu0, mu0_lo, mu0_hi = np.exp(eta0 + np.array([0, -Z975, Z975]) * se_eta0)
print(f"IRLS hội tụ sau {fit_ins['n_iter']} vòng; dự báo mu0 = {mu0:.3f} ({mu0_lo:.3f}, {mu0_hi:.3f})")
R["A11"] = dict(mu0=mu0, lo=mu0_lo, hi=mu0_hi)

# --- 2.3 Tính chất của ước lượng hợp lý cực đại -----------------------------------
header("2.3 Hàm điểm, Hessian, tổng biên, nghiệm dạng đóng")
# >>> excerpt: score_info
beta_hat, mu_hat = fit_ins["beta"], fit_ins["mu"]
U_hat = X_main.T @ (y_ins - mu_hat)                       # hàm điểm tại MLE
H_analytic = -X_main.T @ (mu_hat[:, None] * X_main)       # -X' diag(mu) X
loglik_beta = lambda bb: poisson_loglik(y_ins, np.exp(o_ins + X_main @ bb))
H_numeric = numerical_hessian(loglik_beta, beta_hat)      # sai phân bậc hai
eig = np.linalg.eigvalsh(H_analytic)                      # mọi trị riêng < 0
# <<< excerpt
# Hessian không phụ thuộc y: đổi y, giữ beta, Hessian số vẫn như cũ
y_alt = y_ins + np.array([7, -3, 11, 5])
loglik_alt = lambda bb: poisson_loglik(y_alt, np.exp(o_ins + X_main @ bb))
H_numeric_alt = numerical_hessian(loglik_alt, beta_hat)
# Tổng biên: nhóm có cột trong X và một ô không có cột riêng để đối chứng
groups = {"toàn bộ": np.ones(4, bool), "trẻ": ins["young"] == 1,
          "đô thị": ins["urban"] == 1, "ô trẻ, đô thị": np.arange(4) == 0}
sum_y = [y_ins[g].sum() for g in groups.values()]
sum_mu = [mu_hat[g].sum() for g in groups.values()]
raw_resid = y_ins - mu_hat                                # tổng phải bằng 0
# >>> excerpt: closed_form
X_age = X_main[:, :2]
fit_age = fit_poisson(y_ins, X_age, offset=o_ins, names=["hệ số chặn", "trẻ"])
Y1, T1 = y_ins[ins.young == 1].sum(), t_ins[ins.young == 1].sum()   # 88, 600
Y0, T0 = y_ins[ins.young == 0].sum(), t_ins[ins.young == 0].sum()   # 130, 2000
closed = {                                     # (giá trị từ IRLS, công thức đóng)
    "exp(b0) = Y0/T0": (np.exp(fit_age["beta"][0]), Y0 / T0),
    "RR = (Y1/T1)/(Y0/T0)": (np.exp(fit_age["beta"][1]), (Y1 / T1) / (Y0 / T0)),
    "se(b1) = sqrt(1/Y1 + 1/Y0)": (fit_age["se"][1], np.sqrt(1 / Y1 + 1 / Y0))}
fit_null = fit_poisson(y_ins, np.ones((4, 1)), offset=o_ins, names=["hệ số chặn"])
closed["lambda = sum y / sum t"] = (np.exp(fit_null["beta"][0]),
                                    y_ins.sum() / t_ins.sum())
closed["se(b0) = 1/sqrt(sum y)"] = (fit_null["se"][0], 1 / np.sqrt(y_ins.sum()))
# <<< excerpt
checks = pd.DataFrame(
    [["max |U_j(beta_hat)|", np.max(np.abs(U_hat)), 0.0],
     ["sai lệch Hessian công thức - sai phân (y gốc)", np.max(np.abs(H_numeric - H_analytic)), 0.0],
     ["sai lệch Hessian công thức - sai phân (y đã đổi)", np.max(np.abs(H_numeric_alt - H_analytic)), 0.0],
     ["trị riêng lớn nhất của Hessian", eig.max(), np.nan]]
    + [[f"tổng mu_hat: {g}", m, s] for g, m, s in zip(list(groups)[:3], sum_mu, sum_y)]
    + [["mu_hat của ô trẻ, đô thị (không bắt buộc bằng y)", sum_mu[3], sum_y[3]]]
    + [[k, v[0], v[1]] for k, v in closed.items()],
    columns=["đại lượng", "tính từ mô hình", "lý thuyết"])
print(checks.to_string(index=False))
checks.to_csv(DIR_RES / "bang3_tinh_chat_uoc_luong_hop_ly_cuc_dai.csv", index=False, encoding="utf-8-sig")
R["A3_U_max"] = float(np.max(np.abs(U_hat)))
R["A3_H_diff"] = float(np.max(np.abs(H_numeric - H_analytic)))
R["A3_H_diff_alt"] = float(np.max(np.abs(H_numeric_alt - H_analytic)))
R["A3_eig"] = eig.tolist()
R["A4"] = {"groups": list(groups), "sum_y": sum_y, "sum_mu": sum_mu}
R["A4_raw_resid"] = raw_resid.tolist()
R["A5"] = {"labels": list(closed), "irls": [v[0] for v in closed.values()],
           "closed": [v[1] for v in closed.values()]}

# --- 2.4 Vai trò của số hạng bù ---------------------------------------------------
header("2.4 Bỏ số hạng bù; Var(Y/t) = lambda/t; OLS so với MLE Poisson")
# >>> excerpt: no_offset
fit_nooff = fit_poisson(y_ins, X_main, offset=None, names=names_main)
T_young, T_old = t_ins[ins.young == 1].sum(), t_ins[ins.young == 0].sum()
approx_young = beta_hat[1] + np.log(T_young / T_old)   # xấp xỉ khi bỏ số hạng bù
# <<< excerpt
tab_nooff = coef_table(fit_nooff)
print(tab_nooff.round(4).to_string())
print(f"Độ lệch khi bỏ số hạng bù = {fit_nooff['deviance']:.3f} (df = 1); xấp xỉ: {approx_young:.3f}")
R["A7_nooff"] = {k: tab_nooff[k].tolist() for k in ["beta", "RR", "p"]}
R["A7_nooff_dev"] = fit_nooff["deviance"]
R["A7_approx"] = [approx_young]
# Mô phỏng từ mô hình đã khớp: Var(Y/t) và so sánh OLS trên log(Y/t) với MLE Poisson.
# Cũng dùng các mẫu này cho Mục 2.5-2.6 (phân phối của D và phi_hat khi mô hình đúng).
rng_ins = np.random.default_rng(SEED_INS_SIM)
sim_rates = rng_ins.poisson(mu_hat, size=(200_000, 4)) / t_ins
ratio_var = sim_rates.var(0, ddof=1) / (mu_hat / t_ins / t_ins)      # mô phỏng / lý thuyết


def ols(yv, Xm):
    return np.linalg.lstsq(Xm, yv, rcond=None)[0]


est_pois, est_ols, dev_sim, X2_sim = [], [], [], []
for _ in range(5000):
    y_s = rng_ins.poisson(mu_hat)                       # dữ liệu sinh từ mô hình đã khớp
    f_s = fit_poisson(y_s, X_main, offset=o_ins)
    est_pois.append(f_s["beta"]); est_ols.append(ols(np.log(y_s / t_ins), X_main))
    dev_sim.append(f_s["deviance"]); X2_sim.append(f_s["X2"])
est_pois, est_ols = np.array(est_pois), np.array(est_ols)
dev_sim, X2_sim = np.array(dev_sim), np.array(X2_sim)
var_ratio = est_ols.var(0, ddof=1) / est_pois.var(0, ddof=1)
print(f"Var(Y/t) mô phỏng / lý thuyết: {ratio_var.round(3)}; Var OLS / Var Poisson: {var_ratio.round(3)}")
R["A7_rate_var"] = {"ratio": ratio_var.tolist()}
R["A7_eff"] = {"Var OLS / Var Poisson": var_ratio.tolist()}

# --- 2.5 Độ lệch, kiểm định tỷ số hợp lý và tương tác ---------------------------
header("2.5 Phân tích độ lệch cho các mô hình lồng nhau")
X_area = X_main[:, [0, 2]]
X_sat = np.column_stack([X_main, ins["young"] * ins["urban"]])
models = {"chỉ hệ số chặn": np.ones((4, 1)), "tuổi": X_age, "khu vực": X_area,
          "tuổi + khu vực": X_main, "bão hòa (có tương tác)": X_sat}
fits_ins = {k: fit_poisson(y_ins, Xm, offset=o_ins) for k, Xm in models.items()}
dev_tab = pd.DataFrame({"D": [f["deviance"] for f in fits_ins.values()],
                        "df": [f["df"] for f in fits_ins.values()],
                        "AIC": [f["aic"] for f in fits_ins.values()]}, index=list(models))
dev_tab["p (D ~ chi2_df)"] = [stats.chi2.sf(d, df) if df > 0 else np.nan
                             for d, df in zip(dev_tab["D"], dev_tab["df"])]
# >>> excerpt: lr_vs_wald
def lr_test(f_reduced, f_full):
    stat = f_reduced["deviance"] - f_full["deviance"]     # phi = 1 đã biết
    r = f_reduced["df"] - f_full["df"]
    return stat, r, stats.chi2.sf(stat, r)

fm = fits_ins
tests = {"tuổi | khu vực": lr_test(fm["khu vực"], fm["tuổi + khu vực"]),
         "khu vực | tuổi": lr_test(fm["tuổi"], fm["tuổi + khu vực"]),
         "tương tác": lr_test(fm["tuổi + khu vực"], fm["bão hòa (có tương tác)"])}
z_wald = fit_ins["beta"] / fit_ins["se"]
# <<< excerpt
lr_tab = pd.DataFrame(tests, index=["LR", "r", "p_LR"]).T
lr_tab["Wald z^2"] = [z_wald[1] ** 2, z_wald[2] ** 2,
                      (fits_ins["bão hòa (có tương tác)"]["beta"][3]
                       / fits_ins["bão hòa (có tương tác)"]["se"][3]) ** 2]
lr_tab["p_Wald"] = stats.chi2.sf(lr_tab["Wald z^2"], 1)
print(dev_tab.round(4).to_string()); print(lr_tab.round(4).to_string())
dev_tab.to_csv(DIR_RES / "bang4_phan_tich_do_lech_mo_hinh.csv", encoding="utf-8-sig")
lr_tab.to_csv(DIR_RES / "bang4_phan_tich_do_lech_kiem_dinh.csv", encoding="utf-8-sig")
R["A8_dev"] = dev_tab["D"].tolist()
R["A8_aic"] = dev_tab["AIC"].tolist()
R["A8_p"] = dev_tab["p (D ~ chi2_df)"].tolist()
R["A8_lr"] = {k: list(map(float, v)) for k, v in tests.items()}
R["A8_wald_z2"] = lr_tab["Wald z^2"].tolist()
R["A8_wald_p"] = lr_tab["p_Wald"].tolist()
R["A8_obs_ratio"] = [ins.rate_per_100[1] / ins.rate_per_100[3], ins.rate_per_100[0] / ins.rate_per_100[2]]

# --- 2.6 Phần dư và độ phân tán -------------------------------------------------
header("2.6 Phần dư Pearson, phần dư độ lệch, đòn bẩy, độ phân tán")
# >>> excerpt: ins_residuals
# r_P, r_D, h tính trong fit_poisson(); Cook = r_P^2 h / {(số tham số)(1 - h)^2}
rP, h = fit_ins["r_pear"], fit_ins["hat"]
cook = (rP ** 2 / fit_ins["p"]) * h / (1 - h) ** 2
check_D = np.sum(fit_ins["r_dev"] ** 2) - fit_ins["deviance"]      # phải bằng 0
# <<< excerpt
sim_summary = {"P(D > 3.841)": np.mean(dev_sim > stats.chi2.ppf(.95, 1)),
               "P(phi_hat > 1.5)": np.mean(X2_sim > 1.5)}       # phi_hat = X2 / 1
print(f"r_P = {fit_ins['r_pear'].round(4)}, sum r_D^2 - D = {check_D:.1e}, sum h = "
      f"{fit_ins['hat'].sum():.4f}, phi_hat = {fit_ins['phi']:.4f}, Cook = {cook.round(3)}; {sim_summary}")
R["A9_res"] = {"r_Pearson": fit_ins["r_pear"].tolist()}
R["A9_sum_rd2"] = float(np.sum(fit_ins["r_dev"] ** 2))
R["A9_sum_h"] = float(fit_ins["hat"].sum())
R["A9_phi"] = fit_ins["phi"]
R["A9_sim"] = sim_summary
R["A9_min_mu"] = float(mu_hat.min())

# Hình 1 (đặt ở Mục 1.1 của báo cáo): tỷ suất quan sát và tỷ suất khớp, thang log
fig, ax = plt.subplots(figsize=(4.6, 3.0))
xpos = {"rural": 0, "urban": 1}
for grp, col, mk, lab in [("young", C_ORANGE, "o", "trẻ"), ("older", C_BLUE, "s", "lớn tuổi")]:
    d = ins[ins.age_group == grp].sort_values("area")       # rural trước urban
    xs = d["area"].map(xpos).to_numpy()
    lo, hi = garwood_ci(d["claims"].to_numpy())
    rate = d["rate_per_100"].to_numpy()
    ax.errorbar(xs + (0.03 if grp == "young" else -0.03), rate,
                yerr=[rate - 100 * lo / d.policy_years, 100 * hi / d.policy_years - rate],
                fmt=mk, ms=6, color=col, ecolor=col, elinewidth=1, capsize=3,
                markeredgecolor="white", label=f"{lab}: quan sát, khoảng tin cậy 95%")
    fitted = 100 * np.exp(np.column_stack([np.ones(2), d["young"], d["urban"]]) @ beta_hat)
    ax.plot(xs, fitted, color=col, lw=1.8, ls="-" if grp == "young" else "--",
            label=f"{lab}: khớp Poisson")
ax.set_yscale("log")
ax.set_yticks([4, 5, 7.5, 10, 12, 16, 20])
ax.set_yticklabels(["4", "5", "7.5", "10", "12", "16", "20"])
ax.minorticks_off()
ax.set_xticks([0, 1]); ax.set_xticklabels(["nông thôn", "đô thị"])
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("số yêu cầu trên 100 năm-hợp đồng (thang log)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.8)
ax.set_ylim(3.2, 22)
ax.set_xlabel("khu vực")
save_fig(fig, "hinh1_ty_suat_bao_hiem")

# ============================================================================
# 3. KIỂM CHỨNG TRÊN DỮ LIỆU (iii)
# ============================================================================
# --- 3.1 Quá phân tán sinh ra từ hỗn hợp Poisson-gamma --------------------------
header("3.1 Hỗn hợp Poisson-gamma = nhị thức âm")
mu_e, k_e = 4.0, 2.0
yy = np.arange(0, 60)
# >>> excerpt: prop5_check
nb_pmf = stats.nbinom.pmf(yy, k_e, k_e / (k_e + mu_e))     # hàm khối nhị thức âm
gam = stats.gamma(k_e, scale=mu_e / k_e)                   # Gamma(kappa, mu/kappa)
mix = lambda l, k: stats.poisson.pmf(k, l) * gam.pdf(l)    # hàm dưới dấu tích phân
mix_pmf = np.array([integrate.quad(mix, 0, np.inf, args=(k,), limit=200)[0]
                    for k in yy])
rng_mix = np.random.default_rng(SEED_MIX)
Lam = rng_mix.gamma(k_e, mu_e / k_e, 2_000_000)   # Lambda ~ Gamma(kappa, mu/kappa)
Y_mix = rng_mix.poisson(Lam)                      # Y | Lambda ~ Poisson(Lambda)
# <<< excerpt
# NB với kappa cố định là họ mũ, b(theta) = -kappa log(1 - e^theta)
theta_nb = np.log(mu_e / (k_e + mu_e))
b_nb = lambda th: -k_e * np.log(1 - np.exp(th))
hh = 1e-5
b1_nb = (b_nb(theta_nb + hh) - b_nb(theta_nb - hh)) / (2 * hh)                 # = mu
b2_nb = (b_nb(theta_nb + hh) - 2 * b_nb(theta_nb) + b_nb(theta_nb - hh)) / hh ** 2  # = V(mu)
R["B1"] = dict(max_mix_diff=float(np.max(np.abs(nb_pmf - mix_pmf))), mc_mean=Y_mix.mean(),
               mc_var=Y_mix.var(), mc_p0=(Y_mix == 0).mean(), b1=b1_nb, b2=b2_nb)
print(R["B1"])

# --- 3.2 Phát hiện quá phân tán -------------------------------------------------
header("3.2 Hồi quy Poisson cho số khiếu nại; độ phân tán")
# >>> excerpt: cmp_poisson
fit_p = fit_poisson(y, X, names=names_c)
phi_hat = fit_p["X2"] / fit_p["df"]                     # phi_hat = X^2/(n - p - 1)
# độ lệch chuẩn của X^2 khi Poisson đúng, và thống kê z cho quá phân tán
sd_X2 = np.sqrt(np.sum(2 + 1 / fit_p["mu"]))
z_disp = (fit_p["X2"] - fit_p["df"]) / sd_X2
# Kiểm tra lại xấp xỉ trên bằng mô phỏng dưới mô hình Poisson đã khớp
rng_x2 = np.random.default_rng(SEED_X2)
X2_null = np.array([fit_poisson(rng_x2.poisson(fit_p["mu"]), X)["X2"]
                    for _ in range(4000)])
# <<< excerpt
tab_p = coef_table(fit_p)
print(tab_p.round(4).to_string())
print(f"X2 = {fit_p['X2']:.2f}, D = {fit_p['deviance']:.2f}, phi_hat = {phi_hat:.3f}, z = {z_disp:.2f},"
      f" max X2 dưới Poisson = {X2_null.max():.1f}, AIC = {fit_p['aic']:.2f}")
groups10 = pd.qcut(fit_p["mu"], 10, labels=False)          # 10 nhóm theo mu_hat (Hình 2)
mv = pd.DataFrame({"mu_hat": fit_p["mu"], "y": y, "g": groups10}).groupby("g").agg(
    mean_mu=("mu_hat", "mean"), mean_y=("y", "mean"), var_y=("y", "var"))
R["B2"] = dict(beta=fit_p["beta"].tolist(), se=fit_p["se"].tolist(), z=tab_p["z"].tolist(),
               RR=tab_p["RR"].tolist(), RR_lo=tab_p["RR_lo"].tolist(), RR_hi=tab_p["RR_hi"].tolist(),
               X2=fit_p["X2"], D=fit_p["deviance"], phi=phi_hat, aic=fit_p["aic"],
               z_disp=z_disp, X2_null_max=X2_null.max())

# --- 3.3 Tựa Poisson và sai số chuẩn vững ---------------------------------------
header("3.3 Tựa Poisson: cùng beta_hat, SE nhân sqrt(phi_hat); kiểm định F; sandwich")
# >>> excerpt: quasi
tab_q = coef_table(fit_p, scale=phi_hat)                 # SE * sqrt(phi_hat)
fit_p0 = fit_poisson(y, X[:, :1])                        # mô hình rỗng
LR_x = fit_p0["deviance"] - fit_p["deviance"]            # chênh lệch độ lệch
F_x = (LR_x / 1) / phi_hat                               # ~ F(1, n - p - 1)
p_F = stats.f.sf(F_x, 1, fit_p["df"])
# <<< excerpt
se_sand = np.sqrt(np.diag(sandwich_cov_poisson(fit_p)))
print(tab_q.round(4).to_string())
print(f"F = {F_x:.2f}, p = {p_F:.2e}; SE sandwich = {se_sand.round(4)}")
R["B3"] = dict(se=tab_q["se"].tolist(), z=tab_q["z"].tolist(), RR_lo=tab_q["RR_lo"].tolist(),
               RR_hi=tab_q["RR_hi"].tolist(), sqrt_phi=np.sqrt(phi_hat), F=F_x, p_F=p_F,
               p_LR=stats.chi2.sf(LR_x, 1))
R["B6"] = dict(se=se_sand.tolist(), RR_lo=np.exp(fit_p["beta"] - Z975 * se_sand).tolist(),
               RR_hi=np.exp(fit_p["beta"] + Z975 * se_sand).tolist())

# --- 3.4 Hồi quy nhị thức âm ----------------------------------------------------
header("3.4 Hồi quy nhị thức âm: MLE đồng thời beta và kappa")
# >>> excerpt: cmp_nb
fit_nb = fit_negbin(y, X, names=names_c)
kappa_hat, alpha_hat = fit_nb["kappa"], 1 / fit_nb["kappa"]
lk, se_lk = fit_nb["log_kappa"], fit_nb["se_log_kappa"]
kappa_ci = np.exp(lk + np.array([-Z975, Z975]) * se_lk)  # KTC trên thang log
LR_nb_vs_p = 2 * (fit_nb["loglik"] - fit_p["loglik"])     # H0: 1/kappa = 0 (biên)
p_boundary = 0.5 * stats.chi2.sf(LR_nb_vs_p, 1)           # 0.5*chi2_0 + 0.5*chi2_1
# <<< excerpt
RR_nb = np.exp(fit_nb["beta"])
RR_nb_lo, RR_nb_hi = np.exp(fit_nb["beta"] - Z975 * fit_nb["se"]), np.exp(fit_nb["beta"] + Z975 * fit_nb["se"])
phi_nb = fit_nb["X2"] / (n - 3)                              # độ phân tán Pearson dưới NB
# Tần suất kỳ vọng của từng giá trị y (gộp đuôi >= 12): E(số cửa hàng có y = k) = sum_i P(Y_i = k)
kmax = 12
obs_freq = np.array([np.sum(y == k) for k in range(kmax)] + [np.sum(y >= kmax)])
exp_p = np.array([stats.poisson.pmf(k, fit_p["mu"]).sum() for k in range(kmax)]
                 + [stats.poisson.sf(kmax - 1, fit_p["mu"]).sum()])
pnb = kappa_hat / (kappa_hat + fit_nb["mu"])
exp_nb = np.array([stats.nbinom.pmf(k, kappa_hat, pnb).sum() for k in range(kmax)]
                  + [stats.nbinom.sf(kmax - 1, kappa_hat, pnb).sum()])
print(f"NB: beta = {fit_nb['beta'].round(4)}, SE = {fit_nb['se'].round(4)}, kappa = {kappa_hat:.4f}"
      f" ({kappa_ci[0]:.3f}, {kappa_ci[1]:.3f}), AIC = {fit_nb['aic']:.2f}, LR = {LR_nb_vs_p:.2f},"
      f" p = {p_boundary:.1e}, phi_NB = {phi_nb:.3f}, sum mu_NB = {fit_nb['mu'].sum():.3f}")
print(f"Số cửa hàng y = 0: quan sát {obs_freq[0]}, Poisson {exp_p[0]:.2f}, NB {exp_nb[0]:.2f}")
R["B2"]["phi_theory_fit"] = 1 + fit_p["mu"].mean() / kappa_hat
R["B4"] = dict(beta=fit_nb["beta"].tolist(), se=fit_nb["se"].tolist(), RR=RR_nb.tolist(),
               RR_lo=RR_nb_lo.tolist(), RR_hi=RR_nb_hi.tolist(), kappa=kappa_hat,
               kappa_ci=kappa_ci.tolist(), aic=fit_nb["aic"], LR_vs_p=LR_nb_vs_p,
               p_boundary=p_boundary, phi=phi_nb, sum_mu=float(fit_nb["mu"].sum()))
R["B8"] = dict(obs0=int(obs_freq[0]), exp0_p=exp_p[0], exp0_nb=exp_nb[0])
# Dự báo cho các hồ sơ điển hình x = -1, 0, 1 (KTC lập trên thang log) và P(Y = 0)
cov_b_nb = fit_nb["cov"][:2, :2]
pred_nb = []
for xv in (-1.0, 0.0, 1.0):
    x0v = np.array([1.0, xv])
    eta_v, se_v = x0v @ fit_nb["beta"], np.sqrt(x0v @ cov_b_nb @ x0v)
    m_v = np.exp(eta_v)
    pred_nb.append([xv, m_v, np.exp(eta_v - Z975 * se_v), np.exp(eta_v + Z975 * se_v),
                    (kappa_hat / (kappa_hat + m_v)) ** kappa_hat,          # P(Y = 0) theo NB
                    np.exp(-np.exp(x0v @ fit_p["beta"]))])                # P(Y = 0) theo Poisson
print("Dự báo NB [x, mu, KTC thấp, KTC cao, P0 NB, P0 Poisson]:\n", np.round(pred_nb, 4))
R["B4"]["pred"] = pred_nb
pd.DataFrame({
    "beta0": [fit_p["beta"][0]] * 3 + [fit_nb["beta"][0]],
    "beta1": [fit_p["beta"][1]] * 3 + [fit_nb["beta"][1]],
    "se(beta1)": [fit_p["se"][1], tab_q["se"].iloc[1], se_sand[1], fit_nb["se"][1]],
    "RR": [tab_p["RR"].iloc[1]] * 3 + [RR_nb[1]],
    "RR_lo": [tab_p["RR_lo"].iloc[1], tab_q["RR_lo"].iloc[1], R["B6"]["RR_lo"][1], RR_nb_lo[1]],
    "RR_hi": [tab_p["RR_hi"].iloc[1], tab_q["RR_hi"].iloc[1], R["B6"]["RR_hi"][1], RR_nb_hi[1]],
    "phân tán": [1.0, phi_hat, np.nan, kappa_hat],
    "AIC": [fit_p["aic"], np.nan, np.nan, fit_nb["aic"]]},
    index=["Poisson", "tựa Poisson", "Poisson, SE sandwich", "nhị thức âm (phân tán = kappa)"]
).to_csv(DIR_RES / "bang5_so_sanh_mo_hinh_khieu_nai.csv", encoding="utf-8-sig")

# --- 3.5 Phần dư phân vị ngẫu nhiên hóa -----------------------------------------
header("3.5 Phần dư phân vị ngẫu nhiên hóa; khoảng cách Cook của NB")
rng_q = np.random.default_rng(SEED_RQR)
rq_p, u_p = rqr_poisson(y, fit_p["mu"], rng_q)
rq_nb, u_nb = rqr_negbin(y, fit_nb["mu"], kappa_hat, rng_q)
ks_p, ks_nb = stats.kstest(u_p, "uniform"), stats.kstest(u_nb, "uniform")
# Đòn bẩy và Cook của NB từ trọng số IRLS cuối W = mu / (1 + mu/kappa)
W_nb = fit_nb["mu"] / (1 + fit_nb["mu"] / kappa_hat)
cov_w = np.linalg.inv(X.T @ (W_nb[:, None] * X))
hat_nb = W_nb * np.einsum("ij,jk,ik->i", X, cov_w, X)
rP_nb = (y - fit_nb["mu"]) / np.sqrt(fit_nb["mu"] + fit_nb["mu"] ** 2 / kappa_hat)
cook_nb = rP_nb ** 2 / 2 * hat_nb / (1 - hat_nb) ** 2   # chia cho 2 tham số beta
i_max = np.argmax(cook_nb)
fit_nb_drop = fit_negbin(np.delete(y, i_max), np.delete(X, i_max, axis=0))   # bỏ điểm Cook lớn nhất
print(f"SD r^Q: Poisson {rq_p.std(ddof=1):.3f}, NB {rq_nb.std(ddof=1):.3f}; KS p: Poisson {ks_p.pvalue:.1e},"
      f" NB {ks_nb.pvalue:.3f}; Cook max {cook_nb.max():.3f}; beta khi bỏ điểm đó {fit_nb_drop['beta'].round(4)}")
R["B5"] = dict(sd_p=rq_p.std(ddof=1), sd_nb=rq_nb.std(ddof=1), ks_p=ks_p.pvalue, ks_nb=ks_nb.pvalue,
               n_rp3_p=int(np.sum(np.abs(fit_p["r_pear"]) > 3)), n_rp3_nb=int(np.sum(np.abs(rP_nb) > 3)),
               cook_nb_max=cook_nb.max(), drop_beta=fit_nb_drop["beta"].tolist())

# Hình 2 (Mục 3.2 và 3.5): hiệu chuẩn, kỳ vọng-phương sai, Q-Q của r^Q
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
ax = axes[0]
mv_nb = pd.DataFrame({"m": fit_nb["mu"], "y": y, "g": pd.qcut(fit_nb["mu"], 10, labels=False)}
                     ).groupby("g").agg(m=("m", "mean"), yb=("y", "mean"))
ax.plot([0, 8], [0, 8], color=C_GRAY, lw=0.9, ls=":")
ax.plot(mv["mean_mu"], mv["mean_y"], "s", color=C_BLUE, ms=4.5, label="Poisson")
ax.plot(mv_nb["m"], mv_nb["yb"], "o", color=C_ORANGE, ms=3.5, mfc="none", label="NB")
ax.set_xlabel(r"trung bình $\hat\mu$ theo nhóm"); ax.set_ylabel("trung bình y theo nhóm")
ax.set_title("hiệu chuẩn (10 nhóm)")
ax.legend(fontsize=6.4)
ax = axes[1]
gm = np.linspace(0, 8, 100)
ax.plot(gm, gm, color=C_BLUE, label=r"Poisson: $V=\mu$")
ax.plot(gm, phi_hat * gm, color=C_AQUA, ls="-.", label=rf"tựa Poisson: ${phi_hat:.2f}\mu$")
ax.plot(gm, gm + gm ** 2 / kappa_hat, color=C_ORANGE, ls="--", label=rf"NB: $\mu+\mu^2/{kappa_hat:.2f}$")
ax.plot(mv["mean_y"], mv["var_y"], "o", color=C_INK, ms=3.8, label="nhóm dữ liệu")
ax.set_xlabel("trung bình y theo nhóm"); ax.set_ylabel("phương sai y theo nhóm")
ax.set_title("kỳ vọng và phương sai")
ax.legend(fontsize=6.0, loc="upper left")
ax = axes[2]
qn = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
ax.plot([-3, 3], [-3, 3], color=C_GRAY, lw=0.9, ls=":")
ax.plot(qn, np.sort(rq_p), "s", color=C_BLUE, ms=2.6, label="Poisson")
ax.plot(qn, np.sort(rq_nb), "o", color=C_ORANGE, ms=2.6, mfc="none", label="NB")
ax.set_xlabel("phân vị chuẩn"); ax.set_ylabel(r"phần dư phân vị $r^Q$")
ax.set_title(r"Q-Q của $r^Q$")
ax.legend(fontsize=6.4, loc="upper left")
fig.tight_layout()
save_fig(fig, "hinh2_hieu_chuan_phuong_sai_qq")

# Hình 3 (Mục 3.4): dữ liệu và đường kỳ vọng; tần suất quan sát và kỳ vọng
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
ax = axes[0]
jit = np.random.default_rng(1).uniform(-0.18, 0.18, n)     # rung nhẹ để thấy điểm trùng
ax.scatter(x, y + jit, s=9, color=C_GRAY, alpha=0.55, linewidths=0, label="cửa hàng")
gx = np.linspace(-1, 1, 200)
ax.plot(gx, np.exp(fit_p["beta"][0] + fit_p["beta"][1] * gx), color=C_BLUE, label="Poisson")
ax.plot(gx, np.exp(fit_nb["beta"][0] + fit_nb["beta"][1] * gx), color=C_ORANGE, ls="--", label="nhị thức âm")
ax.plot(gx, np.exp(1.5 + 0.6 * gx), color=C_INK, ls=":", lw=1.2, label=r"kỳ vọng thật $e^{1.5+0.6x}$")
ax.set_xlabel("quy mô cửa hàng x"); ax.set_ylabel("số khiếu nại/tuần")
ax.legend(fontsize=6.6, loc="upper left")
ax = axes[1]
kx = np.arange(kmax + 1)
ax.bar(kx, obs_freq, color=C_GRID, edgecolor=C_GRAY, linewidth=0.6, label="quan sát")
ax.plot(kx, exp_p, "s-", color=C_BLUE, ms=4, lw=1.4, label="kỳ vọng Poisson")
ax.plot(kx, exp_nb, "o--", color=C_ORANGE, ms=4, lw=1.4, label="kỳ vọng NB")
ax.set_xticks(kx); ax.set_xticklabels([str(k) for k in range(kmax)] + [f"≥{kmax}"], fontsize=6.0)
ax.tick_params(axis="x", pad=2)
ax.set_xlim(-0.7, kmax + 0.9)
ax.set_xlabel("số khiếu nại y"); ax.set_ylabel("số cửa hàng")
ax.legend(fontsize=6.6)
save_fig(fig, "hinh3_khieu_nai_tan_suat")

# --- 3.6 Kiểm chứng bằng mô phỏng -----------------------------------------------
header(f"3.6 Mô phỏng: {N_MC} lần lặp cho mỗi kịch bản")


def one_replicate(rng_mc, scenario):
    """Sinh một bộ dữ liệu 200 cửa hàng mới, khớp các mô hình, ghi ước lượng và SE."""
    # >>> excerpt: monte_carlo
    xs = rng_mc.uniform(-1, 1, n)
    mus = np.exp(1.5 + 0.6 * xs)                          # kỳ vọng thật
    if scenario == "A":                                   # A: quá phân tán như (iii)
        ys = rng_mc.poisson(rng_mc.gamma(2.0, mus / 2.0))
    else:                                                 # B: Poisson đúng
        ys = rng_mc.poisson(mus)
    # <<< excerpt
    Xs = np.column_stack([np.ones(n), xs])
    fp = fit_poisson(ys, Xs)
    phi = fp["X2"] / fp["df"]
    fn = fit_negbin(ys, Xs)
    return dict(b1_p=fp["beta"][1], se_p=fp["se"][1], se_q=fp["se"][1] * np.sqrt(phi),
                se_s=np.sqrt(sandwich_cov_poisson(fp)[1, 1]),
                b1_nb=fn["beta"][1], se_nb=fn["se"][1], b0_nb=fn["beta"][0], se0_nb=fn["se"][0])


rng_mc = np.random.default_rng(SEED_MC)
mc = {s: pd.DataFrame([one_replicate(rng_mc, s) for _ in range(N_MC)]) for s in "AB"}
covers = lambda est, se, t: float(np.mean(np.abs(est - t) <= Z975 * se))
mc_rows = {}
for s, d in mc.items():
    mc_rows[s] = {"bao phủ b1 Poisson": covers(d.b1_p, d.se_p, 0.6),
                  "bao phủ b1 tựa": covers(d.b1_p, d.se_q, 0.6),
                  "bao phủ b1 sandwich": covers(d.b1_p, d.se_s, 0.6),
                  "bao phủ b1 NB": covers(d.b1_nb, d.se_nb, 0.6),
                  "E(b1) Poisson": d.b1_p.mean(), "SD thực nghiệm b1 (Poisson)": d.b1_p.std(ddof=1),
                  "TB SE Poisson": d.se_p.mean(), "E(b0) NB": d.b0_nb.mean(),
                  "SD thực nghiệm b0 (NB)": d.b0_nb.std(ddof=1),
                  "bao phủ b0 NB": covers(d.b0_nb, d.se0_nb, 1.5)}
mc_tab = pd.DataFrame(mc_rows)
print(mc_tab.round(4).to_string())
mc_tab.to_csv(DIR_RES / "bang6_mo_phong_do_bao_phu.csv", encoding="utf-8-sig")
R["B7"] = mc_rows

# ============================================================================
# 4. ĐỐI CHIẾU HAI BÀI TOÁN SỐ ĐẾM VÀ Ý NGHĨA THỰC TIỄN
# ============================================================================
header("4. Đối chiếu hai bài toán; hệ số phí tương đối; phân vị tổng số khiếu nại")
# Tỷ số phương sai/kỳ vọng của một ô nếu mỗi hợp đồng không đồng nhất như dữ liệu (iii)
policy_rate = y_ins.sum() / t_ins.sum()
R["C_policy_rate"] = policy_rate
R["C_infl_policy_k2"] = 1 + policy_rate / KAPPA_TRUE
# Hệ số phí tương đối theo nhóm rủi ro (so với lớn tuổi, nông thôn)
Xp = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]], float)
rel = np.exp(Xp @ beta_hat - beta_hat[0])
R["A12"] = dict(rel=rel.tolist())
# Phân phối tổng số khiếu nại trong một tuần của 200 cửa hàng theo hai mô hình đã khớp
rng_agg = np.random.default_rng(SEED_AGG)
n_weeks = 100_000
tot_pois = rng_agg.poisson(fit_p["mu"], size=(n_weeks, n)).sum(1)          # theo Poisson
lam_nb = rng_agg.gamma(kappa_hat, fit_nb["mu"] / kappa_hat, size=(n_weeks, n))
tot_nb = rng_agg.poisson(lam_nb).sum(1)                                    # theo NB
agg = {k: [v.mean(), v.std(ddof=1), *np.quantile(v, [0.95, 0.99, 0.995])]
       for k, v in [("Poisson", tot_pois), ("nhị thức âm", tot_nb)]}
R["B9"] = agg
R["B9_p_exceed"] = float(np.mean(tot_nb > np.quantile(tot_pois, 0.99)))
print(f"Hệ số phí tương đối: {rel.round(3)}; phân vị 99%: Poisson {agg['Poisson'][3]:.0f},"
      f" NB {agg['nhị thức âm'][3]:.0f}; xác suất vượt mức Poisson dưới NB = {R['B9_p_exceed']:.4f}")

# ============================================================================
# Lưu toàn bộ con số của báo cáo
# ============================================================================
def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, np.ndarray):
        return to_builtin(o.tolist())
    return o


with open(DIR_RES / "results.json", "w", encoding="utf-8") as fh:
    json.dump(to_builtin(R), fh, ensure_ascii=False, indent=1)
print(f"\nHoàn tất sau {time.time() - T_START:.1f} giây. Kết quả nằm trong thư mục outputs/")
