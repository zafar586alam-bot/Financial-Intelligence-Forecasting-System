# Mathematical Foundations

This document states the mathematical definitions for the diagnostics, forecasting models, and evaluation criteria planned in this research project. No empirical parameter estimates are reported here; all estimates will be computed on verified data in later phases.

---

## 1. Returns and Stylized Facts

Let $P_t > 0$ denote the daily closing level of the NIFTY 50 index at trading day $t$.

- **Simple return:**
  $$R_t = \frac{P_t - P_{t-1}}{P_{t-1}}$$
- **Logarithmic (continuously compounded) return:**
  $$r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$
  Log returns are time-additive across horizons:
  $$r_{t \to t+h} = \sum_{k=1}^{h} r_{t+k}$$
- **Range-based daily variance estimators** (useful when intraday ticks are unavailable):
  - **Parkinson (1980):**
    $$\hat{\sigma}_{P,t}^2 = \frac{1}{4 \ln 2}\left(\ln\frac{H_t}{L_t}\right)^2$$
  - **Garman–Klass (1980):**
    $$\hat{\sigma}_{GK,t}^2 = \frac{1}{2}\left(\ln\frac{H_t}{L_t}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_t}{O_t}\right)^2$$

Key empirical stylized facts to test in Phase 2: **heavy tails (leptokurtosis)**, **near-zero return autocorrelation**, **volatility clustering** (significant autocorrelation in $r_t^2$ and $|r_t|$), **leverage/asymmetry effect**, and **regime shifts**.

---

## 2. Diagnostic & Hypothesis Tests

### 2.1 Stationarity
- **Augmented Dickey–Fuller (ADF)** ($H_0$: unit root / non-stationary):
  $$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t, \qquad H_0: \gamma = 0$$
- **KPSS** ($H_0$: level or trend stationarity). Using ADF and KPSS jointly helps distinguish stationary, unit-root, and ambiguous series.

### 2.2 Autocorrelation, Heteroskedasticity, and Normality
- **Ljung–Box $Q$-test** on returns or residuals (lag $m$):
  $$Q(m) = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{T - k} \xrightarrow{d} \chi^2_m$$
- **Engle's ARCH-LM test** ($H_0$: no conditional heteroskedasticity up to lag $q$): regress squared residuals $\hat{\varepsilon}_t^2$ on $\hat{\varepsilon}_{t-1}^2, \dots, \hat{\varepsilon}_{t-q}^2$; statistic $T R^2 \xrightarrow{d} \chi^2_q$.
- **Jarque–Bera test** ($H_0$: normality):
  $$JB = \frac{T}{6}\left(S^2 + \frac{(K - 3)^2}{4}\right) \xrightarrow{d} \chi^2_2$$
  where $S$ is sample skewness and $K$ is sample kurtosis.

---

## 3. Statistical Time-Series Models

### 3.1 Naive Baselines
- **Zero-return / Random Walk (for prices):** $\hat{r}_{t+1|t} = 0$, i.e., $\hat{P}_{t+1|t} = P_t$.
- **Expanding Historical Mean:** $\hat{r}_{t+1|t} = \frac{1}{t}\sum_{i=1}^{t} r_i$.

### 3.2 ARIMA$(p, d, q)$
For a $d$-times differenced stationary series $w_t = (1 - L)^d y_t$ (with $L$ the lag operator):
$$\left(1 - \sum_{i=1}^{p} \phi_i L^i\right)(w_t - \mu) = \left(1 + \sum_{j=1}^{q} \theta_j L^j\right)\varepsilon_t, \qquad \varepsilon_t \sim \text{WN}(0, \sigma^2)$$
Order selection uses AIC/BIC on the **training window only** plus residual diagnostics (Ljung–Box, ACF/PACF).

---

## 4. Financial Econometric Volatility Models

Let the return decomposition be:
$$r_t = \mu_t + \varepsilon_t, \qquad \varepsilon_t = \sigma_t z_t, \qquad z_t \stackrel{\text{i.i.d.}}{\sim} D(0, 1)$$
where $D(0, 1)$ may be standard normal $\mathcal{N}(0,1)$, standardized Student-$t(\nu)$, or Hansen's skewed-$t(\nu, \lambda)$ to capture fat tails and asymmetry.

### 4.1 ARCH$(q)$ (Engle, 1982)
$$\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2, \qquad \omega > 0, \; \alpha_i \ge 0$$

### 4.2 GARCH$(p, q)$ (Bollerslev, 1986)
$$\sigma_t^2 = \omega + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2$$
with $\omega > 0$, $\alpha_i, \beta_j \ge 0$, and covariance stationarity requiring $\sum_{i=1}^{q}\alpha_i + \sum_{j=1}^{p}\beta_j < 1$. The unconditional variance is:
$$\bar{\sigma}^2 = \frac{\omega}{1 - \sum_i \alpha_i - \sum_j \beta_j}$$

### 4.3 GJR-GARCH$(p, q)$ (Glosten, Jagannathan & Runkle, 1993)
Captures asymmetric/leverage volatility responses ($\gamma_i > 0$ implies negative shocks increase variance more than positive shocks of equal magnitude):
$$\sigma_t^2 = \omega + \sum_{i=1}^{q} \left(\alpha_i + \gamma_i \mathbb{I}[\varepsilon_{t-i} < 0]\right)\varepsilon_{t-i}^2 + \sum_{j=1}^{p} \beta_j \sigma_{t-j}^2$$

### 4.4 EGARCH$(p, q)$ (Nelson, 1991)
Models log-variance directly, guaranteeing $\sigma_t^2 > 0$ without non-negativity constraints:
$$\ln(\sigma_t^2) = \omega + \sum_{i=1}^{q}\left[\alpha_i \left(|z_{t-i}| - \mathbb{E}|z_{t-i}|\right) + \gamma_i z_{t-i}\right] + \sum_{j=1}^{p} \beta_j \ln(\sigma_{t-j}^2)$$

Parameters are estimated via **Maximum Likelihood Estimation (MLE)** (or quasi-MLE under Gaussian likelihood).

---

## 5. Machine Learning Models

### 5.1 Regularized Linear Models (ElasticNet)
$$\min_{\beta_0, \beta} \;\frac{1}{2N}\sum_{t=1}^{N}\left(y_t - \beta_0 - \mathbf{x}_{t-1}^\top \beta\right)^2 + \lambda\left[\alpha \|\beta\|_1 + \frac{1-\alpha}{2}\|\beta\|_2^2\right]$$
(`Ridge`: $\alpha = 0$; `Lasso`: $\alpha = 1$).

### 5.2 Gradient Boosted Trees (XGBoost)
Additive ensemble $\hat{y}_t = \sum_{k=1}^{K} f_k(\mathbf{x}_{t-1})$ minimizing a regularized objective at boosting round $k$:
$$\mathcal{L}^{(k)} = \sum_{t=1}^{N} l\!\left(y_t, \hat{y}_t^{(k-1)} + f_k(\mathbf{x}_{t-1})\right) + \Omega(f_k), \qquad \Omega(f) = \gamma T_f + \frac{1}{2}\lambda \sum_{j=1}^{T_f} w_j^2$$
where $T_f$ is the number of leaves and $w_j$ are leaf weights, optimized via second-order Taylor expansion of the loss $l$.

---

## 6. Deep Learning Sequence Models

Given a standardized, strictly causal lookback window $\mathbf{X}_{t-L:t-1} \in \mathbb{R}^{L \times d}$ (scaler fit on the training set only):

### 6.1 LSTM Cell
$$\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_f [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_f) \\
\mathbf{i}_t &= \sigma(\mathbf{W}_i [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_i) \\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_c [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_c) \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\
\mathbf{o}_t &= \sigma(\mathbf{W}_o [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_o) \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}$$

### 6.2 GRU Cell
$$\begin{aligned}
\mathbf{z}_t &= \sigma(\mathbf{W}_z [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_z) \\
\mathbf{r}_t &= \sigma(\mathbf{W}_r [\mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_r) \\
\tilde{\mathbf{h}}_t &= \tanh(\mathbf{W}_h [\mathbf{r}_t \odot \mathbf{h}_{t-1}, \mathbf{x}_t] + \mathbf{b}_h) \\
\mathbf{h}_t &= (1 - \mathbf{z}_t)\odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t
\end{aligned}$$

Where appropriate for volatility forecasting, a **hybrid GARCH–LSTM/GRU** model may incorporate out-of-sample (strictly causal) GARCH conditional variance forecasts as input features, trained with Huber or QLIKE-inspired loss functions.

---

## 7. Evaluation Metrics & Statistical Tests

### 7.1 Return Forecast Metrics
- $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}(y_t - \hat{y}_t)^2}$
- $\text{MAE} = \frac{1}{N}\sum_{t=1}^{N}|y_t - \hat{y}_t|$
- **Out-of-Sample $R^2$ (Campbell & Thompson, 2008):**
  $$R^2_{\text{OOS}} = 1 - \frac{\sum_{t=1}^{N}(y_t - \hat{y}_t)^2}{\sum_{t=1}^{N}(y_t - \bar{y}_t^{\text{train}})^2}$$
- **Directional Accuracy (DA):**
  $$\text{DA} = \frac{1}{N}\sum_{t=1}^{N}\mathbb{I}\!\left[\operatorname{sign}(y_t) = \operatorname{sign}(\hat{y}_t)\right]$$
  *(Note: MAPE is intentionally avoided for daily returns because $y_t \approx 0$ causes division instability.)*

### 7.2 Volatility Forecast Metrics
Let $\hat{\sigma}_t^2$ be the predicted variance and $v_t$ a non-negative realized variance proxy (e.g., $r_t^2$ or intraday/range-based proxy):
- **QLIKE Loss** (strictly consistent and robust to noisy variance proxies; Patton, 2011):
  $$\text{QLIKE} = \frac{1}{N}\sum_{t=1}^{N}\left(\frac{v_t}{\hat{\sigma}_t^2} - \ln\frac{v_t}{\hat{\sigma}_t^2} - 1\right)$$
- **MSE / RMSE on variance (or volatility $\hat{\sigma}_t$)**

### 7.3 Diebold–Mariano (DM) Test
Given forecast error losses $L_{1,t}, L_{2,t}$ and loss differential $d_t = L_{1,t} - L_{2,t}$:
$$\text{DM} = \frac{\bar{d}}{\sqrt{\widehat{\text{Var}}(\bar{d})}} \xrightarrow{d} \mathcal{N}(0, 1)$$
where $\widehat{\text{Var}}(\bar{d})$ uses a Newey–West HAC estimator for multi-step horizon autocorrelation, with optional Harvey–Leybourne–Newbold (HLN) finite-sample adjustment.

### 7.4 Economic Significance (Illustrative Only)
If evaluating simple directional/volatility-managed portfolios in Phase 7, account explicitly for realistic **transaction costs, slippage, and turnover**, and report annualized Sharpe ratio, Sortino ratio, and maximum drawdown strictly out-of-sample.
