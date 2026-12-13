"""Physics witness: HPC Health Index + exponential damage law dD/dt = beta*D with a Bayesian fleet prior.

Model after onset (tau = cycles since onset):   ln(D - phi) = a + beta * tau + noise
Fleet prior on (a, beta) is learned from training engines; each engine's posterior is updated in closed form
(Bayesian linear regression). Failure = D reaching the fleet failure threshold D_f.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config as C


class PhysicsWitness:
    def fit(self, df, onset):
        """df: cleaned training rows (with z_ cols, rul); onset: OnsetDetector output for the same rows."""
        self.zc = [f"z_{s}" for s in C.HPC_SENSORS]
        pos = df.groupby("unit").cumcount().to_numpy()
        healthy = pos < C.HI_HEALTHY_CYCLES
        failed = df["rul"].to_numpy() <= C.HI_FAILED_RUL
        m = (healthy | failed) & ~df[self.zc].isna().any(axis=1).to_numpy()
        y = np.where(healthy, 1.0, 0.0)[m]
        self.hi_model = LinearRegression().fit(df.loc[m, self.zc].to_numpy(), y)
        self.hi_weights = dict(zip(C.HPC_SENSORS, self.hi_model.coef_.round(4).tolist()))

        D = self.damage(df)
        last = df.groupby("unit")["cycle"].transform("max").to_numpy() == df["cycle"].to_numpy()
        self.D_f = float(np.nanquantile(D[last], C.PHYS_DF_Q))
        tmp = pd.DataFrame({"unit": df["unit"].to_numpy(), "cycle": df["cycle"].to_numpy(), "D": D,
                            "onset": onset["onset_cycle"].to_numpy()})
        final_onset = tmp.groupby("unit")["onset"].last()
        segs = []
        for u, g in tmp.groupby("unit"):
            on = final_onset.get(u)
            if np.isfinite(on):
                g = g[(g.cycle >= on) & np.isfinite(g.D)]
                if len(g) >= 10:
                    segs.append(((g.cycle - on).to_numpy(float), g.D.to_numpy()))
        d_min = float(np.nanquantile(D, 0.001))
        if C.PHYS_PHI is not None:
            self.phi = float(C.PHYS_PHI)
        else:   # profile likelihood: the offset that makes ln(D - phi) most linear in tau across the fleet
            best = None
            for phi in d_min - np.geomspace(0.02, 3.0, 40):
                sse = 0.0
                for tau, dd in segs:
                    yy = np.log(np.clip(dd - phi, 1e-3, None))
                    X = np.c_[np.ones_like(tau), tau]
                    r = yy - X @ np.linalg.lstsq(X, yy, rcond=None)[0]
                    # Gaussian log-likelihood in D-space includes the Jacobian of the log transform
                    sse += len(r) * np.log(np.mean(r ** 2) + 1e-12) + 2 * np.sum(np.log(np.clip(dd - phi, 1e-3, None)))
                if best is None or sse < best[0]:
                    best = (sse, phi)
            self.phi = float(best[1])
        self.L = np.log(self.D_f - self.phi)

        # per-engine OLS fits after the (final) onset estimate -> fleet prior
        params, resid = [], []
        for u, g in tmp.groupby("unit"):
            on = final_onset.get(u)
            if not np.isfinite(on):
                continue
            g = g[(g.cycle >= on) & np.isfinite(g.D)]
            if len(g) < 10:
                continue
            tau = (g.cycle - on).to_numpy(float)
            yy = np.log(np.clip(g.D.to_numpy() - self.phi, 1e-3, None))
            X = np.c_[np.ones_like(tau), tau]
            coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
            params.append(coef)
            resid.append(yy - X @ coef)
        P = np.array(params)
        self.n_prior_engines = len(P)
        self.mu0 = P.mean(0)
        self.S0 = np.cov(P.T) + np.diag([1e-4, 1e-8])
        self.S0_inv = np.linalg.inv(self.S0)
        self.sigma2 = float(np.var(np.concatenate(resid)))
        return self

    def damage(self, df):
        Z = df[self.zc].to_numpy(dtype=float)
        hi = np.full(len(df), np.nan)
        ok = ~np.isnan(Z).any(1)
        hi[ok] = self.hi_model.predict(Z[ok])
        return 1.0 - hi

    def transform(self, df, onset, rows=None, seed=0):
        """Causal per-row physics RUL. rows: optional boolean mask of rows that need a prediction."""
        rng = np.random.default_rng(seed)
        D = self.damage(df)
        units = df["unit"].to_numpy()
        cyc = df["cycle"].to_numpy(float)
        on = onset["onset_cycle"].to_numpy()
        need = np.ones(len(df), bool) if rows is None else np.asarray(rows)
        n = len(df)
        p10 = np.full(n, float(C.RUL_CAP)); p50 = p10.copy(); p90 = p10.copy()
        a_m = np.full(n, np.nan); b_m = np.full(n, np.nan)
        status = np.array(["healthy"] * n, dtype=object)
        prev_u, cur_on = None, None
        XtX = np.zeros((2, 2)); Xty = np.zeros(2)
        for i in range(n):
            if units[i] != prev_u:
                prev_u, cur_on = units[i], None
                XtX[:] = 0; Xty[:] = 0
            if not np.isfinite(on[i]):
                continue
            if cur_on != on[i]:                    # onset (re)estimated -> rebuild sufficient statistics
                cur_on = on[i]
                XtX[:] = 0; Xty[:] = 0
                j = i
                while j > 0 and units[j - 1] == units[i] and cyc[j - 1] >= cur_on:
                    j -= 1
                for k in range(j, i):
                    self._acc(XtX, Xty, cyc[k] - cur_on, D[k])
            self._acc(XtX, Xty, cyc[i] - cur_on, D[i])
            status[i] = "degrading"
            if not need[i]:
                continue
            Sn = np.linalg.inv(self.S0_inv + XtX / self.sigma2)
            mn = Sn @ (self.S0_inv @ self.mu0 + Xty / self.sigma2)
            a_m[i], b_m[i] = mn
            th = rng.multivariate_normal(mn, Sn, C.PHYS_SAMPLES)
            tau_now = cyc[i] - cur_on
            with np.errstate(divide="ignore", invalid="ignore"):
                tf = (self.L - th[:, 0]) / th[:, 1]
            r = np.where(th[:, 1] > 1e-5, tf - tau_now, C.PHYS_MAX_RUL)
            r = np.clip(r, 0, C.PHYS_MAX_RUL)
            p10[i], p50[i], p90[i] = np.quantile(r, [0.1, 0.5, 0.9])
        return pd.DataFrame({"D": D, "phys_status": status, "phys_p10": p10, "phys_p50": p50, "phys_p90": p90,
                             "phys_a": a_m, "phys_b": b_m}, index=df.index)

    def _acc(self, XtX, Xty, tau, d):
        XtX *= C.PHYS_FORGET
        Xty *= C.PHYS_FORGET
        if not np.isfinite(d):
            return
        y = np.log(max(d - self.phi, 1e-3))
        x = np.array([1.0, tau])
        XtX += np.outer(x, x)
        Xty += x * y

    def curve(self, a, b, onset_cycle, cycles):
        tau = np.asarray(cycles, float) - onset_cycle
        return self.phi + np.exp(a + b * tau)
