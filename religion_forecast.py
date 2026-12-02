#!/usr/bin/env python3
"""
Релігія в Іспанії, 2036: когортна система прогнозування (EVS Trend File 1981-2017).

Що робить скрипт
----------------
1. Читає EVS Trend File (ZA7503), залишає Іспанію (5 хвиль: 1981, 1990, 1999, 2008, 2017).
2. Рахує три виміри релігійності за хвилями та десятирічними когортами народження:
     - віра       : вірить у Бога (F050)
     - приналежність: належить до релігійної конфесії (F024)
     - практика   : відвідує богослужіння щонайменше раз на місяць (F028 = 1,2,3)
3. Будує когортну модель (зважена логістична регресія: когорта народження + вік)
   і прогнозує показники на задані роки за 3 сценарії для НОВИХ когорт:
     - trend      : кожна наступна когорта зсувається так само, як останні три
     - slowing    : зсув кожної наступної когорти вдвічі менший за попередній
     - stabilises : нові когорти такі ж, як остання спостережена
4. Діапазон: bootstrap (повторні вибірки респондентів у межах хвиль) + три сценарії.
5. Самотестування (ретропрогноз): модель навчається без останньої хвилі
   і «передбачає» її; порівнюється з фактом і з наївними базовими прогнозами.

Запуск:  python religion_forecast.py --data data/ZA7503_v3-0-0.dta --out outputs
Потрібні пакети: pandas, numpy, scikit-learn, matplotlib
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COUNTRY = "ES"
DIMS = {
    "belief": "Віра в Бога",
    "belonging": "Приналежність до конфесії",
    "practice": "Практика (богослужіння ≥ 1 раз/міс.)",
}
MODELS = ["age", "period"]
MODEL_UA = {"age": "когорта + вік", "period": "когорта + період"}
SCENARIOS = ["trend", "slowing", "stabilises"]
SCEN_UA = {"trend": "Тренд триває", "slowing": "Тренд сповільнюється",
           "stabilises": "Нові когорти стабілізуються"}
MIN_N = 100          # мінімум респондентів у когортній групі, щоб оцінювати її ефект
REF_BAND = 1960      # референтна когорта
N_BOOT = 300
SEED = 2036

# ---- Демографічні припущення (наближені, див. README/REPORT) -----------------
# Доросле (18+) населення Іспанії в роки останньої хвилі навчання, млн (наближено)
ADULT_POP_M = {1999: 32.5, 2008: 37.5, 2017: 38.2}
# Середня річна кількість народжень, млн (наближено, за даними INE)
def births_m(year, mult=1.0):
    if year <= 1990:
        b = 0.44
    elif year <= 1999:
        b = 0.379
    elif year <= 2009:
        b = 0.457
    else:
        b = 0.428
    return b * mult

# Смертність Гомперця-Мейкема, калібрована під Іспанію (e65 ≈ 20 років, трохи занижена порівняно з фактом)
MK_C, MK_A, MK_B = 0.0005, 1.51e-5, 0.10


def survival(x0, x1):
    """Імовірність дожити від віку x0 до віку x1."""
    x0 = np.asarray(x0, float)
    x1 = np.asarray(x1, float)
    h = MK_C * (x1 - x0) + (MK_A / MK_B) * (np.exp(MK_B * x1) - np.exp(MK_B * x0))
    return np.exp(-h)


# ---- 1. Дані ----------------------------------------------------------------
def load_data(path):
    cols = ["S009", "S020", "S017", "X002", "X003", "F050", "F024", "F028"]
    df = pd.read_stata(path, columns=cols, convert_categoricals=False)
    df = df[(df.S009 == COUNTRY) & (df.S017 > 0)].copy()
    df = df.rename(columns={"S020": "wave", "S017": "w"})
    age = df.X003.where(df.X003 > 0)
    df["birth"] = df.X002.where(df.X002 > 0, df.wave - age)
    df["age"] = df.wave - df.birth
    df = df.dropna(subset=["birth"])
    df = df[df.age >= 18].copy()
    df["w"] = df.w / df.groupby("wave").w.transform("mean")   # середня вага = 1 у кожній хвилі
    df["dec"] = np.where(df.birth <= 1929, 1920, (df.birth // 10) * 10).astype(int)
    df["belief"] = df.F050.map({1: 1.0, 0: 0.0})
    df["belonging"] = df.F024.map({1: 1.0, 0: 0.0})
    df["practice"] = np.where(df.F028 > 0, df.F028.isin([1, 2, 3]).astype(float), np.nan)
    return df[["wave", "w", "birth", "age", "dec"] + list(DIMS)].reset_index(drop=True)


def wmean(d, col):
    d = d.dropna(subset=[col])
    return float(np.average(d[col], weights=d.w)) if len(d) else np.nan


# ---- 2. Описова статистика ----------------------------------------------------
def descriptives(df):
    rows = []
    for dim in DIMS:
        for wv, g in df.groupby("wave"):
            rows.append(dict(dimension=dim, wave=wv, n=int(g[dim].notna().sum()),
                             share=100 * wmean(g, dim)))
    by_wave = pd.DataFrame(rows).pivot(index="wave", columns="dimension", values="share").round(1)
    n_wave = pd.DataFrame(rows).pivot(index="wave", columns="dimension", values="n")
    rows = []
    for dim in DIMS:
        for (c, wv), g in df.groupby(["dec", "wave"]):
            if g[dim].notna().sum() >= 30:
                rows.append(dict(dimension=dim, cohort=c, wave=wv, share=100 * wmean(g, dim),
                                 n=int(g[dim].notna().sum())))
    by_cohort = pd.DataFrame(rows)
    return by_wave, n_wave, by_cohort


# ---- 3. Модель ------------------------------------------------------------------
def design(dec, age, wave, bands, kind):
    """kind='age'    : когорта + вік (вік лінійно й квадратично), без ефекту періоду
       kind='period' : когорта + лінійний тренд періоду (хвилі), без ефекту віку"""
    dummies = [b for b in bands if b != REF_BAND]
    ncol = len(dummies) + (2 if kind == "age" else 1)
    X = np.zeros((len(age), ncol))
    for j, b in enumerate(dummies):
        X[:, j] = (np.asarray(dec) == b)
    if kind == "age":
        a = (np.asarray(age) - 45) / 10
        X[:, -2], X[:, -1] = a, a ** 2
    else:
        X[:, -1] = (np.asarray(wave) - 2000) / 10
    return X, dummies


def fit_model(d, dim, bands, kind="age"):
    d = d[d.dec.isin(bands)].dropna(subset=[dim])
    X, dummies = design(d.dec.values, d.age.values, d.wave.values, bands, kind)
    clf = LogisticRegression(C=np.inf, max_iter=3000)
    clf.fit(X, d[dim].values.astype(int), sample_weight=d.w.values)
    theta = {REF_BAND: 0.0}
    theta.update({b: float(clf.coef_[0, j]) for j, b in enumerate(dummies)})
    if kind == "age":
        b1, b2 = float(clf.coef_[0, -2]), float(clf.coef_[0, -1])
    else:
        b1, b2 = float(clf.coef_[0, -1]), 0.0
    return dict(kind=kind, intercept=float(clf.intercept_[0]), theta=theta, b1=b1, b2=b2,
                bands=sorted(bands))


def theta_for(model, dec, scenario):
    th = model["theta"]
    if dec in th:
        return th[dec]
    last = max(model["bands"])
    k = (dec - last) // 10
    ref = [b for b in model["bands"] if b >= last - 20]
    slope = np.polyfit(np.arange(len(ref)), [th[b] for b in ref], 1)[0]   # логіти за десятиліття
    if scenario == "trend":
        return th[last] + k * slope
    if scenario == "slowing":
        return th[last] + slope * sum(0.5 ** j for j in range(1, k + 1))
    return th[last]                                                     # stabilises


def structure(d_last, last_wave, target, births_mult=1.0):
    """Структура дорослого населення на рік target за роками народження (в млн)."""
    pop = {}
    g = d_last.assign(b5=(d_last.birth // 5) * 5)
    share = g.groupby("b5").w.sum() / g.w.sum()
    n0 = ADULT_POP_M[last_wave]
    for b5, s in share.items():
        for b in range(int(b5), int(b5) + 5):
            if b > last_wave - 18:
                continue
            a_now, a_t = last_wave - b, target - b
            if a_t > 100:
                continue
            pop[b] = pop.get(b, 0) + n0 * s / 5 * float(survival(a_now, a_t))
    for b in range(last_wave - 17, target - 17):                         # нові повнолітні
        if target - b >= 18:
            pop[b] = births_m(b, births_mult) * 0.99 * float(survival(18, target - b))
    return pop


def period_shift(model, last_wave, target, scenario):
    """Додатковий зсув (в логітах) через ефект періоду після останньої хвилі."""
    delta = (target - last_wave) / 10
    if scenario == "trend":
        g = delta
    elif scenario == "slowing":
        g = (1 - 0.5 ** delta) / np.log(2)
    else:
        g = 0.0
    return model["b1"] * g


def predict_pop(model, pop, target, scenario, last_wave):
    num = den = 0.0
    for b, n in pop.items():
        dec = 1920 if b <= 1929 else (b // 10) * 10
        if model["kind"] == "age":
            a = (target - b - 45) / 10
            z = model["intercept"] + theta_for(model, dec, scenario) + model["b1"] * a + model["b2"] * a * a
        else:
            z = (model["intercept"] + theta_for(model, dec, scenario)
                 + model["b1"] * (last_wave - 2000) / 10 + period_shift(model, last_wave, target, scenario))
        num += n / (1 + np.exp(-z))
        den += n
    return num / den


def observed_bands(d, dim):
    c = d.dropna(subset=[dim]).groupby("dec").size()
    return sorted(int(b) for b, n in c.items() if n >= MIN_N)


def forecast(train, dim, targets, n_boot=N_BOOT, seed=SEED, births_mult=1.0, kind="age"):
    """Повертає {(target, scenario): масив з n_boot значень (частки 0..1)} та точкову оцінку."""
    rng = np.random.default_rng(seed)
    last_wave = int(train.wave.max())
    tr = train.dropna(subset=[dim]).reset_index(drop=True)
    bands = observed_bands(tr, dim)
    out = {(t, s): [] for t in targets for s in SCENARIOS}
    point = {}
    for i in range(n_boot + 1):
        if i == 0:
            d = tr
        else:
            idx = np.concatenate([rng.choice(g.index.values, len(g)) for _, g in tr.groupby("wave")])
            d = tr.loc[idx]
        m = fit_model(d, dim, bands, kind)
        d_last = d[d.wave == last_wave]
        for t in targets:
            pop = structure(d_last, last_wave, t, births_mult)
            for s in SCENARIOS:
                v = predict_pop(m, pop, t, s, last_wave)
                if i == 0:
                    point[(t, s)] = v
                else:
                    out[(t, s)].append(v)
    return {k: np.array(v) for k, v in out.items()}, point


def summarise(draws, point, kind="age"):
    rows = []
    for (t, s), v in draws.items():
        rows.append(dict(model=kind, year=t, scenario=s, point=100 * point[(t, s)],
                         lo=100 * np.percentile(v, 2.5), hi=100 * np.percentile(v, 97.5)))
    return pd.DataFrame(rows)


# ---- 4. Ретропрогноз ------------------------------------------------------------
def actual_with_ci(df, dim, wave, n_boot=N_BOOT, seed=1):
    g = df[df.wave == wave].dropna(subset=[dim]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    bs = [wmean(g.loc[rng.choice(len(g), len(g))], dim) for _ in range(n_boot)]
    return 100 * wmean(g, dim), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def backtest(df, train_waves, target_wave, n_boot=N_BOOT):
    rows = []
    train = df[df.wave.isin(train_waves)]
    for dim in DIMS:
        act, alo, ahi = actual_with_ci(df, dim, target_wave, n_boot=n_boot)
        means = [(w, 100 * wmean(train[train.wave == w], dim)) for w in train_waves]
        slope, icpt = np.polyfit([m[0] for m in means], [m[1] for m in means], 1)
        base_last = means[-1][1]
        base_lin = icpt + slope * target_wave
        sms = []
        for kind in MODELS:
            draws, point = forecast(train, dim, [target_wave], n_boot=n_boot, kind=kind)
            sms.append(summarise(draws, point, kind))
        sm = pd.concat(sms)
        env_lo, env_hi = sm.lo.min(), sm.hi.max()
        for _, r in sm.iterrows():
            rows.append(dict(train=f"{train_waves[0]}–{train_waves[-1]}", target=target_wave, dimension=dim,
                             model=r.model, scenario=r.scenario, forecast=r.point, lo=r.lo, hi=r.hi,
                             actual=act, actual_lo=alo, actual_hi=ahi, error_pp=r.point - act,
                             in_scenario_interval=bool(r.lo <= act <= r.hi),
                             in_envelope=bool(env_lo <= act <= env_hi),
                             baseline_last=base_last, err_last=base_last - act,
                             baseline_linear=base_lin, err_linear=base_lin - act))
    return pd.DataFrame(rows)


# ---- 5. Графіки -----------------------------------------------------------------
COLORS = {"trend": "#c0392b", "slowing": "#2c7fb8", "stabilises": "#2e8b57"}


def plot_descriptive(by_cohort, by_wave, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, dim in zip(axes, DIMS):
        for c, g in by_cohort[by_cohort.dimension == dim].groupby("cohort"):
            lab = "≤1929" if c == 1920 else f"{c}-ті"
            ax.plot(g.wave, g.share, marker="o", ms=4, lw=1.4, label=lab)
        ax.plot(by_wave.index, by_wave[dim], color="black", lw=3, ls="--", label="усі")
        ax.set_title(DIMS[dim], fontsize=11)
        ax.set_xlabel("Хвиля EVS")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("% дорослих")
    axes[0].legend(title="Когорта народження", fontsize=8, ncol=2)
    fig.suptitle("Іспанія: віра, приналежність і практика за когортами та хвилями (EVS 1981–2017)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_forecast(by_wave, paths, adj, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, dim in zip(axes, DIMS):
        ax.plot(by_wave.index, by_wave[dim], "ko-", lw=2, label="Дані EVS", zorder=5)
        p = paths[dim]
        for kind in MODELS:
            for s in SCENARIOS:
                q = p[(p.scenario == s) & (p.model == kind)].sort_values("year")
                ax.plot(q.year, q.point, color=COLORS[s], lw=1.6,
                        ls="-" if kind == "age" else "--",
                        label=f"{SCEN_UA[s]} ({MODEL_UA[kind]})")
        e = p[p.year == 2036]
        ax.vlines(2036.6, adj[dim]["lo_adj"], adj[dim]["hi"], color="black", lw=6, alpha=.25)
        ax.vlines(2036.6, e.lo.min(), e.hi.max(), color="black", lw=2.5)
        ax.set_title(DIMS[dim], fontsize=11)
        ax.set_xlabel("Рік")
        ax.set_xlim(1978, 2040)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("% дорослих")
    axes[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Прогноз до 2036: 6 варіантів (3 сценарії × 2 моделі). Тонка лінія праворуч — діапазон 95%; "
                 "товста сіра — з поправкою на ретропрогноз", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_backtest(bt, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, (tr, g0) in zip(axes, bt.groupby("train")):
        x = np.arange(len(DIMS))
        k = 0
        for kind in MODELS:
            for s in SCENARIOS:
                g = g0[(g0.scenario == s) & (g0.model == kind)].set_index("dimension").loc[list(DIMS)]
                ax.errorbar(x + (k - 2.5) * 0.12, g.forecast, yerr=[g.forecast - g.lo, g.hi - g.forecast],
                            fmt="o" if kind == "age" else "s", mfc=COLORS[s] if kind == "age" else "white",
                            color=COLORS[s], capsize=2, ms=5,
                            label=f"{SCEN_UA[s]} ({MODEL_UA[kind]})")
                k += 1
        a = g0[(g0.scenario == "slowing") & (g0.model == "age")].set_index("dimension").loc[list(DIMS)]
        ax.scatter(x, a.actual, marker="*", s=240, color="black", zorder=5, label="Факт")
        ax.set_xticks(x)
        ax.set_xticklabels(["Віра", "Приналежність", "Практика"])
        ax.set_title(f"Навчання на хвилях {tr} → прогноз {int(g0.target.iloc[0])}")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("% дорослих")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- main -----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ZA7503_v3-0-0.dta")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    nb = args.boot
    os.makedirs(args.out, exist_ok=True)

    df = load_data(args.data)
    waves = sorted(int(w) for w in df.wave.unique())
    print("Хвилі в Іспанії:", waves, "| респондентів:", len(df))
    assert len(waves) >= 3, "Потрібно щонайменше 3 хвилі"

    by_wave, n_wave, by_cohort = descriptives(df)
    by_wave.to_csv(f"{args.out}/descriptives_by_wave.csv")
    n_wave.to_csv(f"{args.out}/n_by_wave.csv")
    by_cohort.to_csv(f"{args.out}/descriptives_by_cohort_wave.csv", index=False)
    plot_descriptive(by_cohort, by_wave, f"{args.out}/fig1_cohorts_waves.png")
    print(by_wave)

    # Ретропрогнози (самотестування)
    bt = pd.concat([
        backtest(df, [1981, 1990, 1999, 2008], 2017, nb),
        backtest(df, [1981, 1990, 1999], 2008, nb),
    ])
    bt.to_csv(f"{args.out}/backtests.csv", index=False)
    plot_backtest(bt, f"{args.out}/fig3_backtest.png")

    # Поправка на ретропрогноз: середнє завищення «центрального» прогнозу (медіана 6 варіантів)
    delta = {}
    for dim in DIMS:
        errs = []
        for (tr, tg), g in bt[bt.dimension == dim].groupby(["train", "target"]):
            errs.append(g.forecast.median() - g.actual.iloc[0])
        delta[dim] = float(np.mean([max(e, 0) for e in errs]))

    # Прогноз до 2036 (навчання на всіх хвилях)
    years = [2017, 2021, 2026, 2031, 2036]
    paths, adj, final = {}, {}, []
    for dim in DIMS:
        parts = []
        for kind in MODELS:
            draws, point = forecast(df, dim, years, n_boot=nb, kind=kind)
            parts.append(summarise(draws, point, kind))
        sm = pd.concat(parts)
        paths[dim] = sm
        sm.assign(dimension=dim).to_csv(f"{args.out}/forecast_path_{dim}.csv", index=False)
        e = sm[sm.year == 2036]
        central = float(e.point.median())
        adj[dim] = dict(lo_adj=max(e.lo.min() - delta[dim], 0), hi=float(e.hi.max()))
        row = dict(dimension=dim)
        for r in e.itertuples():
            row[f"{r.model}/{r.scenario}"] = f"{r.point:.0f}% ({r.lo:.0f}–{r.hi:.0f}%)"
        row.update(central=round(central, 1), envelope_lo=round(e.lo.min(), 1), envelope_hi=round(e.hi.max(), 1),
                   backtest_bias_pp=round(delta[dim], 1), adjusted_lo=round(adj[dim]["lo_adj"], 1),
                   adjusted_hi=round(adj[dim]["hi"], 1))
        final.append(row)
    pd.DataFrame(final).to_csv(f"{args.out}/forecast_2036.csv", index=False)
    plot_forecast(by_wave, paths, adj, f"{args.out}/fig2_forecast_2036.png")

    # Чутливість до демографічних припущень (народжуваність ±20%)
    sens = []
    for dim in DIMS:
        for kind in MODELS:
            for mult in (0.8, 1.0, 1.2):
                d, p = forecast(df, dim, [2036], n_boot=0, births_mult=mult, kind=kind)
                for sc in SCENARIOS:
                    sens.append(dict(dimension=dim, model=kind, births_mult=mult, scenario=sc,
                                     point=100 * p[(2036, sc)]))
    pd.DataFrame(sens).to_csv(f"{args.out}/sensitivity_births.csv", index=False)

    # Параметри моделей на всіх даних
    params = {}
    for dim in DIMS:
        bands = observed_bands(df.dropna(subset=[dim]), dim)
        params[dim] = {k: fit_model(df, dim, bands, k) for k in MODELS}
    json.dump(params, open(f"{args.out}/model_params.json", "w"), indent=2, default=str)
    print("Готово. Результати у", args.out)


if __name__ == "__main__":
    main()
