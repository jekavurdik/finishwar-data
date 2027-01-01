#!/usr/bin/env python3
"""Прогноз окончания войны России и Украины — Монте-Карло модель.

Модель восстановлена 2026-12-11 после утраты исходного скрипта. Формат
выходных файлов (forecast.json, history.json) совпадает с прежним.

Запуск:
    python3 war_forecast.py --inputs ../data/inputs.json --outdir ../data

Идея модели (помесячный шаг, по умолчанию 1 000 000 траекторий):
  * Каждая траектория получает свой набор неопределённых параметров (PARAMS).
  * Состояния: потенциал Украины U и России R (индексы, сейчас = 100),
    дефицит бюджета РФ Def (% ВВП), ликвидный ФНБ L (% ВВП), покрытие нужд
    Украины A, нефть Brent Oil, чистое продвижение РФ G (км²/мес.), курс США,
    курс Кремля (максимализм / готовность к заморозке).
  * Ежемесячный риск начала перемирия — смесь «механизма»
    (готовность Кремля × согласие Украины × скорость переговоров) и
    «истории» (базовая частота окончания долгих межгосударственных войн
    с учётом уже прошедшей длительности), вес истории W_HIST.
  * Перемирие может сорваться в первый год (rho1). Устойчивое перемирие
    (событие B) — перемирие, продержавшееся 12 месяцев, или конец войны
    из-за обвала фронта. A — начало первого перемирия, E — A или конец
    из-за обвала фронта, C — комплексный мирный договор.
"""
import argparse
import datetime as dt
import json
import math
import os
import time

import numpy as np

SEED = 20261201
W_HIST = 0.35          # вес исторической базовой частоты
W_MKT = 0.10           # вес котировок рынков предсказаний на горизонте рынка
END_YEAR = 2045        # горизонт симуляции (до конца года)
N_DEFAULT = 1_000_000
N_VARIANT = 200_000
CHUNK = 250_000
PF_SCALE = 0.55       # перевод доли P-сигналов в помесячную готовность Кремля

# Историческая база: Ломакс-выживаемость длительности войны (в месяцах),
# S(t) = (1 + t/LOMAX_LAMBDA) ** -LOMAX_ALPHA, условно на прошедшую длительность.
LOMAX_ALPHA = 13.0
LOMAX_LAMBDA = 410.0

# key: (название, группа, распределение, параметры)
# распределения: n — нормальное (mu, sd, lo, hi); u — равномерное (lo, hi);
# b — бета (mean, conc); ln — логнормальное (median, sigma)
PARAMS = {
    "pF_init": ("Готовность Кремля к заморозке сейчас", "kremlin", "special", None),
    "kappa0": ("Риск смены курса Кремля", "kremlin", "ln", (0.012, 0.8)),
    "kFM0": ("Откат Кремля к максимализму", "kremlin", "ln", (0.03, 0.5)),
    "p_lead": ("Вероятность смены руководства", "kremlin", "ln", (0.0015, 0.5)),
    "c0": ("Склонность Украины к уступкам", "ua", "b", (0.25, 10.0)),
    "u_freeze": ("Согласие Украины на заморозку", "ua", "b", (0.55, 12.0)),
    "g_UA": ("Отклик на напряжение Украины", "ua", "n", (1.2, 0.5, 0.0, 3.0)),
    "A0": ("Покрытие нужд Украины сейчас", "ua", "special", None),
    "A_lr": ("Долгосрочная помощь Украине", "ua", "n", (0.92, 0.06, 0.6, 1.1)),
    "p_neg": ("Скорость переговоров", "talks", "ln", (0.095, 0.6)),
    "rho1": ("Срыв перемирий в первый год", "talks", "b", (0.30, 14.0)),
    "eternal": ("Доля «вечных» заморозок", "talks", "b", (0.35, 10.0)),
    "p_comp": ("Комплексный договор при заморозке", "talks", "b", (0.30, 10.0)),
    "e_usRF": ("Эффект давления США на РФ", "talks", "n", (1.0, 0.35, 0.0, 2.0)),
    "e_usUA": ("Эффект давления США на Украину", "talks", "n", (0.12, 0.05, 0.0, 0.3)),
    "g_usUA": ("Отклик на давление США на Украину", "talks", "n", (1.6, 0.5, 0.0, 3.0)),
    "b_opt": ("Вес неудач РФ на фронте", "mil", "n", (1.0, 0.4, 0.0, 2.5)),
    "b_cas": ("Вес людских потерь РФ", "mil", "n", (0.3, 0.15, 0.0, 1.0)),
    "nR": ("Баланс набора и потерь РФ", "mil", "n", (-0.05, 0.12, -0.5, 0.4)),
    "nU": ("Баланс мобилизации и потерь Украины", "mil", "n", (-0.12, 0.12, -0.5, 0.4)),
    "tU": ("Технологии и дроны Украины", "mil", "n", (0.04, 0.06, -0.2, 0.3)),
    "tR": ("Технологии и дроны РФ", "mil", "n", (0.03, 0.06, -0.2, 0.3)),
    "f_coll": ("Частота обвалов фронта", "mil", "ln", (0.0006, 0.5)),
    "b_RS": ("Вес бюджетного стресса РФ", "econ", "n", (0.8, 0.35, 0.0, 2.0)),
    "d_trend": ("Тренд дефицита бюджета РФ", "econ", "n", (0.35, 0.25, -0.4, 1.2)),
    "oil_dep": ("Зависимость бюджета РФ от нефти", "econ", "n", (0.25, 0.08, 0.05, 0.5)),
    "oil_lr": ("Долгосрочная цена нефти", "econ", "n", (70.0, 9.0, 40.0, 110.0)),
    "B_cap": ("Запас заимствований РФ", "econ", "n", (2.4, 0.45, 0.8, 4.0)),
}

VARIANTS = [
    ("Только история (w = 1)", {"w_hist": 1.0}),
    ("Только механизм (w = 0)", {"w_hist": 0.0}),
    ("Кремль жёстче", {"pf_mult": 0.6, "kappa_mult": 0.7}),
    ("Нефть остаётся по $90", {"oil_fix": 90.0}),
    ("США давят на Украину или выходят", {"us_probs": [0.0, 0.2, 0.8]}),
    ("США давят на РФ", {"us_probs": [0.8, 0.2, 0.0]}),
    ("Перемирия срываются чаще", {"rho_mult": 1.5}),
]

SCENARIOS = [
    ("S1", "Быстрое дипломатическое завершение", "устойчивое перемирие начинается до конца {y1}"),
    ("S2", "Прекращение огня по линии фронта", "начало в {y2}–{y3}"),
    ("S3", "Война на истощение", "начало в {y4}–{y6}"),
    ("S4", "Резкое изменение военного баланса", "до конца войны был обвал фронта одной из сторон"),
    ("S5", "Длительная война", "устойчивого перемирия нет до {y7}"),
]

TXT_PARTIAL = "неполный год"
TXT_LATER = "позже"


# ---------------------------------------------------------------- helpers
def month_index(d):
    return d.year * 12 + (d.month - 1)


def mstr(mi):
    return "%02d.%04d" % (mi % 12 + 1, mi // 12)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def draw_param(rng, spec, n):
    kind, a = spec[2], spec[3]
    if kind == "n":
        mu, sd, lo, hi = a
        return np.clip(rng.normal(mu, sd, n), lo, hi)
    if kind == "ln":
        med, s = a
        return med * np.exp(rng.normal(0, s, n))
    if kind == "b":
        m, c = a
        return rng.beta(m * c, (1 - m) * c, n)
    if kind == "u":
        return rng.uniform(a[0], a[1], n)
    raise ValueError(kind)


def kremlin_prior(inp, asof):
    """Готовность Кремля к заморозке из официальных сигналов (P/R).

    Вес сигнала убывает с периодом полураспада 2 месяца."""
    a, b = 0.4, 4.0
    am = month_index(asof)
    for s in inp.get("kremlin_signals", []):
        y, m = map(int, s["month"].split("-"))
        age = max(0, am - (y * 12 + m - 1))
        w = 0.5 ** (age / 2.0)
        if s["type"] == "P":
            a += w
        elif s["type"] == "R":
            b += w
    return a, b


def front_fail_rate(inp, asof):
    """Доля неуспешных для РФ месяцев (экспоненциальное сглаживание)."""
    fm = sorted(inp.get("front_months", []), key=lambda x: x["month"])
    f = 0.5
    for x in fm:
        f = f + (1.0 / 6.0) * ((1 - x["success"]) - f)
    return f


def market_hazard(inp, asof, horizon_months):
    for m in inp.get("markets", []):
        if m.get("key") == "ceasefire_by_next_year":
            p = float(m["p"])
            months = (asof.year + 1) * 12 + 11 - month_index(asof) + 1
            return -math.log(max(1e-6, 1 - p)) / months, months, p
    return None, 0, None


# ---------------------------------------------------------------- simulation
def simulate(inp, asof, n, seed, opts=None, record=False):
    opts = opts or {}
    rng = np.random.default_rng(seed)
    f32 = np.float32
    m0 = month_index(asof)
    days_in_month = (dt.date(asof.year + (asof.month == 12), asof.month % 12 + 1, 1) - dt.date(asof.year, asof.month, 1)).days
    frac0 = (days_in_month - asof.day + 1) / days_in_month
    M = (END_YEAR + 1) * 12 - m0  # число шагов
    war_start = dt.date.fromisoformat(inp["war_start"])
    t_war0 = (asof - war_start).days / 30.4375

    P = {}
    for k, spec in PARAMS.items():
        if spec[2] != "special":
            P[k] = draw_param(rng, spec, n).astype(f32)
    a, b = kremlin_prior(inp, asof)
    P["pF_init"] = (PF_SCALE * rng.beta(a, b, n)).astype(f32) * f32(opts.get("pf_mult", 1.0))
    P["kappa0"] = P["kappa0"] * f32(opts.get("kappa_mult", 1.0))
    P["rho1"] = np.clip(P["rho1"] * f32(opts.get("rho_mult", 1.0)), 0, 0.95)
    uk = inp["ukraine"]
    P["A0"] = rng.uniform(uk["coverage_low"], uk["coverage_high"], n).astype(f32)
    if "oil_fix" in opts:
        P["oil_lr"][:] = opts["oil_fix"]
    P0 = {k: v.copy() for k, v in P.items()}

    w_hist = opts.get("w_hist", W_HIST)
    us_probs = np.array(opts.get("us_probs", inp["us_policy_probs"]), dtype=float)
    us_probs = us_probs / us_probs.sum()
    talks_active = bool(inp.get("talks_active", True))
    ru = inp["russia"]
    def_ref = ru["deficit_ref"]
    h_mkt, mkt_months, _ = market_hazard(inp, asof, M)
    w_mkt = opts.get("w_mkt", W_MKT)

    # состояния
    U = np.full(n, 100.0, f32)
    R = np.full(n, 100.0, f32)
    Oil = np.full(n, float(inp["oil"]["brent_usd"]), f32)
    if "oil_fix" in opts:
        Oil[:] = opts["oil_fix"]
    Def = np.full(n, float(ru["deficit_gdp"]), f32)
    def_base = Def.copy()
    L = np.full(n, float(ru["nwf_liquid_gdp"]), f32)
    A = P["A0"].copy()
    fail = np.full(n, front_fail_rate(inp, asof), f32)
    us = rng.choice(3, size=n, p=us_probs).astype(np.int8)
    kstate = np.zeros(n, np.int8)        # 0 — максимализм, 1 — курс сменился
    G = np.zeros(n, f32)
    BIG = np.int32(10 ** 6)
    tA = np.full(n, BIG, np.int32)       # месяц (абсолютный индекс) начала первого перемирия
    tB = np.full(n, BIG, np.int32)       # устойчивое перемирие / конец
    tC = np.full(n, BIG, np.int32)
    tE = np.full(n, BIG, np.int32)
    tL0 = np.full(n, BIG, np.int32)      # исчерпание ликвидного ФНБ
    collapsed = np.zeros(n, bool)
    term = np.zeros(n, np.int8)          # 0 freeze, 1 ru_terms, 2 ua_collapse, 3 ru_collapse
    in_cf = np.zeros(n, bool)            # идёт перемирие
    cf_start = np.full(n, BIG, np.int32)
    cf_fail_at = np.full(n, BIG, np.int32)
    cf_term = np.zeros(n, np.int8)
    ended = np.zeros(n, bool)            # B наступило
    eternal = rng.random(n) < P["eternal"]

    cf = inp.get("ceasefire") or {}
    if cf.get("active") and cf.get("start"):
        s = dt.date.fromisoformat(cf["start"])
        sm = month_index(s)
        tA[:] = sm
        tE[:] = sm
        in_cf[:] = True
        cf_start[:] = sm
        age = m0 - sm
        if age >= 12:
            tB[:] = sm
            ended[:] = True
            in_cf[:] = False
        else:
            p_fail_rest = P["rho1"] * (12 - age) / 12.0
            fails = rng.random(n) < p_fail_rest
            cf_fail_at[fails] = m0 + rng.integers(0, 12 - age, fails.sum())
        if cf.get("comprehensive"):
            tC[:] = sm

    snaps = {}
    snap_years = list(range(asof.year, asof.year + 10))
    lnS = lambda t: -LOMAX_ALPHA * np.log1p(t / LOMAX_LAMBDA)

    for k in range(M):
        mi = m0 + k
        dtm = frac0 if k == 0 else 1.0
        war = ~ended & ~in_cf
        # --- курс США (переключение раз в ~30 мес.)
        sw = rng.random(n) < (1 / 30.0) * dtm
        if sw.any():
            us[sw] = rng.choice(3, size=int(sw.sum()), p=us_probs)
        # --- нефть
        z = rng.standard_normal(n, dtype=f32)
        if "oil_fix" not in opts:
            Oil = Oil * np.exp(f32(0.05 * dtm) * (np.log(P["oil_lr"]) - np.log(Oil)) + f32(0.075 * math.sqrt(dtm)) * z)
            Oil = np.where(us == 0, Oil * f32(1 - 0.0015 * dtm), Oil)
        # --- бюджет РФ
        yrs = (k + dtm) / 12.0
        def_base = np.where(war | in_cf, def_base + P["d_trend"] * f32(dtm / 12.0),
                            def_base + (f32(1.8) - def_base) * f32(dtm / 18.0))
        def_base = np.clip(def_base, 0.5, 8.0)
        Def = np.clip(def_base + P["oil_dep"] * (float(inp["oil"]["brent_usd"]) - Oil) / 10.0
                      + f32(0.25) * rng.standard_normal(n, dtype=f32), 0.0, 10.0)
        L = np.where(war | in_cf, np.maximum(L - np.maximum(Def - P["B_cap"], 0) * f32(dtm / 12.0), 0), L)
        newL0 = (L <= 0.0) & (tL0 == BIG)
        tL0[newL0] = mi
        RS = np.maximum(Def - def_ref, 0) / 2.0 + (L <= 0.05) * f32(1.0)
        # --- помощь Украине
        target = P["A_lr"] - np.where(us == 2, P["e_usUA"], 0)
        A = A + (target - A) * f32(dtm / 12.0) + f32(0.01) * rng.standard_normal(n, dtype=f32)
        A = np.clip(A, 0.3, 1.2)
        # --- фронт
        zU = rng.standard_normal(n, dtype=f32)
        zR = rng.standard_normal(n, dtype=f32)
        dU = (P["nU"] + P["tU"] + 2.0 * (A - 0.85)) / 100.0 * dtm + 0.012 * math.sqrt(dtm) * zU
        dR = (P["nR"] + P["tR"] - 0.04 * RS) / 100.0 * dtm + 0.012 * math.sqrt(dtm) * zR
        U = np.where(war, U * np.exp(dU), U)
        R = np.where(war, R * np.exp(dR), R)
        G = np.where(war, 25.0 * (R - U) + 80.0 * rng.standard_normal(n, dtype=f32) + 5.0, 0.0).astype(f32)
        succ = (G > 150).astype(f32)
        fail = np.where(war, fail + (1 / 6.0) * dtm * ((1 - succ) - fail), fail)
        # --- обвалы фронта
        gap = np.abs(R - U)
        p_coll = P["f_coll"] * np.exp(np.minimum(gap - 10.0, 60.0) / 6.0) * dtm
        coll = war & (rng.random(n) < np.minimum(p_coll, 0.5))
        if coll.any():
            ua_side = coll & (U < R)
            collapsed |= coll
            end_now = coll & (rng.random(n) < 0.08)
            idx = end_now & ~ended
            term[idx & ua_side] = 2
            term[idx & ~ua_side] = 3
            tB[idx] = mi
            tE[idx] = np.minimum(tE[idx], mi)
            ended |= idx
            # без конца войны: проигравшая сторона становится уступчивее
            P["c0"] = np.where(coll & ~end_now & ua_side, np.minimum(P["c0"] + 0.35, 0.95), P["c0"])
            kstate = np.where(coll & ~end_now & ~ua_side, 1, kstate).astype(np.int8)
            R = np.where(coll & ua_side, R * 1.05, R)
            U = np.where(coll & ~ua_side, U * 1.05, U)
        war = ~ended & ~in_cf
        # --- курс Кремля
        kap = P["kappa0"] * (1 + RS) * dtm
        flip_up = (kstate == 0) & (rng.random(n) < kap + P["p_lead"] * dtm)
        flip_dn = (kstate == 1) & (rng.random(n) < P["kFM0"] * dtm)
        kstate = np.where(flip_up, 1, np.where(flip_dn, 0, kstate)).astype(np.int8)
        t_war = t_war0 + k
        ru_logit = (logit(P["pF_init"]) + np.where(kstate == 1, 2.2, 0.0)
                    + P["b_RS"] * RS + P["b_opt"] * (fail - 0.5) * 2.0
                    + P["b_cas"] * (t_war - 58.0) / 24.0
                    + np.where(us == 0, P["e_usRF"], 0.0))
        ru_ready = sigmoid(ru_logit)
        strain = (1.0 - A) + (100.0 - U) / 40.0
        c_t = sigmoid(logit(P["c0"]) + P["g_UA"] * (strain - 0.15)
                      + np.where(us == 2, P["g_usUA"], 0.0))
        ua_ready = P["u_freeze"] + (1 - P["u_freeze"]) * c_t
        p_neg = P["p_neg"] * np.where(us == 1, 1.05, 0.95)
        if not talks_active and k < 6:
            p_neg = p_neg * 0.5
        h_mech = p_neg * ru_ready * ua_ready
        h_hist = LOMAX_ALPHA / (LOMAX_LAMBDA + t_war)
        h = (1 - w_hist) * h_mech + w_hist * h_hist
        if h_mkt is not None and k < mkt_months:
            h = (1 - w_mkt) * h + w_mkt * h_mkt
        p_start = 1 - np.exp(-h * dtm)
        start = war & (rng.random(n) < p_start)
        if start.any():
            in_cf |= start
            cf_start[start] = mi
            tA[start] = np.minimum(tA[start], mi)
            tE[start] = np.minimum(tE[start], mi)
            ru_share = (1 - P["u_freeze"]) * c_t / ua_ready
            cf_term[start] = np.where(rng.random(n)[start] < ru_share[start], 1, 0)
            fails = start & (rng.random(n) < P["rho1"])
            cf_fail_at[fails] = mi + rng.integers(1, 12, int(fails.sum()))
            comp = start & (rng.random(n) < P["p_comp"])
            tC[comp] = np.minimum(tC[comp], mi)
        # --- срывы и закрепление перемирий
        brk = in_cf & (cf_fail_at <= mi)
        if brk.any():
            in_cf &= ~brk
            cf_fail_at[brk] = BIG
            tC[brk & (tC == cf_start)] = BIG
            P["rho1"] = np.where(brk, P["rho1"] * 0.8, P["rho1"])
        hold = in_cf & (mi - cf_start >= 11)
        if hold.any():
            tB[hold] = cf_start[hold]
            term[hold] = cf_term[hold]
            ended |= hold
            in_cf &= ~hold
        # --- переход заморозки в комплексный договор
        conv = ended & (tC == BIG) & ~eternal & (rng.random(n) < (1 / 24.0) * dtm)
        tC[conv] = mi
        # --- снимки на конец года
        if record and (mi % 12 == 11) and (mi // 12) in snap_years:
            wmask = ~ended & ~in_cf
            q = lambda x: [round(float(v), 3) for v in np.quantile(x, [0.1, 0.5, 0.9])]
            gq = q(G[wmask]) if wmask.any() else [0.0, 0.0, 0.0]
            snaps[mi // 12] = {
                "year": mi // 12, "U": [round(v, 1) for v in q(U)], "R": [round(v, 1) for v in q(R)],
                "Def": q(Def), "L": q(L), "A": q(A), "Oil": q(Oil), "G": gq,
                "share_war": round(float(wmask.mean()), 4),
            }

    # перемирие, начавшееся, но не закончившееся к горизонту, считаем B
    tB = np.where(in_cf & (cf_fail_at == BIG), cf_start, tB)
    return dict(tA=tA, tB=tB, tC=tC, tE=tE, tL0=tL0, term=term, collapsed=collapsed,
                ended=ended | (tB < BIG), P=P0, snaps=snaps, m0=m0, BIG=BIG,
                pF=float(P["pF_init"].mean()), kappa=float(P["kappa0"].mean()))


# ---------------------------------------------------------------- summaries
def cum_by_years(t, years):
    return [round(float((t <= y * 12 + 11).mean()), 6) for y in years]


def quant_month(t, q):
    v = np.quantile(t, q, method="lower")
    return mstr(int(v)) if v < 10 ** 6 else "> %d" % END_YEAR


def terms_share(r, mask=None):
    m = r["tB"] < r["BIG"]
    if mask is not None:
        m &= mask
    tot = max(1, int(m.sum()))
    t = r["term"][m]
    return [float((t == i).sum()) / tot for i in range(4)]


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y, kind="stable")).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / math.sqrt((rx * rx).sum() * (ry * ry).sum()))


def base_curve(inp, asof, years):
    war_start = dt.date.fromisoformat(inp["war_start"])
    t0 = (asof - war_start).days / 30.4375
    out = []
    for y in years:
        t = (dt.date(y, 12, 31) - asof).days / 30.4375
        s = ((LOMAX_LAMBDA + t0) / (LOMAX_LAMBDA + t0 + t)) ** LOMAX_ALPHA
        out.append(1 - s)
    return out


def run(inp, n, seed, opts=None, record=False):
    parts = []
    for i in range(0, n, CHUNK):
        parts.append(simulate(inp, ASOF, min(CHUNK, n - i), seed + i, opts, record))
    r = {}
    for k in ("tA", "tB", "tC", "tE", "tL0", "term", "collapsed", "ended"):
        r[k] = np.concatenate([p[k] for p in parts])
    r["P"] = {k: np.concatenate([p["P"][k] for p in parts]) for k in parts[0]["P"]}
    r["BIG"] = parts[0]["BIG"]
    r["m0"] = parts[0]["m0"]
    w = np.array([len(p["tA"]) for p in parts], float)
    r["pF"] = float(np.dot([p["pF"] for p in parts], w) / w.sum())
    r["kappa"] = float(np.dot([p["kappa"] for p in parts], w) / w.sum())
    if record:
        snaps = []
        for y in sorted(parts[0]["snaps"]):
            s = dict(parts[0]["snaps"][y])  # первый блок как представитель
            snaps.append(s)
        r["snaps"] = snaps
    return r


def main():
    global ASOF
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n", type=int, default=N_DEFAULT)
    ap.add_argument("--nvar", type=int, default=N_VARIANT)
    args = ap.parse_args()
    t_start = time.time()
    inp = json.load(open(args.inputs, encoding="utf-8"))
    ASOF = dt.date.fromisoformat(inp["asof"])
    y0 = ASOF.year
    years = list(range(y0, y0 + 10))
    # Первый «показательный» год: текущий, а в последнем квартале (с октября) — следующий.
    # Так же считает страница сайта (yS в index.html), поэтому годы в таблицах и карточках совпадают.
    ys = y0 + (1 if ASOF.month >= 10 else 0)

    r = run(inp, args.n, SEED, record=True)
    tB, tA, tC, tE = r["tB"], r["tA"], r["tC"], r["tE"]
    med = float(np.quantile(tB, 0.5, method="lower"))
    headline = {
        "median_B": quant_month(tB, 0.5), "q10_B": quant_month(tB, 0.1), "q90_B": quant_month(tB, 0.9),
        "q25_B": quant_month(tB, 0.25), "q75_B": quant_month(tB, 0.75),
        "q05_B": quant_month(tB, 0.05), "q95_B": quant_month(tB, 0.95),
        "median_B_dec": round(med // 12 + ((med % 12) + 0.5) / 12, 3) if med < 10 ** 6 else None,
        "median_A": quant_month(tA, 0.5), "q10_A": quant_month(tA, 0.1), "q90_A": quant_month(tA, 0.9),
        "median_C": quant_month(tC, 0.5), "median_E": quant_month(tE, 0.5),
        "p_no_peace_2040": round(float((tC > 2040 * 12 + 11).mean()), 4),
        "mean_pF": round(r["pF"], 4), "kappa_mean_month": round(r["kappa"], 5),
        "mc_se_pp": round(100 * math.sqrt(0.25 / args.n), 2),
    }
    cum = {"A": cum_by_years(tA, years), "B": cum_by_years(tB, years), "C": cum_by_years(tC, years),
           "E": cum_by_years(tE, years), "base": base_curve(inp, ASOF, years)}
    dist = []
    prev = 0.0
    for i, y in enumerate(years):
        d = {"label": str(y), "p": round(cum["B"][i] - prev, 6)}
        if i == 0:
            d["note"] = TXT_PARTIAL
        dist.append(d)
        prev = cum["B"][i]
    y_last = years[-1]
    p_mid = float((tB <= (y_last + 4) * 12 + 11).mean())
    dist.append({"label": "%d–%d" % (y_last + 1, y_last + 4), "p": round(p_mid - prev, 6)})
    dist.append({"label": TXT_LATER, "p": round(1 - p_mid, 6)})

    yB = np.where(tB < r["BIG"], tB // 12, 9999)
    s4 = r["collapsed"].copy()
    s1 = ~s4 & (yB <= y0 + 1)
    s2 = ~s4 & (yB >= y0 + 2) & (yB <= y0 + 3)
    s3 = ~s4 & (yB >= y0 + 4) & (yB <= y0 + 6)
    s5 = ~s4 & (yB >= y0 + 7)
    sc_masks = [s1, s2, s3, s4, s5]
    fmt = dict(y1=y0 + 1, y2=y0 + 2, y3=y0 + 3, y4=y0 + 4, y6=y0 + 6, y7=y0 + 7)
    scenarios = []
    for (sid, name, rule), m in zip(SCENARIOS, sc_masks):
        yy = yB[m]
        yy = yy[yy < 9999]
        ts = terms_share(r, m)
        scenarios.append({"id": sid, "name": name, "rule": rule.format(**fmt), "p": round(float(m.mean()), 6),
                          "median_year": int(np.median(yy)) if len(yy) else None,
                          "share_freeze": ts[0], "share_ru_terms": ts[1]})
    ts = terms_share(r)
    terms = {"freeze": ts[0], "ru_terms": ts[1], "ua_collapse": ts[2], "ru_collapse": ts[3]}

    sens_year = ys + 1
    hit = (tB <= sens_year * 12 + 11)
    tBf = np.minimum(tB, (END_YEAR + 1) * 12).astype(np.float64)
    sens = []
    for k, (name, group, _, _) in PARAMS.items():
        x = r["P"][k]
        lo, hi = np.quantile(x, [0.2, 0.8])
        d = 100 * (hit[x >= hi].mean() - hit[x <= lo].mean())
        idx = np.random.default_rng(1).choice(len(x), size=min(len(x), 200_000), replace=False)
        sens.append({"key": k, "name": name, "group": group, "delta_pp": round(float(d), 1),
                     "spearman": round(spearman(x[idx], tBf[idx]), 3)})
    sens.sort(key=lambda s: -abs(s["delta_pp"]))
    sens = sens[:10]

    nz = np.quantile(r["tL0"], 0.5, method="lower")
    nwf_zero = mstr(int(nz)) if nz < 10 ** 6 else "> %d" % END_YEAR

    variants = []
    vy = [ys + 1, ys + 3]
    for i, (name, opts) in enumerate(VARIANTS):
        v = run(inp, args.nvar, SEED + 7919 * (i + 1), opts)
        variants.append({"name": name, "median_B": quant_month(v["tB"], 0.5),
                         "p_y2": round(float((v["tB"] <= vy[0] * 12 + 11).mean()), 5),
                         "p_y4": round(float((v["tB"] <= vy[1] * 12 + 11).mean()), 5),
                         "ru_terms": terms_share(v)[1]})

    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    out = {
        "asof": inp["asof"], "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "n_paths": args.n,
        "war_days": (ASOF - dt.date.fromisoformat(inp["war_start"])).days,
        "headline": headline, "years": years, "cum": cum, "dist_B": dist, "scenarios": scenarios,
        "terms": terms, "sensitivity": sens, "sensitivity_year": sens_year, "dynamics": r["snaps"],
        "nwf_zero": nwf_zero, "variants": variants, "variant_years": vy,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "forecast.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    hp = os.path.join(args.outdir, "history.json")
    hist = json.load(open(hp, encoding="utf-8")) if os.path.exists(hp) else []
    mkt = next((m["p"] for m in inp.get("markets", []) if m.get("key") == "ceasefire_by_next_year"), None)
    entry = {"date": inp["asof"], "median_B": headline["median_B"], "median_B_dec": headline["median_B_dec"],
             "p_B_next": cum["B"][1], "p_B_y2": cum["B"][2], "p_E_next": cum["E"][1],
             "pF": headline["mean_pF"], "market_next": mkt}
    hist = [h for h in hist if h.get("date") != inp["asof"]] + [entry]
    hist.sort(key=lambda h: h["date"])
    with open(hp, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False, indent=1)
    print(json.dumps({"median_B": headline["median_B"], "cumB": cum["B"], "cumA": cum["A"][:4],
                      "cumC": cum["C"][:6], "pF": headline["mean_pF"], "nwf_zero": nwf_zero,
                      "terms": terms, "runtime": out["runtime_sec"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
