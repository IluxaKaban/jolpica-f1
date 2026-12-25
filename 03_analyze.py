import warnings
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import BASE, CHARTS, DATA

warnings.filterwarnings("ignore")

# ---------------- Настройки ----------------
CIRCUIT = "monza"     # трасса для пункта 6 (circuit_id)
MIN_RACES = 20        # минимум гонок у пилота для кластеризации
N_CLUSTERS = 3        # сколько групп искать
LAST_SEASON = None    # последний сезон
# -----------------------------------------------------------

plt.rcParams.update({"figure.figsize": (9, 5), "axes.grid": True, "grid.alpha": 0.3})
report = []


def say(text=""):
    print(text)
    report.append(str(text))


def labels(ax, fmt="%d", horizontal=False):
    for c in ax.containers:
        ax.bar_label(c, fmt=fmt, fontsize=8, padding=2)
    if horizontal:
        ax.margins(x=0.12)
    else:
        ax.margins(y=0.12)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=150)
    plt.close(fig)


# =============== 0. Загрузка и очистка ===============
df = pd.read_csv(DATA / "results.csv")
df = df.drop_duplicates(subset=["season", "round", "driver_id"])
if LAST_SEASON:
    df = df[df.season <= LAST_SEASON]


def status_group(s):
    """Сводим десятки статусов к четырём группам."""
    s = str(s)
    if s == "Finished" or s.startswith("+") or s == "Lapped":
        return "finished"            # финишировал 
    if s == "Disqualified":
        return "dq"                  # дисквалифицирован
    if s in ("Did not start", "Did not qualify", "Did not prequalify", "Withdrew", "107% Rule"):
        return "dns"                 # не стартовал
    return "dnf"                     # сход 


df["status_group"] = df["status"].map(status_group)
df["decade"] = df["season"] // 10 * 10
df["finished"] = df.status_group == "finished"
df["started"] = df.status_group != "dns"
df["dnf"] = df.status_group == "dnf"
df["win"] = df.finished & (df.finish == 1)
df["podium"] = df.finished & (df.finish <= 3)

status_table = df.groupby(["status", "status_group"]).size().rename("count").reset_index().sort_values("count", ascending=False)
status_table.to_csv(DATA / "statuses_mapping.csv", index=False)

say("=== ДАННЫЕ ===")
say(f"Строк: {len(df)}, сезонов: {df.season.nunique()} ({df.season.min()}-{df.season.max()}), "
    f"гонок: {df.groupby(['season', 'round']).ngroups}, пилотов: {df.driver_id.nunique()}")
say("Группы статусов: " + ", ".join(f"{k}={v}" for k, v in df.status_group.value_counts().items()))
say(f"Таблица соответствия статусов сохранена: {DATA / 'statuses_mapping.csv'} (проверьте её глазами)")
last = df.season.max()
say(f"Гонок в последнем сезоне ({last}): {df[df.season == last]['round'].nunique()} "
    f"(если сезон не завершён, поставьте LAST_SEASON в настройках)")

# =============== 1. Старт и финиш ===============
say("\n=== 1. СТАРТ И ФИНИШ ===")
fin = df[df.finished & (df.grid > 0) & df.finish.notna()]
rho = fin.grid.corr(fin.finish, method="spearman")
say(f"Корреляция Спирмена (старт, финиш) по всем годам: {rho:.2f}")

by_decade = {d: g.grid.corr(g.finish, method="spearman") for d, g in fin.groupby("decade")}
by_decade = pd.Series(by_decade)
pole = df[(df.grid == 1) & df.started]
pole_win = pole.groupby("decade").win.mean() * 100
pole_podium = pole.groupby("decade").podium.mean() * 100
say("Корреляция по десятилетиям:\n" + by_decade.round(2).to_string())
say("Доля побед с поула по десятилетиям, %:\n" + pole_win.round(1).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
by_decade.plot(kind="bar", ax=ax[0], color="#2a6fbb")
ax[0].set_title("Корреляция Спирмена: старт и финиш")
ax[0].set_xlabel("Десятилетие"); ax[0].set_ylabel("Корреляция")
pole_win.plot(kind="bar", ax=ax[1], color="#d9822b")
ax[1].set_title("Доля побед у стартовавших с поула, %")
ax[1].set_xlabel("Десятилетие"); ax[1].set_ylabel("%")
labels(ax[0], "%.2f"); labels(ax[1], "%.0f")
save(fig, "01_start_vs_finish.png")

# =============== 2. Надёжность ===============
say("\n=== 2. НАДЁЖНОСТЬ (доля сходов) ===")
base = df[df.started & (df.status_group != "dq")]
dnf_rate = base.groupby("season").dnf.mean() * 100
say(f"Доля сходов: 1950-е: {dnf_rate[dnf_rate.index < 1960].mean():.1f}%, "
    f"последние 10 сезонов: {dnf_rate.tail(10).mean():.1f}%")

fig, ax = plt.subplots()
ax.plot(dnf_rate.index, dnf_rate.values, color="#c0392b")
ax.set_title("Доля сходов по сезонам, %")
ax.set_xlabel("Сезон"); ax.set_ylabel("% сошедших от стартовавших")
for yr in (dnf_rate.idxmax(), dnf_rate.idxmin(), dnf_rate.index[-1]):
    ax.annotate(f"{yr}: {dnf_rate[yr]:.0f}%", (yr, dnf_rate[yr]), xytext=(6, 8), textcoords="offset points",
                fontsize=9, arrowprops=dict(arrowstyle="-", alpha=0.5))
    ax.scatter([yr], [dnf_rate[yr]], color="black", s=20, zorder=3)
save(fig, "02_dnf_by_season.png")

reasons = df[df.dnf & (df.season <= 2024)].status.value_counts().head(12)
say("Топ причин схода (1950-2024):\n" + reasons.to_string())
say("Примечание: с 2025 года API записывает все сходы как Retired, причины с 2025 не различаются.")
fig, ax = plt.subplots()
reasons.sort_values().plot(kind="barh", ax=ax, color="#8e44ad")
ax.set_title("Самые частые причины схода (1950-2024)")
ax.set_xlabel("Число случаев")
labels(ax, "%d", horizontal=True)
save(fig, "02b_dnf_reasons.png")

# =============== 3. Рейтинги ===============
say("\n=== 3. РЕЙТИНГИ ===")
wins_d = df[df.win].groupby("driver").size().nlargest(10)
pod_d = df[df.podium].groupby("driver").size().nlargest(10)
wins_t = df[df.win].groupby("team").size().nlargest(10)
say("Топ-10 пилотов по победам:\n" + wins_d.to_string())
say("Топ-10 команд по победам:\n" + wins_t.to_string())

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, s, title, c in zip(ax, [wins_d, pod_d, wins_t], ["Пилоты: победы", "Пилоты: подиумы", "Команды: победы"],
                          ["#27ae60", "#2980b9", "#e67e22"]):
    s.sort_values().plot(kind="barh", ax=a, color=c)
    a.set_title(title); a.set_ylabel("")
    labels(a, "%d", horizontal=True)
save(fig, "03_rankings.png")

# =============== 4. Доминирование команд ===============
say("\n=== 4. ДОМИНИРОВАНИЕ КОМАНД ===")
w = df[df.win].groupby(["season", "team"]).size().rename("wins").reset_index()
total_w = w.groupby("season").wins.sum().rename("total")
top = w.sort_values("wins", ascending=False).drop_duplicates("season").set_index("season")
dom = top.join(total_w)
dom["share"] = dom.wins / dom.total * 100
dom = dom.sort_index()
dom.to_csv(DATA / "dominance_by_season.csv")
best = dom.share.idxmax()
say(f"Самый доминирующий сезон: {best}, команда {dom.loc[best, 'team']}, "
    f"{dom.loc[best, 'wins']} из {dom.loc[best, 'total']} побед ({dom.loc[best, 'share']:.0f}%)")

fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(dom.index, dom.share, color="#16a085")
ax.set_title("Доля побед лучшей команды сезона, %")
ax.set_xlabel("Сезон"); ax.set_ylabel("%")
for yr, row in dom.nlargest(5, "share").iterrows():
    ax.annotate(f"{yr}\n{row.team}\n{row.share:.0f}%", (yr, row.share), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=7)
ax.margins(y=0.2)
save(fig, "04_dominance.png")

# =============== 5. Страны ===============
say("\n=== 5. СТРАНЫ (по национальности пилотов) ===")
nat_wins = df[df.win].groupby("nationality").size().nlargest(10)
nat_drivers = df.groupby("nationality").driver_id.nunique().nlargest(10)
say("Победы по национальностям:\n" + nat_wins.to_string())

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
nat_wins.sort_values().plot(kind="barh", ax=ax[0], color="#c0392b")
ax[0].set_title("Победы по национальности пилота"); ax[0].set_ylabel("")
nat_drivers.sort_values().plot(kind="barh", ax=ax[1], color="#7f8c8d")
ax[1].set_title("Число разных пилотов"); ax[1].set_ylabel("")
labels(ax[0], "%d", horizontal=True); labels(ax[1], "%d", horizontal=True)
save(fig, "05_countries.png")

# =============== 6. Одна трасса ===============
say(f"\n=== 6. ТРАССА: {CIRCUIT} ===")
cdf = df[df.circuit_id == CIRCUIT]
if cdf.empty:
    say(f"Трасса '{CIRCUIT}' не найдена. Доступные circuit_id: " + ", ".join(sorted(df.circuit_id.dropna().unique())[:40]))
else:
    cb = cdf[cdf.started & (cdf.status_group != "dq")]
    c_dnf = cb.groupby("decade").dnf.mean() * 100
    c_races = cdf.groupby("decade").apply(lambda g: g[["season", "round"]].drop_duplicates().shape[0])
    c_winners = cdf[cdf.win].groupby("driver").size().nlargest(5)
    say("Больше всего побед на трассе:\n" + c_winners.to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    c_dnf.plot(kind="bar", ax=ax[0], color="#c0392b")
    ax[0].set_title(f"{CIRCUIT}: доля сходов по десятилетиям, %"); ax[0].set_xlabel("Десятилетие")
    c_races.plot(kind="bar", ax=ax[1], color="#2980b9")
    ax[1].set_title(f"{CIRCUIT}: число гонок"); ax[1].set_xlabel("Десятилетие")
    labels(ax[0], "%.0f"); labels(ax[1], "%d")
    save(fig, "06_circuit.png")

# =============== 7. Кластеризация пилотов ===============
say("\n=== 7. КЛАСТЕРИЗАЦИЯ ПИЛОТОВ (KMeans) ===")
st = df[df.started & (df.status_group != "dq")]
drivers = st.groupby("driver_id").agg(
    driver=("driver", "first"),
    races=("finish", "size"),
    podium_rate=("podium", "mean"),
    dnf_rate=("dnf", "mean"),
    wins=("win", "sum"),
)
drivers["avg_finish"] = st[st.finished].groupby("driver_id").finish.mean()
drivers = drivers[(drivers.races >= MIN_RACES)].dropna(subset=["avg_finish"])
say(f"Пилотов с {MIN_RACES}+ гонками: {len(drivers)}")

features = ["avg_finish", "podium_rate", "dnf_rate"]
X = StandardScaler().fit_transform(drivers[features])
km = KMeans(n_clusters=N_CLUSTERS, random_state=0, n_init=10)
drivers["cluster"] = km.fit_predict(X)

# Номера групп случайны, поэтому называем их по среднему финишу (чем меньше, тем лучше)
order = drivers.groupby("cluster").avg_finish.mean().sort_values().index.tolist()
names = ["Элита", "Середняки", "Аутсайдеры"] if N_CLUSTERS == 3 else [f"Группа {i + 1}" for i in range(N_CLUSTERS)]
drivers["group"] = drivers.cluster.map({c: names[i] for i, c in enumerate(order)})
drivers.to_csv(DATA / "drivers_clusters.csv")

summary = drivers.groupby("group")[features + ["races"]].mean().round(2)
summary["pilots"] = drivers.groupby("group").size()
summary = summary.loc[[n for n in names if n in summary.index]]
say("Средние значения по группам:\n" + summary.to_string())
say("Названия групп даны автоматически по среднему финишу, проверьте, что они подходят по смыслу.")

fig, ax = plt.subplots(figsize=(10, 6))
colors = {"Элита": "#27ae60", "Середняки": "#f39c12", "Аутсайдеры": "#c0392b"}
for g, part in drivers.groupby("group"):
    ax.scatter(part.avg_finish, part.podium_rate * 100, s=40, alpha=0.75, label=f"{g} ({len(part)})",
               color=colors.get(g))
for _, row in drivers.nlargest(8, "wins").iterrows():
    ax.annotate(row.driver, (row.avg_finish, row.podium_rate * 100), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set_title("Группы пилотов: средний финиш и доля подиумов")
ax.set_xlabel("Средняя позиция на финише (меньше = лучше)"); ax.set_ylabel("Доля подиумов, %")
ax.legend()
save(fig, "07_clusters.png")

# =============== 8. Модель: предсказание подиума ===============
say("\n=== 8. МОДЕЛЬ: подиум по стартовой позиции ===")
m = df[df.started & (df.grid > 0)].copy()
m["y"] = m.podium.astype(int)
cut = 2015 if m.season.max() >= 2020 else int(m.season.median())
train, test = m[m.season < cut], m[m.season >= cut]
clf = LogisticRegression().fit(train[["grid"]], train.y)
acc = clf.score(test[["grid"]], test.y)
baseline = 1 - test.y.mean()
say(f"Обучение на сезонах до {cut}, проверка на сезонах {cut}+")
say(f"Точность модели: {acc:.1%}; если всегда говорить 'не подиум': {baseline:.1%}")
if acc - baseline < 0.02:
    say("Вывод: модель по одной стартовой позиции почти не лучше простой догадки «подиума не будет», "
        "потому что подиумов мало (дисбаланс классов). Для прогноза нужны данные о команде и машине.")
else:
    say(f"Вывод: стартовая позиция улучшает прогноз на {(acc - baseline) * 100:.1f} п.п. относительно простой догадки.")

# =============== Интересные факты ===============
say("\n=== ИНТЕРЕСНЫЕ ФАКТЫ ===")
facts = []
facts.append(f"С поула побеждали в {pole.win.mean() * 100:.0f}% гонок за всю историю.")
hi, lo = dnf_rate.idxmax(), dnf_rate.idxmin()
facts.append(f"Самый ненадёжный сезон: {hi} (сходов {dnf_rate[hi]:.0f}%), самый надёжный: {lo} ({dnf_rate[lo]:.0f}%).")
facts.append(f"Самое большое доминирование: {dom.loc[best, 'team']} в {best} году выиграла {dom.loc[best, 'share']:.0f}% гонок.")
wn = df[df.win & (df.grid > 0)].nlargest(1, "grid").iloc[0]
facts.append(f"Самая неожиданная победа: {wn.driver} выиграл {wn.race} {int(wn.season)} со старта с позиции {int(wn.grid)}.")
top_d = wins_d.index[0]
facts.append(f"Больше всех побед у {top_d}: {wins_d.iloc[0]}.")
gain = df[df.finished & (df.grid > 0)].assign(g=lambda x: x.grid - x.finish).groupby("driver_id").agg(
    driver=("driver", "first"), races=("g", "size"), gain=("g", "mean"))
gain = gain[gain.races >= 50]
if not gain.empty:
    gr = gain.nlargest(1, "gain").iloc[0]
    facts.append(f"Лучший «прорывной» пилот (минимум 50 гонок): {gr.driver}, в среднем +{gr.gain:.1f} мест относительно старта.")
facts.append(f"Больше всего побед у пилотов национальности {nat_wins.index[0]}: {nat_wins.iloc[0]}.")
for i, f in enumerate(facts, 1):
    say(f"{i}. {f}")

(BASE / ("demo_report.txt" if "demo" in str(DATA) else "report.txt")).write_text("\n".join(report), encoding="utf-8")
say(f"\nГотово. Графики: {CHARTS}")
