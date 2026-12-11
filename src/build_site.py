"""Build the public webpage (docs/index.html) from the result tables.

Run after src.evaluate, src.explain and src.decision (run_all.py does this):
    .venv/bin/python -m src.build_site

Every number on the page is read from results/tables/ or data/processed/;
nothing is typed in by hand. Charts are drawn with matplotlib into
docs/figures/ (GitHub Pages serves the docs/ folder).
"""

import html
import json
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import DOCS, PROCESSED_CSV, ROOT, SETUPS  # noqa: E402
from src.features import party_demand  # noqa: E402

REPO_URL = "https://github.com/lcsansano/luciocar-15561-hw4"
FIG = DOCS / "figures"
TAB = ROOT / "results" / "tables"

# Reference data-viz palette (categorical slots in fixed order) + neutrals.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL = "Logistic regression"
RULE = "Average rate per ticket type (non-AI)"
TEN = "Assume 10% no-shows (organizer's rule)"


# ---------------------------------------------------------------- helpers
def t(setup, name):
    """Read one result table.

    Args:
        setup (str): Setup letter, e.g. "A".
        name (str): File name without ``.csv``.

    Returns:
        pandas.DataFrame: The table.
    """
    return pd.read_csv(TAB / setup / f"{name}.csv")


def pct(x, digits=1):
    """Format a share as a percentage string.

    Args:
        x (float): Share between 0 and 1.
        digits (int): Decimal places.

    Returns:
        str: e.g. "8.6%".
    """
    return f"{100 * x:.{digits}f}%"


def num(x, digits=0):
    """Format a number with thousands separators.

    Args:
        x (float): The number.
        digits (int): Decimal places.

    Returns:
        str: e.g. "8,992".
    """
    return f"{x:,.{digits}f}"


def table(df, caption=None):
    """Render a DataFrame as a simple HTML table.

    Args:
        df (pandas.DataFrame): Already formatted (strings) table.
        caption (str | None): Optional caption under the table.

    Returns:
        str: HTML.
    """
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    cap = f"<p class='caption'>{caption}</p>" if caption else ""
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{cap}"


def style_axes(ax):
    """Apply the quiet chart style: no top/right spines, light grid.

    Args:
        ax (matplotlib.axes.Axes): Axes to style.

    Returns:
        None.
    """
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    """Save a figure to docs/figures and close it.

    Args:
        fig (matplotlib.figure.Figure): The figure.
        name (str): File name, e.g. "rates.png".

    Returns:
        str: Relative path used in the HTML.
    """
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


# ---------------------------------------------------------------- data
def party_table(tickets):
    """One row per party: tickets, no-shows, rate, sell-out timing, weather.

    Args:
        tickets (pandas.DataFrame): Public ticket table.

    Returns:
        pandas.DataFrame: Party-level summary.
    """
    g = tickets.groupby("party")
    p = pd.DataFrame({
        "date": g["event_date"].first(),
        "tickets": g.size(),
        "noshows": g["y_noshow"].sum(),
        "rate": g["y_noshow"].mean(),
        "temp": g["temp_evening_c"].first(),
        "rain": g["rain_23_01"].first(),
    }).reset_index()
    p["weekday"] = pd.to_datetime(p["date"]).dt.day_name().str[:3]
    return p.merge(party_demand(tickets), on="party")


# ---------------------------------------------------------------- charts
def chart_party_rates(parties):
    """Bar chart: no-show rate of each party, party 8 marked as special.

    Args:
        parties (pandas.DataFrame): Output of ``party_table``.

    Returns:
        str: Image path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    colors = [BLUE if p != 8 else "#b9b9b9" for p in parties["party"]]
    bars = ax.bar(parties["party"].astype(str), 100 * parties["rate"], color=colors, width=0.62)
    for b, r in zip(bars, parties["rate"]):
        ax.text(b.get_x() + b.get_width() / 2, 100 * r + 0.3, f"{100 * r:.1f}%",
                ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhline(10, color=INK, linestyle="--", linewidth=1.1, zorder=1, label="organizer's 10% rule")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax)
    ax.set_ylabel("No-show rate (%)", color=MUTED, fontsize=9)
    ax.set_xlabel("Party (1 = Sep 2024 … 8 = Oct 2026); grey = party 8, Halloween special case",
                  color=MUTED, fontsize=8)
    ax.set_title("Share of sold tickets never scanned at the door, per party", loc="left", fontsize=10, color=INK)
    return save(fig, "party_rates.png")


def chart_sellout(parties):
    """Scatter: days sold out before the party vs no-show rate.

    Args:
        parties (pandas.DataFrame): Output of ``party_table``.

    Returns:
        str: Image path.
    """
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    learn = parties[parties["party"] <= 6]
    test7 = parties[parties["party"] == 7]
    special = parties[parties["party"] == 8]
    ax.scatter(learn["days_sold_out"], 100 * learn["rate"], s=60, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3, label="Learning parties 1–6")
    ax.scatter(test7["days_sold_out"], 100 * test7["rate"], s=80, marker="D", color=ORANGE,
               edgecolor="white", linewidth=1.5, zorder=3, label="Test party 7")
    ax.scatter(special["days_sold_out"], 100 * special["rate"], s=60, facecolor="white",
               edgecolor=MUTED, linewidth=1.5, zorder=3, label="Party 8 (special case)")
    offsets = {4: (6, 4), 6: (-12, -12), 2: (6, 4)}
    for _, r in parties.iterrows():
        ax.annotate(str(r["party"]), (r["days_sold_out"], 100 * r["rate"]),
                    xytext=offsets.get(int(r["party"]), (6, 4)), textcoords="offset points", fontsize=8, color=INK)
    r16 = learn["rate"].corr(learn["days_sold_out"])
    r17 = parties[parties["party"] <= 7]["rate"].corr(parties[parties["party"] <= 7]["days_sold_out"])
    ax.text(0.99, 0.60, f"correlation with no-show rate\nparties 1–6: {r16:.2f}   parties 1–7: {r17:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    style_axes(ax)
    ax.set_xlabel("Days the party was sold out before 18:00 on party day", color=MUTED, fontsize=9)
    ax.set_ylabel("No-show rate (%)", color=MUTED, fontsize=9)
    ax.set_title("Parties that sold out earlier had fewer no-shows", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return save(fig, "sellout.png")


def chart_forecasts(counts):
    """Grouped bars: predicted vs real no-shows on the test parties.

    Args:
        counts (pandas.DataFrame): party_counts.csv of setup A.

    Returns:
        str: Image path.
    """
    series = [("Real no-shows", "actual_noshows", INK), ("Organizer's 10% rule", TEN, AQUA),
              ("Ticket-type rule (no AI)", RULE, ORANGE), ("Logistic regression (ML)", MODEL, BLUE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(counts))
    w = 0.19
    for i, (label, col, color) in enumerate(series):
        vals = counts[col].to_numpy(dtype=float)
        bars = ax.bar(x + (i - 1.5) * w * 1.08, vals, width=w, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7.5, color=INK)
    ax.set_xticks(x)
    role = {7: "normal test", 8: "special case"}
    ax.set_xticklabels([f"Party {p}: {role.get(p, 'test')}\n({n:,} tickets)"
                        for p, n in zip(counts["party"], counts["tickets"])])
    style_axes(ax)
    ax.set_ylabel("No-shows", color=MUTED, fontsize=9)
    ax.set_title("ML comes closest at party 7; every method misses the Halloween special",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    return save(fig, "forecasts.png")


def chart_door(policy, party):
    """Horizontal bars: door tickets per policy vs the real no-shows (safe limit).

    Args:
        policy (pandas.DataFrame): door_policy.csv of setup A.
        party (int): Party to show.

    Returns:
        str: Image path.
    """
    p = policy[policy["party"] == party].copy()
    keep = {
        "Today: sell nothing extra": ("Today: sell nothing", MUTED),
        "Assume 10% (organizer's rule): cautious": ("10% rule, cautious", AQUA),
        "Average rate per ticket type (non-AI): cautious": ("Ticket-type rule, cautious", ORANGE),
        "Logistic regression + days sold out: cautious": ("ML model, cautious", BLUE),
        "Logistic regression + days sold out: sell the full forecast": ("ML model, full forecast", "#9cc3f0"),
    }
    p = p[p["policy"].isin(keep)].set_index("policy").loc[list(keep)].reset_index()
    real = int(p["actual_noshows"].iloc[0])
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    y = np.arange(len(p))[::-1]
    ax.barh(y, p["door_tickets"], color=[keep[k][1] for k in p["policy"]], height=0.6)
    for yi, d, over in zip(y, p["door_tickets"], p["over_capacity"]):
        note = f"{d}" + (f"  ({over} over capacity)" if over else "")
        ax.text(d + 1.5, yi, note, va="center", fontsize=8, color=INK)
    ax.axvline(real, color=INK, linestyle="--", linewidth=1.2)
    ax.text(real + 1, y[0] + 0.45, f"real no-shows = {real}", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([keep[k][0] for k in p["policy"]], fontsize=8.5, color=INK)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.set_xlim(0, max(p["door_tickets"].max(), real) * 1.45)
    ax.set_xlabel("Extra tickets sold at the door", color=MUTED, fontsize=9)
    ax.set_title(f"Party {party}: only the cautious ML policy stays below the real no-shows",
                 loc="left", fontsize=10, color=INK)
    return save(fig, f"door_party{party}.png")


def chart_rates(rates):
    """Two small bar panels: no-show rate by ticket type and by buyer history.

    Args:
        rates (pandas.DataFrame): variable_rates.csv of setup A.

    Returns:
        str: Image path.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    shared_max = 100 * rates[rates["variable"].isin(["ticket type", "buyer history"])]["noshow_rate"].max() * 1.8
    for ax, var, title in [(axes[0], "ticket type", "By ticket type"),
                           (axes[1], "buyer history", "By buyer history")]:
        r = rates[rates["variable"] == var].sort_values("noshow_rate")
        ax.barh(r["value"], 100 * r["noshow_rate"], color=BLUE, height=0.6)
        for i, (v, n) in enumerate(zip(r["noshow_rate"], r["tickets"])):
            ax.text(100 * v + 0.3, i, f"{100 * v:.1f}%  (n={n:,})", va="center", fontsize=7.5, color=INK)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlim(0, shared_max)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("No-show rate (%)", color=MUTED, fontsize=8)
    fig.suptitle("No-show rates on the learning parties (1–6)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return save(fig, "rates.png")


# ---------------------------------------------------------------- page
CSS = """
:root { --night:#140a26; --text:#f1edf7; --muted:#b9b0c9; --line:rgba(255,255,255,.12);
        --pink:#ff4fa3; --violet:#8b6cff; --cyan:#3fd8ff; --amber:#ffb547;
        --panel:#ffffff; --panel-ink:#191919; --panel-muted:#5f5f5f; --panel-line:#e6e3ea; --panel-head:#f4f1f8; }
* { box-sizing:border-box; }
html { scroll-behavior:smooth; }
body { margin:0; color:var(--text); font:16px/1.65 "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       background: radial-gradient(1200px 700px at 80% 10%, rgba(139,108,255,.28), transparent 60%),
                   radial-gradient(900px 600px at 5% 50%, rgba(214,79,255,.16), transparent 60%),
                   radial-gradient(900px 600px at 90% 90%, rgba(91,63,255,.18), transparent 60%), var(--night);
       background-attachment: fixed; }
h1, h2, h3, .big, .kicker, nav { font-family:"Space Grotesk", "Inter", sans-serif; }
a { color:var(--cyan); }
strong { color:#fff; }
.hero { position:relative; min-height:86vh; display:flex; align-items:flex-end; overflow:hidden; }
.hero > img, .band > img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; z-index:0; }
.hero::after { content:""; position:absolute; inset:0; z-index:1;
               background:linear-gradient(180deg, rgba(20,10,38,.05) 0%, rgba(20,10,38,.35) 35%, rgba(20,10,38,.78) 62%, rgba(20,10,38,.92) 85%, var(--night) 100%); }
.hero-inner { position:relative; z-index:2; }
.hero-inner { position:relative; z-index:2; max-width:980px; width:100%; margin:0 auto; padding:120px 16px 40px; }
.kicker { display:inline-block; font-size:.78rem; letter-spacing:.18em; text-transform:uppercase; color:var(--text);
          border:1px solid var(--line); background:rgba(13,10,20,.45); padding:6px 12px; border-radius:999px; }
h1 { text-shadow:0 2px 24px rgba(20,10,38,.6); font-size:clamp(2.2rem, 6vw, 4.4rem); line-height:1.04; margin:18px 0 14px; letter-spacing:-.02em; font-weight:700; }
h1 .glow { color:#ff6fc0; }
.lede { font-size:1.15rem; color:#e6def2; max-width:700px; margin:0; }
main { max-width:980px; margin:0 auto; padding:8px 16px 40px; }
nav { position:sticky; top:0; z-index:5; margin:0 -16px 8px; padding:10px 16px; display:flex; gap:6px; overflow-x:auto;
      background:rgba(20,10,38,.86); backdrop-filter:blur(10px); border-bottom:1px solid var(--line); font-size:.85rem; }
nav a { color:var(--muted); text-decoration:none; white-space:nowrap; padding:4px 10px; border-radius:999px; }
nav a:hover { color:#fff; background:rgba(255,255,255,.08); }
h2 { font-size:clamp(1.5rem, 3.4vw, 2.1rem); line-height:1.15; margin:72px 0 16px; letter-spacing:-.01em; scroll-margin-top:64px; }
h2 .num { display:inline-block; min-width:2.1em; margin-right:.4em; padding:.05em .45em; border-radius:10px; font-size:.7em; vertical-align:.15em; text-align:center;
          color:#0d0a14; background:linear-gradient(135deg, var(--pink), var(--violet)); }
h3 { font-size:1.12rem; margin:28px 0 8px; color:#fff; }
p, li { color:var(--text); }
ul, ol { padding-left:1.3em; }
li { margin:4px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:14px; margin:28px 0 8px; }
.tile { background:linear-gradient(160deg, rgba(255,255,255,.08), rgba(255,255,255,.03)); border:1px solid var(--line);
        border-radius:18px; padding:18px 18px 16px; }
.tile .big { font-size:2rem; font-weight:700; line-height:1.1; color:#fff; }
.tile .small { font-size:.86rem; color:var(--muted); margin-top:6px; }
figure { margin:24px 0; background:var(--panel); border-radius:18px; padding:16px; box-shadow:0 10px 40px rgba(0,0,0,.35); }
figure img { width:100%; height:auto; display:block; border-radius:8px; }
figcaption { font-size:.86rem; color:var(--panel-muted); margin-top:10px; }
.table-wrap { overflow-x:auto; margin:18px 0 6px; background:var(--panel); border-radius:14px; box-shadow:0 10px 40px rgba(0,0,0,.30); }
table { border-collapse:collapse; width:100%; font-size:.88rem; color:var(--panel-ink); }
th, td { border-bottom:1px solid var(--panel-line); padding:8px 12px; text-align:left; vertical-align:top; }
th { font-weight:600; color:var(--panel-muted); background:var(--panel-head); }
tr:last-child td { border-bottom:0; }
.caption { font-size:.82rem; color:var(--muted); margin:6px 2px 18px; }
.box { border:1px solid rgba(255,181,71,.45); background:rgba(255,181,71,.08); padding:18px 22px; border-radius:16px; margin:24px 0; }
.box h3 { margin-top:0; color:var(--amber); }
code { font-size:.88em; background:rgba(255,255,255,.08); padding:1px 6px; border-radius:6px; color:#fff; }
.band { position:relative; overflow:hidden; margin:56px 0 0; padding:150px 16px; text-align:center; }
.band::after { content:""; position:absolute; inset:0; z-index:1;
               background:linear-gradient(180deg, var(--night) 0%, rgba(20,10,38,.15) 22%, rgba(20,10,38,.30) 50%, rgba(20,10,38,.15) 78%, var(--night) 100%); }
.band p { position:relative; z-index:2; text-shadow:0 2px 20px rgba(0,0,0,.6); }
.band p { margin:0 auto; max-width:760px; font-family:"Space Grotesk", sans-serif; font-size:clamp(1.5rem, 4vw, 2.4rem); line-height:1.2; font-weight:600; color:#fff; }
.band p span { color:var(--amber); }
.photo-credit { position:absolute; right:16px; bottom:14px; z-index:3; font-size:.75rem; color:rgba(255,255,255,.8); background:rgba(20,10,38,.55); padding:3px 10px; border-radius:999px; }
.hero .photo-credit { top:14px; bottom:auto; }
footer { margin-top:72px; padding-top:20px; border-top:1px solid var(--line); font-size:.82rem; color:var(--muted); }
@media (max-width:600px) { .hero { min-height:70vh; } .tile .big { font-size:1.7rem; } h2 { margin-top:56px; } }
"""


def build():
    """Compute every page number from the tables, draw charts, write the HTML.

    Returns:
        None. Writes docs/index.html and docs/figures/*.png.
    """
    tickets = pd.read_csv(PROCESSED_CSV)
    prep = json.loads((PROCESSED_CSV.parent / "prepare_report.json").read_text())
    summ = json.loads((TAB / "A" / "summary.json").read_text())
    parties = party_table(tickets)
    metrics = t("A", "test_metrics").set_index("model")
    counts = t("A", "party_counts")
    preds = t("A", "test_predictions")
    dev = t("A", "dev_selection")
    alone = t("A", "variable_alone")
    rates = t("A", "variable_rates")
    fair = t("A", "fairness_gender")
    missed = t("A", "missed_profile").set_index(t("A", "missed_profile").columns[0])
    swings = t("A", "party_swings")
    policy = t("A", "door_policy")
    safety = t("A", "door_safety")
    ablation = t("A", "ablation_test")
    gender_rates = t("A", "gender_rates")

    # -------- headline numbers
    c7 = counts.set_index("party").loc[7]
    c8 = counts.set_index("party").loc[8]
    m, r, ten = metrics.loc[MODEL], metrics.loc[RULE], metrics.loc[TEN]
    rf = metrics.loc["Random forest"]
    always = metrics.loc["Always 'shows up' (no model)"]
    per_party_auc = {p: (roc_auc_score(g["y_noshow"], g[MODEL]), roc_auc_score(g["y_noshow"], g[RULE]))
                     for p, g in preds.groupby("party")}
    pol = policy.set_index(["policy", "party"])
    cautious = pol.loc[("Logistic regression + days sold out: cautious", 7)]
    cautious8 = pol.loc[("Logistic regression + days sold out: cautious", 8)]
    full7 = pol.loc[("Logistic regression + days sold out: sell the full forecast", 7)]
    ten_c7 = pol.loc[("Assume 10% (organizer's rule): cautious", 7)]
    rule_c7 = pol.loc[("Average rate per ticket type (non-AI): cautious", 7)]
    ten_full7 = pol.loc[("Assume 10% (organizer's rule): sell the full forecast", 7)]
    sf = safety.groupby("method")["safety_factor"].first()
    excluded = sum(prep["excluded_by_type"].values())
    rule_dev = dev[dev["model"] == RULE].iloc[0]
    lr_dev = dev[(dev["model"] == MODEL) & (dev["features"] == summ["main_features"])].iloc[0]
    n_parties_inside = int(swings["inside_chance_range"].sum())
    normal = parties[parties["party"] != 8]
    rate_lo, rate_hi = normal["rate"].min(), normal["rate"].max()
    p_lo = int(normal.loc[normal["rate"].idxmin(), "party"])
    p_hi = int(normal.loc[normal["rate"].idxmax(), "party"])
    ns_lo, ns_hi = int(normal["noshows"].min()), int(normal["noshows"].max())
    rate8 = float(parties.loc[parties["party"] == 8, "rate"].iloc[0])
    p_no8 = parties[parties["party"] != 8]
    same_venue = parties[parties["party"].isin([1, 2, 3, 5, 7])]
    corr_sell = p_no8["rate"].corr(p_no8["days_sold_out"])
    p16 = parties[parties["party"] <= 6]
    corr_sell_16 = p16["rate"].corr(p16["days_sold_out"])
    corr_sell_venue = same_venue["rate"].corr(same_venue["days_sold_out"])
    corr_temp = p_no8["rate"].corr(p_no8["temp"])
    abl = ablation[ablation["model"] == MODEL].set_index("features")
    weather_row = abl.loc["+ sell-out (days) + weather"]
    fair_g = fair.set_index(["features", "gender"])
    rec_w_g = (fair_g.loc[("without weather", "female"), "recall"], fair_g.loc[("without weather", "male"), "recall"])
    rec_wo_g = (fair_g.loc[("without weather and gender", "female"), "recall"],
                fair_g.loc[("without weather and gender", "male"), "recall"])
    gr = gender_rates.set_index(["tgroup", "gender"])["noshow_rate"]
    collected = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                               capture_output=True, text=True).stdout
    tests_count = sum(1 for line in collected.splitlines() if "::" in line)
    # Inputs ranked on their own (learning parties), excluding the two left out.
    used = alone[~alone["variable"].str.contains("not in main model")].reset_index(drop=True)
    history_alone = float(alone.loc[alone["variable"].str.startswith("buyer history"), "roc_auc_alone"].iloc[0])
    hist_rates = rates[rates["variable"] == "buyer history"].set_index("value")
    skipped_share = hist_rates.loc[["repeat, some no-shows", "repeat, mostly no-shows"], "tickets"].sum() / hist_rates["tickets"].sum()
    b_abl = t("B", "ablation_test")
    b_weather = b_abl[(b_abl["model"] == MODEL) & (b_abl["features"] == "+ sell-out (days) + weather")].iloc[0]
    b_counts = t("B", "party_counts").set_index("party")
    p8_lo = min(c8[k] for k in [TEN, RULE, MODEL, "Random forest"])
    p8_hi = max(c8[k] for k in [TEN, RULE, MODEL, "Random forest"])

    # sensitivity: setups B and C
    sens = []
    for s in ["A", "B", "C"]:
        mm = t(s, "test_metrics").set_index("model")
        pc = t(s, "party_counts")
        sens.append({
            "Setup": f"{s}: {SETUPS[s]['label']}",
            "ML ranking (AUC)": f"{mm.loc[MODEL, 'roc_auc']:.2f}",
            "Rule ranking (AUC)": f"{mm.loc[RULE, 'roc_auc']:.2f}",
            "Avg. miss per party: ML / rule / 10%": f"{mm.loc[MODEL, 'party_count_error']:.0f} / "
                                                    f"{mm.loc[RULE, 'party_count_error']:.0f} / "
                                                    f"{mm.loc[TEN, 'party_count_error']:.0f}",
            "Forecast vs real (ML)": ", ".join(f"party {int(p)}: {f:.0f} vs {a}" for p, f, a in
                                               zip(pc["party"], pc[MODEL], pc["actual_noshows"])),
        })

    # -------- charts
    img_rates_party = chart_party_rates(parties)
    img_sellout = chart_sellout(parties)
    img_forecasts = chart_forecasts(counts)
    img_door7 = chart_door(policy, 7)
    img_rates = chart_rates(rates)

    # -------- tables
    tbl_parties = table(pd.DataFrame({
        "Party": parties["party"], "Date": parties["date"], "Day": parties["weekday"],
        "Tickets": parties["tickets"].map(num), "No-shows": parties["noshows"],
        "Rate": parties["rate"].map(pct),
        "Sold out (days before)": parties["days_sold_out"].map(lambda v: f"{v:.1f}"),
        "Evening temp. 20–23h (°C)": parties["temp"].map(lambda v: f"{v:.1f}"),
        "Rain 23–01h": parties["rain"].map({1: "yes", 0: "no"}),
    }), "Data table for the two charts above. Party 8 = Halloween on a Thursday with five competing student parties.")

    tbl_metrics = table(pd.DataFrame([
        {"Approach": "Everyone shows up", "Accuracy": pct(always["accuracy"]), "Precision": "–",
         "Recall": pct(0, 0), "Riskiest 10%: hit rate / share caught": f"{pct(always['precision_top10'], 0)} / {pct(always['recall_top10'], 0)} (random)",
         "AUC": "0.50", "Avg. miss per party": num(always["party_count_error"])},
        {"Approach": "Organizer's rule: assume 10%", "Accuracy": "–", "Precision": "–", "Recall": "–",
         "Riskiest 10%: hit rate / share caught": "– (no ranking)", "AUC": "0.50",
         "Avg. miss per party": num(ten["party_count_error"])},
        {"Approach": "Ticket-type rule (no AI)", "Accuracy": pct(r["accuracy"]), "Precision": pct(r["precision"]),
         "Recall": pct(r["recall"]), "Riskiest 10%: hit rate / share caught": f"{pct(r['precision_top10'], 0)} / {pct(r['recall_top10'], 0)}",
         "AUC": f"{r['roc_auc']:.2f}", "Avg. miss per party": num(r["party_count_error"])},
        {"Approach": "Logistic regression (main ML model)", "Accuracy": pct(m["accuracy"]), "Precision": pct(m["precision"]),
         "Recall": pct(m["recall"]), "Riskiest 10%: hit rate / share caught": f"{pct(m['precision_top10'], 0)} / {pct(m['recall_top10'], 0)}",
         "AUC": f"{m['roc_auc']:.2f}", "Avg. miss per party": num(m["party_count_error"])},
        {"Approach": "Random forest (alternative ML)", "Accuracy": pct(rf["accuracy"]), "Precision": pct(rf["precision"]),
         "Recall": pct(rf["recall"]), "Riskiest 10%: hit rate / share caught": f"{pct(rf['precision_top10'], 0)} / {pct(rf['recall_top10'], 0)}",
         "AUC": f"{rf['roc_auc']:.2f}", "Avg. miss per party": num(rf["party_count_error"])},
    ]), f"Test parties 7 and 8 ({num(summ['test_tickets'])} tickets). Accuracy, precision and recall flag a ticket when its "
        f"predicted risk is above the learning-party average ({pct(summ['threshold'])}). AUC: 0.5 = coin flip, 1 = perfect ranking.")

    def confusion(col):
        flag = preds[col] >= summ["threshold"]
        y = preds["y_noshow"] == 1
        return {"Caught no-shows (true positive)": int((flag & y).sum()),
                "False alarms (false positive)": int((flag & ~y).sum()),
                "Missed no-shows (false negative)": int((~flag & y).sum()),
                "Correctly 'will show up' (true negative)": int((~flag & ~y).sum())}
    tbl_confusion = table(pd.DataFrame([
        {"Approach": "Logistic regression (ML)", **confusion(MODEL)},
        {"Approach": "Ticket-type rule (no AI)", **confusion(RULE)},
    ]), f"Confusion matrix on the test parties 7–8 ({num(summ['test_tickets'])} tickets): a ticket is flagged as a likely no-show "
        f"when its predicted risk is above the learning-party average ({pct(summ['threshold'])}).")

    tbl_counts = table(pd.DataFrame({
        "Party": counts["party"].map({7: "7 (normal test)",
                                      8: "8 (special case: Halloween, Thursday, 5 competing parties)"}), "Real no-shows": counts["actual_noshows"],
        "Organizer's 10% rule": counts[TEN].map(lambda v: f"{v:.0f}"),
        "Ticket-type rule": counts[RULE].map(lambda v: f"{v:.0f}"),
        "Logistic regression": counts[MODEL].map(lambda v: f"{v:.0f}"),
        "Random forest": counts["Random forest"].map(lambda v: f"{v:.0f}"),
    }), "Data table for the chart above.")

    tbl_alone = table(pd.DataFrame({
        "Information": alone["variable"],
        "Ranking alone (AUC)": alone["roc_auc_alone"].map(lambda v: f"{v:.2f}"),
    }), "Each piece of information tested on its own, learning parties only (each party predicted from the ones before it). "
        "Below 0.50 means the pattern flips from party to party.")

    tbl_sens = table(pd.DataFrame(sens))

    door_rows = []
    for name in ["Today: sell nothing extra",
                 "Assume 10% (organizer's rule): sell the full forecast", "Assume 10% (organizer's rule): cautious",
                 "Average rate per ticket type (non-AI): cautious",
                 "Logistic regression + days sold out: sell the full forecast",
                 "Logistic regression + days sold out: cautious"]:
        rows = policy[policy["policy"] == name].set_index("party")
        door_rows.append({"Policy": name,
                          "Party 7: door tickets (over capacity)": f"{rows.loc[7, 'door_tickets']} ({rows.loc[7, 'over_capacity']})",
                          "Party 8: door tickets (over capacity)": f"{rows.loc[8, 'door_tickets']} ({rows.loc[8, 'over_capacity']})",
                          "Extra revenue, both nights (CHF)": num(rows["extra_revenue_chf"].sum())})
    tbl_door = table(pd.DataFrame(door_rows),
                     f"Door price assumed at CHF 20 (low end of 20–25). Real no-shows: party 7 = {int(c7['actual_noshows'])}, "
                     f"party 8 = {int(c8['actual_noshows'])}. Over capacity = door tickets minus real no-shows, if positive.")

    tbl_swings = table(pd.DataFrame({
        "Party": swings["party"], "Day": swings["weekday"].str[:3],
        "Predicted": swings["predicted"].map(lambda v: f"{v:.0f}"), "Real": swings["actual"],
        "Chance-only range": [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(swings["chance_low"], swings["chance_high"])],
        "Inside?": swings["inside_chance_range"].map({True: "yes", False: "no"}),
    }), "Parties 3–6 are each predicted from the parties before them; 7–8 from parties 1–6. "
        "Chance-only range = ±2 standard deviations if every ticket were an independent coin flip with the model's probability.")

    feat_table = table(pd.DataFrame([
        {"Input": "Ticket type", "Example": "Early Bird, Regular, Restock / last tickets", "Known when": "at purchase"},
        {"Input": "Price paid (CHF)", "Example": "14.90, 18.90, 23.90", "Known when": "at purchase"},
        {"Input": "Days between purchase and party", "Example": "12 days; bought on the party day", "Known when": "at purchase"},
        {"Input": "Tickets in the same order", "Example": "1 (alone), 4 (group of four)", "Known when": "at purchase"},
        {"Input": "Buyer history", "Example": "new buyer / always came / skipped before", "Known when": "from earlier parties only"},
        {"Input": "Number of earlier parties bought for", "Example": "0–5", "Known when": "from earlier parties only"},
        {"Input": "Days the party was sold out", "Example": "5.0 days before / still selling on the day", "Known when": "18:00 on the party day"},
    ]))

    # -------- page
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Party No-Show Forecast</title>
<meta name="description" content="Machine learning project (MIT 15.561, HW4): predicting no-shows at student parties in Basel.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body>
<header class="hero"><img src="img/night-1.jpg" alt="Crowd and lights at one of the analysed parties in Basel"><span class="photo-credit">Photo: one of the analysed parties in Basel</span><div class="hero-inner">
<span class="kicker">MIT 15.561 · Fall 2026 · HW4 · AI-assisted machine learning</span>
<h1>Who <span class="glow">won't show up?</span><br>Forecasting no-shows at student parties in Basel</h1>
<p class="lede">Every party sells out, yet some ticket holders never come. Knowing how many would let the organizer sell extra
tickets at the door and plan security for the real crowd. This page shows what a machine learning model can and cannot do with
{num(len(tickets))} tickets from {parties['party'].nunique()} parties. On a normal night between {pct(rate_lo)} and {pct(rate_hi)} of tickets were never scanned (between {ns_lo} and {ns_hi} tickets a night); at the Halloween special it was {pct(rate8)}.</p>
</div></header>
<main>

<nav><a href="#problem">Problem</a><a href="#data">Data</a><a href="#model">Model</a><a href="#evaluation">Evaluation</a>
<a href="#results">Results</a><a href="#drivers">What matters</a><a href="#decision">Door tickets</a><a href="#failures">Where it fails</a>
<a href="#robustness">Robustness</a><a href="#errors">Bad input</a><a href="#limits">Limitations</a><a href="#reproduce">Reproduce</a><a href="#ai">AI use</a></nav>

<div class="tiles">
  <div class="tile"><div class="big">{pct(rate_lo)}–{pct(rate_hi)}</div><div class="small">no-shows per normal party ({ns_lo}–{ns_hi} tickets); {pct(tickets["y_noshow"].mean())} overall; party 8 (Halloween special): {pct(rate8)}</div></div>
  <div class="tile"><div class="big">{c7[MODEL]:.0f} vs {int(c7['actual_noshows'])}</div><div class="small">ML forecast vs real no-shows at party 7 (organizer's 10% rule: {c7[TEN]:.0f})</div></div>
  <div class="tile"><div class="big">{int(cautious['door_tickets'])} + {int(cautious8['door_tickets'])}</div><div class="small">cautious door tickets at parties 7 and 8: nobody over capacity, CHF {num(cautious['extra_revenue_chf'] + cautious8['extra_revenue_chf'])} extra</div></div>
  <div class="tile"><div class="big">{m['party_count_error']:.0f} vs {r['party_count_error']:.0f} vs {ten['party_count_error']:.0f}</div><div class="small">average miss per party in no-shows: ML vs ticket-type rule vs organizer's 10% rule (parties 7–8)</div></div>
</div>
</main>
<section class="band" aria-label="Party atmosphere"><img src="img/night-2.jpg" alt="Guests dancing at one of the analysed parties in Basel"><span class="photo-credit">Photo: one of the analysed parties in Basel</span>
<p>Every party sells out.<br><span>Not every ticket walks through the door.</span></p></section>
<main>

<h2 id="problem"><span class="num">1</span>The problem and why it suits machine learning</h2>
<p>An organizer runs about four student parties a year in Basel with up to 1,500 tickets each. All of them sell out. On the night,
some tickets are never scanned at the door. Today the organizer assumes "about 10% won't come" but <strong>sells nothing extra</strong>,
because turning people away or overcrowding the venue would badly damage the brand.</p>
<p>The decision (how many extra tickets to sell at the door, CHF 20–25 each, and how much security to book) does not change who shows up;
the value comes from <em>knowing</em> how many will. In the course's language this is a <strong>prediction ("umbrella") problem</strong>, not a
causal ("rain dance") problem. If we wanted to <em>reduce</em> no-shows, for example with reminder messages, that would need an A/B test instead.</p>
<p><strong>Can it be done without AI?</strong> Yes, with rules of thumb: "assume 10%" or "use last year's rate for each ticket type".
Nobody can write down exact rules for who will skip a party, but past ticket sales contain examples with known answers (scanned or not).
That makes it a supervised learning task: learn the pattern from <strong>data + answers</strong>, then predict new tickets.
The question this project tests is whether that beats the rules of thumb.</p>

<h2 id="data"><span class="num">2</span>The data</h2>
<ul>
<li><strong>Source:</strong> the organizer's own ticket export from the Eventfrog ticketing system (read-only API, pulled 10 Dec 2026),
{num(prep['raw_tickets'])} tickets from 8 parties, September 2024 to October 2026. Cancelled orders and blocked seats were already excluded.</li>
<li><strong>Answer (label):</strong> a ticket is a <strong>no-show</strong> if it was never validly scanned by door staff with the entry app.</li>
<li><strong>Removed:</strong> {excluded} guest-list and organizer-guest tickets ({", ".join(f"{k} {v}" for k, v in prep['excluded_by_type'].items())}).
These guests sometimes walk in with the organizer without a scan, so "not scanned" does not reliably mean "did not come".</li>
<li><strong>Privacy:</strong> names, emails, addresses and Eventfrog IDs were removed before analysis. The published file additionally rounds purchase
times to the hour, renumbers buyers and orders at random, and drops the check-in time. It is pseudonymized, not fully anonymous: someone with access to
the ticketing account could still try to match rows.</li>
<li><strong>Weather:</strong> from the <a href="https://open-meteo.com/en/docs/historical-weather-api">Open-Meteo historical weather API</a>
(archive-api.open-meteo.com) for Basel city centre (47.56° N, 7.59° E), local time, using its default ERA5 reanalysis (Copernicus/ECMWF), licensed CC BY 4.0.
These are modelled grid values, not station measurements. <em>Rain</em> = any precipitation between 23:00 and 01:00 (the hourly values for 00:00 and 01:00,
each covering the hour before); <em>temperature</em> = the average of the hourly values at 20:00, 21:00, 22:00 and 23:00.
Both rainy nights were light drizzle (0.1–0.3 mm) that started after midnight; reanalysis can miss or blur such small local showers.</li>
</ul>
<figure><img src="{img_rates_party}" alt="Bar chart of the no-show rate per party, ranging from {pct(parties['rate'].min())} to {pct(parties['rate'].max())}">
<figcaption>No-show rates differ a lot between nights: from {pct(rate_lo)} (party {p_lo}) to {pct(rate_hi)} (party {p_hi}) on normal nights, so one fixed assumption such as 10% is too high on some nights and too low on others. Party 8 was the first Halloween party, on a Thursday, with five competing student parties in the city.</figcaption></figure>
<figure><img src="{img_sellout}" alt="Scatter plot: parties that sold out more days before the party had lower no-show rates">
<figcaption>The organizer's explanation: once a party is sold out, people who can't go resell their ticket in university group chats, so the ticket still gets scanned.</figcaption></figure>
{tbl_parties}

<h2 id="model"><span class="num">3</span>Inputs, outputs and the model</h2>
<p><strong>Input:</strong> one sold ticket, described by seven pieces of information, all known before the doors open.
<strong>Output:</strong> the probability that nobody shows up with it. Adding up the probabilities gives the expected number of no-shows for the night.</p>
{feat_table}
<p><strong>Deliberately left out:</strong> check-in time (it only exists for guests who came, so it would give away the answer); the buyer's gender and the weather (see <a href="#drivers">What matters</a>).</p>
<h3>Model choice: logistic regression, compared with a random forest</h3>
<p>The <strong>logistic regression</strong> works like a scorecard: each input adds or subtracts a fixed amount of risk, and the total becomes a probability.
It is easy to explain and stays steady with little data. Strong shrinkage keeps its weights small unless the data clearly supports them.</p>
<p>The <strong>random forest</strong> (500 decision trees asking yes/no questions) can find combinations such as "Early Bird and big group and bought months ahead",
but it needs many more examples to tell real patterns from coincidences. With only {num(summ['train_tickets'])} learning tickets and weak signals it did worse on every measure
(AUC {rf['roc_auc']:.2f} vs {m['roc_auc']:.2f}). With only six learning parties it also used the sell-out timing to tell parties apart instead of learning a trend.</p>

<h2 id="evaluation"><span class="num">4</span>How it was evaluated</h2>
<ul>
<li><strong>Split by party, in time order:</strong> learn from parties 1–6 ({num(summ['train_tickets'])} tickets), test on parties 7–8 ({num(summ['test_tickets'])} tickets).
Never a random split of tickets: friends in one order tend to come or skip together, and the real use is predicting a future night.</li>
<li><strong>Development check inside the learning parties:</strong> party 3 predicted from 1–2, party 4 from 1–3, party 5 from 1–4, party 6 from 1–5. Model choices were meant to be made here.</li>
<li><strong>Measures:</strong> accuracy is misleading when only about 1 ticket in 12 is a no-show, so the page also reports the ranking quality (AUC), the hit rate among the riskiest 10% of tickets, and the error in the predicted number of no-shows per party, which is what the door decision uses.</li>
</ul>
<div class="box">
<h3>How clean is this test? Three honest caveats</h3>
<ol>
<li><strong>The test parties were looked at several times during development.</strong> Results on parties 7 and 8 were seen while features, ticket exclusions and setups were still being changed. They are therefore not a fully untouched hold-out, and the numbers are probably somewhat optimistic.</li>
<li><strong>"Days sold out" was added after seeing the party 7 error.</strong> The model over-predicted party 7, and the organizer explained that early sell-outs lead to ticket resales. Party 7 is therefore <em>not a clean test</em> of that feature. On the learning parties alone it was the best version of the logistic regression, but the next party will be the first real test.</li>
<li><strong>On the learning parties alone, the simple rule was not beaten.</strong> Using a selection rule written down before the test parties were opened, but applied only afterwards (best calibration first), the ticket-type rule scored {rule_dev['brier']:.4f} and the best logistic regression {lr_dev['brier']:.4f} (lower is better). The ML advantage shows up on parties 7–8 only, and two test parties are a small sample.</li>
</ol>
</div>

<h2 id="results"><span class="num">5</span>Results on the test parties</h2>
<figure><img src="{img_forecasts}" alt="Grouped bar chart of predicted and real no-shows for parties 7 and 8">
<figcaption>Party 7: real {int(c7['actual_noshows'])}; the ML model predicted {c7[MODEL]:.0f}, the 10% rule {c7[TEN]:.0f}. Party 8: real {int(c8['actual_noshows'])}; the methods predicted {p8_lo:.0f}–{p8_hi:.0f}.</figcaption></figure>
{tbl_counts}
{tbl_metrics}
<h3>Confusion matrix: who was flagged, who was missed</h3>
{tbl_confusion}
<ul>
<li><strong>Does ML beat the non-AI approach?</strong> Modestly. The ML model misses the number of no-shows by {m['party_count_error']:.0f} per party on average, against {r['party_count_error']:.0f} for the ticket-type rule and {ten['party_count_error']:.0f} for the 10% rule. Among the riskiest 10% of tickets, {pct(m['precision_top10'], 0)} were real no-shows, against {pct(r['precision_top10'], 0)} for the rule and {pct(always['precision_top10'], 0)} for a random pick. That the gain is modest fits the lesson from the Fragile Families study in the course: complex models may not outperform simple models when the signal is weak.</li>
<li><strong>Party by party</strong>, the ranking quality is lower than the combined number: AUC {per_party_auc[7][0]:.2f} on party 7 and {per_party_auc[8][0]:.2f} on party 8 (rule: {per_party_auc[7][1]:.2f} and {per_party_auc[8][1]:.2f}). Pooling a quiet and a busy party flatters every method.</li>
<li><strong>The accuracy trap:</strong> "everyone shows up" is {pct(always['accuracy'])} accurate and catches no no-show at all. The ML model's accuracy ({pct(m['accuracy'])}) is lower on purpose: it deliberately flags risky tickets, so it raises some false alarms; for a rare outcome like a no-show, recall and AUC are the right measures, not accuracy.</li>
<li><strong>Still far off on single nights:</strong> party 7 was over-predicted by {c7[MODEL] - c7['actual_noshows']:.0f} and party 8 under-predicted by {c8['actual_noshows'] - c8[MODEL]:.0f}.</li>
</ul>

<h2 id="drivers"><span class="num">6</span>What matters, and what about weather and gender?</h2>
<figure><img src="{img_rates}" alt="Two bar charts: no-show rate by ticket type and by buyer history">
<figcaption>Cheap tickets bought early are skipped more often than expensive last-minute tickets; buyers who skipped before skip again.</figcaption></figure>
{tbl_alone}
<p><strong>The most useful inputs on their own:</strong> {used.loc[0, 'variable']} ({used.loc[0, 'roc_auc_alone']:.2f}), {used.loc[1, 'variable']} ({used.loc[1, 'roc_auc_alone']:.2f})
and {used.loc[2, 'variable']} ({used.loc[2, 'roc_auc_alone']:.2f}). Price and ticket type both say <em>when in the sales cycle</em> the ticket was bought: someone paying the last-phase price days before has decided to go;
a cheap Early Bird bought two months ahead is easy to skip. Everything else is close to a coin flip on its own.
<strong>Buyer history</strong> is a special case: buyers who skipped earlier parties skip again far more often (see the chart), but only {pct(skipped_share)} of learning tickets have such a history,
so on its own it barely moves the overall ranking ({history_alone:.2f}). It matters for few tickets, and it grows with every party.</p>
<p><strong>Sell-out timing</strong> varies by night, not by ticket. Across parties 1–7 the correlation between days sold out and the no-show rate is {corr_sell:.2f} (on the learning parties 1–6 alone it is weaker, {corr_sell_16:.2f}, because test party 7 is the most extreme point);
among the five parties at the same venue it is {corr_sell_venue:.2f}, so it is not just a venue effect.</p>
<p><strong>Weather</strong> was tested and left out. Warmer nights had fewer no-shows (correlation {corr_temp:.2f} across parties 1–7), but there are only seven nights to learn from,
and warm nights are also semester-start nights. Inside the model it helped on parties 7–8 (average miss {weather_row['party_count_error']:.0f} instead of {m['party_count_error']:.0f}),
but in setup B (learn from parties 1–5) the same model predicted only {b_weather['predicted_party_6']:.0f} no-shows for party 6, which really had {int(b_counts.loc[6, 'actual_noshows'])}. With seven nights it cannot be trusted yet.</p>
<p><strong>Gender</strong> was tested and left out. Within each ticket type, men's tickets were no-shows more often (Regular: {pct(gr.loc[('Regular', 'male')])} vs {pct(gr.loc[('Regular', 'female')])} for women).
But it did not improve the test results, it is only guessed from the buyer's first name, it describes the buyer rather than the guest, and it made the model unfair:
with gender the model caught {pct(rec_w_g[0], 0)} of women's no-shows but {pct(rec_w_g[1], 0)} of men's; without it, {pct(rec_wo_g[0], 0)} and {pct(rec_wo_g[1], 0)}.</p>

<h2 id="decision"><span class="num">7</span>From forecast to decision: how many door tickets?</h2>
<p>Selling the full forecast would have been risky: at party 7 the ML forecast was {int(full7['door_tickets'])}, but only {int(full7['actual_noshows'])} people did not come,
so <strong>{int(full7['over_capacity'])} people would have been over capacity</strong> (with the 10% rule: {int(ten_full7['over_capacity'])}).
The door number therefore has to be <strong>cautious</strong>. Each method gets a safety factor learned on the learning parties only: the lowest ratio of real to predicted no-shows seen there
(ML model {sf['Logistic regression + days sold out']:.2f}, ticket-type rule {sf['Average rate per ticket type (non-AI)']:.2f}, 10% rule {sf["Assume 10% (organizer's rule)"]:.2f}).</p>
<figure><img src="{img_door7}" alt="Bar chart of door tickets per policy at party 7 against the real number of no-shows">
<figcaption>Only the cautious ML policy stays below the real number of no-shows at party 7. The safety factor comes from four learning parties, so it is a careful starting point, not a guarantee.</figcaption></figure>
{tbl_door}
<p>With the cautious ML policy, the organizer would have sold {int(cautious['door_tickets'])} extra tickets at party 7 and {int(cautious8['door_tickets'])} at party 8 with nobody over capacity.
The cautious versions of the rules would have put {int(ten_c7['over_capacity'])} (10% rule) and {int(rule_c7['over_capacity'])} (ticket-type rule) people over capacity at party 7.</p>

<h2 id="failures"><span class="num">8</span>Where it still fails</h2>
<p><strong>Single no-shows that look like everyone else (irreducible error).</strong> At the above-average cut-off the model missed {int(missed.loc['tickets', 'missed no-shows'])} of the
{int(missed.loc['tickets', 'missed no-shows'] + missed.loc['tickets', 'caught no-shows'])} test no-shows.
{pct(missed.loc['share_regular_or_restock', 'missed no-shows'], 0)} of them held Regular or last-phase tickets and {pct(missed.loc['share_new_buyer', 'missed no-shows'], 0)} were new buyers:
they look exactly like a typical guest. A cold or a last-minute change of plans is not in any column; that part of no-shows cannot be predicted from ticket data. In the language of lecture 21 this is <em>irreducible error</em>: more data of the same kind will not remove it.</p>
<p><strong>Whole nights (learning error).</strong> If every ticket were an independent coin flip, chance alone would explain the miss at only {n_parties_inside} of the {len(swings)} parties below.
Something about the night itself moves everyone at once: competing events (party 8), the semester calendar, hype, the weather, and groups of friends deciding together.
With only six learning nights the model cannot yet learn how nights differ, which is <em>learning error</em> in the sense of lecture 21: unlike irreducible error, it should shrink as more parties are recorded
(and as night-level information such as the sell-out timing is added). Part of it may stay irreducible if the cause, such as a competing event, is not in the data.</p>
{tbl_swings}

<h2 id="robustness"><span class="num">9</span>Robustness checks</h2>
<p>The same pipeline was rerun with party 8 left out (learn from 1–5, test on 6–7) and with the two parties at a different venue left out (learn from 1, 2, 3, 5, test on 7–8).
The ML model stays modestly ahead of both rules; neither change improved the main result, so the main setup keeps all learning parties.</p>
{tbl_sens}

<h2 id="errors"><span class="num">10</span>How the code handles bad or unexpected input</h2>
<ul>
<li>Missing required column, empty file, or no valid rows left: stops with a clear error naming the problem.</li>
<li>Unknown ticket type: kept and scored like an average ticket, with a warning.</li>
<li>Missing, non-numeric, negative or absurd price: replaced by a typical price, with a warning.</li>
<li>Ticket bought after the party night, or an unreadable date: removed, with a warning (a purchase just after midnight during the party is valid).</li>
<li>Guest-list and organizer-guest tickets: removed, with a warning.</li>
<li>Leakage guards: the check-in time can never be a model input, history features only use earlier parties, and sell-out timing only uses sales before 18:00 on the party day.</li>
</ul>
<p>{tests_count} automated test cases (pytest) check these cases and the privacy rules for publishing.</p>

<h2 id="limits"><span class="num">11</span>Limitations</h2>
<ul>
<li>Only eight parties: night-level effects (competition, season, weather, hype) cannot be learned yet. Each new party adds one example.</li>
<li>Weather is modelled reanalysis data, not station measurements; both rainy nights were light drizzle (0.1–0.3 mm) after midnight, which reanalysis can miss or blur.</li>
<li>The test parties were reused during development, and the sell-out feature was added after seeing party 7 (see the caveats above).</li>
<li>"Not scanned" is an imperfect label: a guest let in without a scan counts as a no-show.</li>
<li>Buyer history and gender describe the person who bought the ticket, not necessarily the guest who used it.</li>
<li>The cautious door rule rests on four learning parties; it should be re-estimated after every party.</li>
<li>Prediction is not causation: the model says which tickets are likely to be skipped, not why, or what would change it.</li>
<li>Will it keep working, and will it work somewhere else? It was learned from one organizer's sold-out student parties in Basel. It should only be used for similar parties, and it should be re-estimated after each new party.</li>
</ul>

<h2 id="reproduce"><span class="num">12</span>Reproduce the results</h2>
<p>Code, the pseudonymized data and step-by-step instructions are on GitHub: <a href="{REPO_URL}">{REPO_URL}</a>.
One command, <code>python run_all.py</code>, rebuilds every number, chart and this page.</p>

<h2 id="ai"><span class="num">13</span>AI use</h2>
<ul>
<li><strong>Claude Code</strong> (MIT Claude Enterprise, Claude Opus 5.5), the main coding agent: planned the pipeline, profiled the data,
wrote and tested the code, ran the evaluations and built this page.</li>
<li><strong>Claude</strong> (personal account), a separate chat for the organizer's event business with read-only access to the Eventfrog API:
exported the ticket data, pseudonymized it (removed names, emails, addresses and Eventfrog IDs, numbered the buyers) and added the weather columns from Open-Meteo.</li>
<li><strong>Claude</strong> (personal account), a separate planning chat: explained the assignment and course concepts (ML vs AI, prediction vs causation),
helped choose the problem, did quick checks of the data file, suggested what to check (leakage, door sales after midnight, gender, guest tickets, splitting by party),
reviewed the agent's results and this page, and suggested prompts. It did not write the code or the reflection.</li>
<li><strong>The student's own decisions:</strong> the problem and the data, excluding guest tickets, dropping gender, keeping party 8 as a separate special case,
the sell-out / resale idea, testing alternative splits as robustness checks and keeping the original setup, and the cautious door rule.</li>
</ul>
<p>The prompts are in the appendix of the reflection report.</p>

<footer>Data: organizer's ticket export (pseudonymized). Weather: Open-Meteo, ERA5 by Copernicus/ECMWF (CC BY 4.0).
Photos: real pictures from the organizer's student parties in Basel that are analysed on this page. Generated by <code>src/build_site.py</code>.</footer>
</main></body></html>
"""
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(f"Wrote {DOCS / 'index.html'}")


if __name__ == "__main__":
    build()
