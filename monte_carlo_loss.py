"""
Monte Carlo Loss Distribution Simulator
FRM Part I — Operational Risk (Book 4, Chapter 7)

Models aggregate annual loss using:
  - Poisson distribution  → Loss Frequency (# of events/year)
  - Lognormal distribution → Loss Severity (size of each loss)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from scipy import stats
from scipy.special import factorial
import warnings
warnings.filterwarnings('ignore')
from reportlab.platypus import SimpleDocTemplate, Preformatted
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

import io
import sys

# ── Colour palette ────────────────────────────────────────────────────────────
DARK_BLUE  = "#1F3864"
MID_BLUE   = "#2E75B6"
LIGHT_BLUE = "#D6E4F0"
ORANGE     = "#C9501A"
GREEN      = "#217346"
GREY       = "#AAAAAA"


# ═════════════════════════════════════════════════════════════════════════════
# 1.  PARAMETER SETUP & LOGNORMAL CONVERSION
# ═════════════════════════════════════════════════════════════════════════════

def lognormal_params(mean_loss: float, std_loss: float) -> tuple[float, float]:
    """
    Convert (mean, std) of the loss size into the underlying
    Normal parameters (mu, sigma) of the lognormal distribution.

    Formulas (GARP Book 4, Chapter 7):
        w   = (std / mean)^2
        mu  = ln(mean / sqrt(1 + w))
        sigma^2 = ln(1 + w)
    """
    w       = (std_loss / mean_loss) ** 2
    mu      = np.log(mean_loss / np.sqrt(1 + w))
    sigma   = np.sqrt(np.log(1 + w))
    return mu, sigma


# ═════════════════════════════════════════════════════════════════════════════
# 2.  SINGLE TRIAL — one simulated year
# ═════════════════════════════════════════════════════════════════════════════

def simulate_one_year(lam: float, mu: float, sigma: float,
                      rng: np.random.Generator) -> tuple[int, float]:
    """
    Step 1: Sample n ~ Poisson(lambda)   → number of loss events
    Step 2: Sample n losses ~ Lognormal  → individual loss sizes
    Step 3: Sum losses                   → aggregate loss for the year

    Returns (n_events, total_loss)
    """
    # Step 1 — Frequency
    n_events = rng.poisson(lam)

    # Step 2 & 3 — Severity + Aggregation
    if n_events == 0:
        total_loss = 0.0
    else:
        log_losses  = rng.normal(mu, sigma, size=n_events)   # N(mu, sigma^2)
        losses      = np.exp(log_losses)                      # back to loss space
        total_loss  = losses.sum()

    return n_events, total_loss


# ═════════════════════════════════════════════════════════════════════════════
# 3.  FULL SIMULATION
# ═════════════════════════════════════════════════════════════════════════════

def run_simulation(lam: float, mean_loss: float, std_loss: float,
                   n_trials: int = 100_000,
                   seed: int = 42) -> dict:
    """
    Run n_trials Monte Carlo years and return a results dictionary.
    """
    mu, sigma = lognormal_params(mean_loss, std_loss)
    rng       = np.random.default_rng(seed)

    total_losses = np.zeros(n_trials)
    n_events_arr = np.zeros(n_trials, dtype=int)

    for i in range(n_trials):
        n, loss = simulate_one_year(lam, mu, sigma, rng)
        total_losses[i] = loss
        n_events_arr[i] = n

    # ── Key metrics ─────────────────────────────────────────────────────────
    EL         = np.mean(total_losses)                    # Expected Loss
    std_loss_p = np.std(total_losses)                     # Std dev of portfolio loss

    var_95  = np.percentile(total_losses, 95)
    var_99  = np.percentile(total_losses, 99)
    var_999 = np.percentile(total_losses, 99.9)

    # Expected Shortfall (average of losses beyond VaR)
    es_95  = total_losses[total_losses > var_95 ].mean()
    es_99  = total_losses[total_losses > var_99 ].mean()
    es_999 = total_losses[total_losses > var_999].mean()

    # Capital = VaR - EL  (unexpected loss)
    cap_95  = max(var_95  - EL, 0)
    cap_99  = max(var_99  - EL, 0)
    cap_999 = max(var_999 - EL, 0)

    # Theoretical EL (analytical)
    EL_analytical = lam * mean_loss

    return {
        "lam"          : lam,
        "mean_loss"    : mean_loss,
        "std_loss"     : std_loss,
        "mu"           : mu,
        "sigma"        : sigma,
        "n_trials"     : n_trials,
        "total_losses" : total_losses,
        "n_events_arr" : n_events_arr,
        "EL"           : EL,
        "EL_analytical": EL_analytical,
        "std_loss_p"   : std_loss_p,
        "var_95"       : var_95,
        "var_99"       : var_99,
        "var_999"      : var_999,
        "es_95"        : es_95,
        "es_99"        : es_99,
        "es_999"       : es_999,
        "cap_95"       : cap_95,
        "cap_99"       : cap_99,
        "cap_999"      : cap_999,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 4.  VISUALISATION  (5-panel dashboard)
# ═════════════════════════════════════════════════════════════════════════════

def plot_results(res: dict, save_path: str = None):
    total_losses = res["total_losses"]
    n_events_arr = res["n_events_arr"]
    lam          = res["lam"]
    mean_loss    = res["mean_loss"]
    std_loss     = res["std_loss"]
    mu           = res["mu"]
    sigma        = res["sigma"]
    n_trials     = res["n_trials"]

    fig = plt.figure(figsize=(18, 13), facecolor="white")
    fig.suptitle(
        "Monte Carlo Loss Distribution Simulator\n"
        f"λ = {lam}  |  Severity mean = {mean_loss:,.0f}  |  "
        f"Severity std = {std_loss:,.0f}  |  Trials = {n_trials:,}",
        fontsize=15, fontweight="bold", color=DARK_BLUE, y=0.98
    )

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.42, wspace=0.35,
                           left=0.06, right=0.97,
                           top=0.91, bottom=0.07)

    fmt_m = FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6
                          else f"{x/1e3:.0f}k" if x >= 1e3 else f"{x:.0f}")

    # ── Panel 1: Loss Frequency PMF ──────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    max_n   = max(20, int(np.percentile(n_events_arr, 99.5)) + 1)
    n_vals  = np.arange(0, max_n + 1)
    poisson_pmf = stats.poisson.pmf(n_vals, lam)
    sim_freq    = np.bincount(n_events_arr, minlength=max_n+1) / n_trials

    ax1.bar(n_vals - 0.2, poisson_pmf[:max_n+1], width=0.38,
            color=MID_BLUE, alpha=0.85, label="Theoretical Poisson")
    ax1.bar(n_vals + 0.2, sim_freq[:max_n+1], width=0.38,
            color=ORANGE, alpha=0.75, label="Simulated")
    ax1.set_title("① Loss Frequency Distribution", fontweight="bold",
                  color=DARK_BLUE, fontsize=11)
    ax1.set_xlabel("# Loss Events per Year")
    ax1.set_ylabel("Probability")
    ax1.legend(fontsize=8)
    ax1.set_xlim(-0.7, min(max_n, 15) + 0.7)
    ax1.spines[['top','right']].set_visible(False)
    ax1.text(0.97, 0.97, f"λ = {lam}", transform=ax1.transAxes,
             ha='right', va='top', fontsize=10, color=MID_BLUE,
             fontweight='bold')

    # ── Panel 2: Loss Severity PDF ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    x_sev = np.linspace(0.01, mean_loss * 6, 500)
    pdf_sev = stats.lognorm.pdf(x_sev, s=sigma, scale=np.exp(mu))
    ax2.plot(x_sev, pdf_sev, color=MID_BLUE, lw=2.5, label="Lognormal PDF")
    ax2.axvline(mean_loss, color=ORANGE, lw=1.8, ls='--',
                label=f"Mean = {mean_loss:,.0f}")
    median_sev = np.exp(mu)
    ax2.axvline(median_sev, color=GREEN, lw=1.8, ls=':',
                label=f"Median = {median_sev:,.0f}")
    ax2.fill_between(x_sev, pdf_sev, alpha=0.12, color=MID_BLUE)
    ax2.set_title("② Individual Loss Severity (Lognormal)", fontweight="bold",
                  color=DARK_BLUE, fontsize=11)
    ax2.set_xlabel("Loss Size (USD)")
    ax2.set_ylabel("Probability Density")
    ax2.xaxis.set_major_formatter(fmt_m)
    ax2.legend(fontsize=8)
    ax2.spines[['top','right']].set_visible(False)
    ax2.text(0.97, 0.97, f"μ={mu:.3f}\nσ={sigma:.3f}",
             transform=ax2.transAxes, ha='right', va='top',
             fontsize=9, color=MID_BLUE)

    # ── Panel 3: Aggregate Loss Distribution ────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    clip = np.percentile(total_losses, 99.5)
    plot_losses = total_losses[total_losses <= clip]
    n_bins = min(120, max(60, n_trials // 500))
    ax3.hist(plot_losses, bins=n_bins, density=True,
             color=MID_BLUE, alpha=0.75, edgecolor='white', lw=0.3)

    for pct, val, col, lbl in [
        (95,  res["var_95"],  GREEN,  f"VaR 95% = {res['var_95']:,.0f}"),
        (99,  res["var_99"],  ORANGE, f"VaR 99% = {res['var_99']:,.0f}"),
        (99.9,res["var_999"], "red",  f"VaR 99.9% = {res['var_999']:,.0f}"),
    ]:
        if val <= clip:
            ax3.axvline(val, color=col, lw=2, ls='--', label=lbl)

    ax3.axvline(res["EL"], color=DARK_BLUE, lw=2, ls='-',
                label=f"EL = {res['EL']:,.0f}")
    ax3.set_title("③ Aggregate Annual Loss Distribution", fontweight="bold",
                  color=DARK_BLUE, fontsize=11)
    ax3.set_xlabel("Total Annual Loss (USD)")
    ax3.set_ylabel("Probability Density")
    ax3.xaxis.set_major_formatter(fmt_m)
    ax3.legend(fontsize=7.5, loc='upper right')
    ax3.spines[['top','right']].set_visible(False)

    # ── Panel 4: CDF + VaR markers ──────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0:2])
    sorted_losses = np.sort(total_losses)
    cdf_y = np.arange(1, n_trials + 1) / n_trials
    ax4.plot(sorted_losses, cdf_y, color=MID_BLUE, lw=2, label="Empirical CDF")

    for val, pct, col in [
        (res["var_95"],  95,   GREEN),
        (res["var_99"],  99,   ORANGE),
        (res["var_999"], 99.9, "red"),
    ]:
        ax4.annotate("", xy=(val, pct/100),
                     xytext=(val, 0.02),
                     arrowprops=dict(arrowstyle='->', color=col, lw=1.5))
        ax4.plot([0, val], [pct/100, pct/100], color=col, lw=1, ls=':')
        ax4.plot(val, pct/100, 'o', color=col, ms=7,
                 label=f"{pct}% VaR = {val:,.0f}")

    ax4.set_title("④ Cumulative Loss Distribution (CDF) & VaR Levels",
                  fontweight="bold", color=DARK_BLUE, fontsize=11)
    ax4.set_xlabel("Total Annual Loss (USD)")
    ax4.set_ylabel("Cumulative Probability")
    ax4.xaxis.set_major_formatter(fmt_m)
    ax4.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax4.set_xlim(left=0)
    ax4.set_ylim(0, 1.02)
    ax4.legend(fontsize=8.5, loc='lower right')
    ax4.spines[['top','right']].set_visible(False)

    # ── Panel 5: Risk Summary Table ──────────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')

    rows = [
        ["Parameter",             "Value"],
        ["Avg Loss Frequency (λ)", f"{lam}"],
        ["Severity Mean",          f"{mean_loss:,.0f}"],
        ["Severity Std Dev",       f"{std_loss:,.0f}"],
        ["Lognormal μ",            f"{mu:.4f}"],
        ["Lognormal σ",            f"{sigma:.4f}"],
        ["",                       ""],
        ["Simulation Metric",      "Value"],
        ["Trials",                 f"{n_trials:,}"],
        ["Expected Loss (EL)",     f"{res['EL']:,.0f}"],
        ["EL Analytical (λ·m)",    f"{res['EL_analytical']:,.0f}"],
        ["Std Dev (Portfolio)",    f"{res['std_loss_p']:,.0f}"],
        ["",                       ""],
        ["Risk Metric",            "Value"],
        ["VaR 95%",                f"{res['var_95']:,.0f}"],
        ["VaR 99%",                f"{res['var_99']:,.0f}"],
        ["VaR 99.9%",              f"{res['var_999']:,.0f}"],
        ["ES 95%",                 f"{res['es_95']:,.0f}"],
        ["ES 99%",                 f"{res['es_99']:,.0f}"],
        ["ES 99.9%",               f"{res['es_999']:,.0f}"],
        ["Capital (99%)",          f"{res['cap_99']:,.0f}"],
        ["Capital (99.9%)",        f"{res['cap_999']:,.0f}"],
    ]

    tbl = ax5.table(
        cellText=rows,
        cellLoc='left',
        loc='center',
        bbox=[0.0, 0.0, 1.0, 1.0]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(LIGHT_BLUE)
        cell.set_linewidth(0.5)
        text = rows[r][c] if r < len(rows) else ""
        if c == 0 and text in ("Parameter", "Simulation Metric", "Risk Metric"):
            cell.set_facecolor(DARK_BLUE)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif text == "":
            cell.set_facecolor("#F5F5F5")
        elif r % 2 == 0:
            cell.set_facecolor(LIGHT_BLUE)
        else:
            cell.set_facecolor("white")

    ax5.set_title("⑤ Risk Summary", fontweight="bold",
                  color=DARK_BLUE, fontsize=11)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='white')
        print(f"  Chart saved → {save_path}")
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# 5.  CONSOLE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def print_report(res: dict):
    sep  = "─" * 58
    sep2 = "═" * 58

    print(f"\n{sep2}")
    print("   MONTE CARLO LOSS DISTRIBUTION — RESULTS REPORT")
    print(sep2)

    print(f"\n{'INPUTS':}")
    print(sep)
    print(f"  Average Loss Frequency (λ)   : {res['lam']}")
    print(f"  Severity Mean                : {res['mean_loss']:>12,.2f}")
    print(f"  Severity Std Dev             : {res['std_loss']:>12,.2f}")
    print(f"  Lognormal μ (underlying)     : {res['mu']:>12.4f}")
    print(f"  Lognormal σ (underlying)     : {res['sigma']:>12.4f}")
    print(f"  Simulation Trials            : {res['n_trials']:>12,}")

    print(f"\n{'EXPECTED LOSS':}")
    print(sep)
    print(f"  Simulated EL                 : {res['EL']:>12,.2f}")
    print(f"  Analytical EL (λ × mean)     : {res['EL_analytical']:>12,.2f}")
    print(f"  Portfolio Std Dev            : {res['std_loss_p']:>12,.2f}")

    print(f"\n{'VALUE AT RISK (VaR)':}")
    print(sep)
    print(f"  VaR  95.0%                   : {res['var_95']:>12,.2f}")
    print(f"  VaR  99.0%                   : {res['var_99']:>12,.2f}")
    print(f"  VaR  99.9%                   : {res['var_999']:>12,.2f}")

    print(f"\n{'EXPECTED SHORTFALL (ES / CVaR)':}")
    print(sep)
    print(f"  ES   95.0%                   : {res['es_95']:>12,.2f}")
    print(f"  ES   99.0%                   : {res['es_99']:>12,.2f}")
    print(f"  ES   99.9%                   : {res['es_999']:>12,.2f}")

    print(f"\n{'REQUIRED CAPITAL  (VaR − EL)':}")
    print(sep)
    print(f"  Capital at 95.0%             : {res['cap_95']:>12,.2f}")
    print(f"  Capital at 99.0%             : {res['cap_99']:>12,.2f}")
    print(f"  Capital at 99.9%             : {res['cap_999']:>12,.2f}")

    print(f"\n{sep2}\n")


# ═════════════════════════════════════════════════════════════════════════════
# 6.  STEP-BY-STEP WALKTHROUGH  (pedagogical trace of 5 trials)
# ═════════════════════════════════════════════════════════════════════════════

def walkthrough(lam: float, mean_loss: float, std_loss: float,
                n_demo: int = 5, seed: int = 99):
    mu, sigma = lognormal_params(mean_loss, std_loss)
    rng       = np.random.default_rng(seed)
    sep       = "─" * 65

    print(f"\n{'═'*65}")
    print("  STEP-BY-STEP WALKTHROUGH  (first 5 simulated years)")
    print(f"{'═'*65}")
    print(f"  λ = {lam}  |  Severity mean = {mean_loss:,.0f}"
          f"  |  std = {std_loss:,.0f}")
    print(f"  Lognormal params → μ = {mu:.4f},  σ = {sigma:.4f}")
    print(sep)

    for trial in range(1, n_demo + 1):
        n_events = rng.poisson(lam)
        print(f"\n  Trial {trial}:")
        print(f"    Step 1 │ Sampled frequency  : n = {n_events} loss events")

        if n_events == 0:
            print(f"    Step 2 │ No losses to sample.")
            print(f"    Step 3 │ Total annual loss   : 0.00")
        else:
            log_x  = rng.normal(mu, sigma, size=n_events)
            losses = np.exp(log_x)
            print(f"    Step 2 │ Sampled {n_events} log-normal severity values:")
            for j, (x, l) in enumerate(zip(log_x, losses), 1):
                print(f"           │   Loss {j}: e^({x:.4f}) = {l:>12,.2f}")
            total = losses.sum()
            print(f"    Step 3 │ Total annual loss   : {total:>12,.2f}")

    print(f"\n{sep}")
    print("  (Repeat 100,000+ times to build the full loss distribution)")
    print(f"{'═'*65}\n")


# ═════════════════════════════════════════════════════════════════════════════
# 7.  SENSITIVITY ANALYSIS  — vary λ and mean_loss
# ═════════════════════════════════════════════════════════════════════════════

def sensitivity_analysis(base_lam, base_mean, base_std,
                         n_trials=50_000, save_path=None):
    """
    Show how VaR 99% and EL change as λ and mean_loss vary.
    """
    lam_range  = np.linspace(max(0.5, base_lam*0.25), base_lam*3, 15)
    mean_range = np.linspace(base_mean*0.25, base_mean*3, 15)

    # Vary lambda
    var99_lam, el_lam = [], []
    for l in lam_range:
        r = run_simulation(l, base_mean, base_std, n_trials=n_trials)
        var99_lam.append(r["var_99"])
        el_lam.append(r["EL"])

    # Vary mean loss
    var99_mean, el_mean = [], []
    for m in mean_range:
        r = run_simulation(base_lam, m, m*0.5, n_trials=n_trials)
        var99_mean.append(r["var_99"])
        el_mean.append(r["EL"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor='white')
    fig.suptitle("Sensitivity Analysis: VaR 99% & Expected Loss",
                 fontsize=13, fontweight='bold', color=DARK_BLUE)

    for ax, x_vals, var99, el, xlabel, base_val in [
        (axes[0], lam_range,  var99_lam,  el_lam,
         "Loss Frequency  λ", base_lam),
        (axes[1], mean_range, var99_mean, el_mean,
         "Mean Severity (USD)", base_mean),
    ]:
        ax.plot(x_vals, var99, color=ORANGE,   lw=2.5, marker='o', ms=5,
                label="VaR 99%")
        ax.plot(x_vals, el,    color=MID_BLUE, lw=2.5, marker='s', ms=5,
                label="Expected Loss (EL)")
        ax.fill_between(x_vals, el, var99, alpha=0.12, color=ORANGE,
                        label="Capital Buffer")
        ax.axvline(base_val, color=GREY, lw=1.5, ls='--', label="Base case")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("USD", fontsize=10)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6
                          else f"{x/1e3:.0f}k"))
        ax.legend(fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        ax.set_title(f"Impact of varying {xlabel.split('(')[0].strip()}",
                     fontweight='bold', color=DARK_BLUE)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  Sensitivity chart saved → {save_path}")
    plt.close(fig)

def save_output_to_pdf(text, filename="/Users/teekay/Desktop/FRM/Projects/Operational Loss Distribution/files/output.pdf"):
    doc = SimpleDocTemplate(filename)
    styles = getSampleStyleSheet()

    # Create a custom style with Courier font
    courier_style = ParagraphStyle(
        name="CourierStyle",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=10,
    )

    pre = Preformatted(text, courier_style)
    doc.build([pre])
   
# ═════════════════════════════════════════════════════════════════════════════
# 8.  MAIN — run with GARP curriculum example + a practical banking example
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    buffer = io.StringIO()
    sys.stdout = buffer 
    print("\n" + "═"*58)
    print("  FRM MONTE CARLO LOSS DISTRIBUTION SIMULATOR")
    print("═"*58)

    # ── Example 1: GARP textbook numbers (Book 4 Ch 7) ──────────────────────
    print("\n[Example 1]  GARP Curriculum Example")
    print("  λ = 4  |  Severity mean = 80  |  Severity std = 40  (USD M)")
    walkthrough(lam=4, mean_loss=80, std_loss=40)
    res1 = run_simulation(lam=4, mean_loss=80, std_loss=40, n_trials=100_000)
    print_report(res1)
    plot_results(res1, save_path="/Users/teekay/Desktop/FRM/Projects/Operational Loss Distribution/files/mc_loss1.png")

    # ── Example 2: Practical banking scenario ───────────────────────────────
    print("\n[Example 2]  Practical Banking Scenario")
    print("  λ = 6  |  Severity mean = 1,500,000  |  Std = 800,000  (USD)")
    res2 = run_simulation(lam=6, mean_loss=1_500_000, std_loss=800_000,
                          n_trials=100_000)
    print_report(res2)
    plot_results(res2, save_path="/Users/teekay/Desktop/FRM/Projects/Operational Loss Distribution/files/mc_loss2.png")

    # ── Sensitivity Analysis ─────────────────────────────────────────────────
    print("\n[Sensitivity Analysis] Varying λ and mean severity...")
    sensitivity_analysis(
        base_lam=6, base_mean=1_500_000, base_std=800_000,
        n_trials=30_000,
        save_path="/Users/teekay/Desktop/FRM/Projects/Operational Loss Distribution/files/mc_sensitivity1.png"
    )

    sys.stdout = sys.__stdout__  # restore output
    text_output = buffer.getvalue()

    save_output_to_pdf(text_output)
    print("\nAll outputs saved. Done!\n")

   