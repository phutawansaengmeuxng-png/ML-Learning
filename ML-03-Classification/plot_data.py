# ML-03-Classification
"""Plot exploratory summaries of hourly household electricity usage."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import BASE_DIR, load_hourly

PLOT_DIR = BASE_DIR / "result_plot"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    hourly = load_hourly()
    power = hourly["Global_active_power"].dropna()
    fig, ax = plt.subplots(figsize=(12, 4))
    daily = power.resample("D").mean()
    ax.plot(daily.index, daily.values, linewidth=0.8)
    ax.set(title="Daily mean active power", xlabel="Date", ylabel="kW")
    save(fig, "02_daily_power.png")
    fig, ax = plt.subplots(figsize=(8, 4))
    profile = power.groupby(power.index.hour).mean()
    ax.plot(profile.index, profile.values, marker="o")
    ax.set(title="Mean active power by hour", xlabel="Hour", ylabel="kW")
    ax.set_xticks(range(0, 24, 3))
    save(fig, "02_hour_profile.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(power, bins=60, color="steelblue")
    ax.set(title="Hourly active power distribution", xlabel="kW", ylabel="Hours")
    save(fig, "02_power_distribution.png")
    print("Saved exploratory plots to", PLOT_DIR)


if __name__ == "__main__":
    main()
