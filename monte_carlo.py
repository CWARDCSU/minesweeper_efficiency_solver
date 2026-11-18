import ctypes

import efficiency


def runtime():
    t = ctypes.c_ulonglong()
    ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(t))
    return t.value / 10_000_000  # 100-nanosecond units


def fmt(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02}:{s:02}"

searched = 0.0 
boards_checked = 0
found = []

def status():
    return f"{boards_checked:,} boards checked in {fmt(searched)}, {len(found)} found"


while True:
    resumed = runtime()
    try:
        while True:
            results = efficiency.monte_carlo(
                width=9,
                height=9,
                mine_count=10,
                iterations=100_000,
                min_efficiency=2.55,
            )
            boards_checked += 100_000
            now = runtime()
            searched += now - resumed
            resumed = now

            for mines, bbbv, zini, eff in results:
                found.append((mines, bbbv, zini, eff))
                print()
                print(f"3BV: {bbbv}  ZiNi: {zini}  Efficiency: {eff:.0%}")
                print("Mines:", ", ".join(f"({x + 1}, {y + 1})" for x, y in sorted(mines)))

            print(f"\r{status()}", end="", flush=True)

    except KeyboardInterrupt:
        searched += runtime() - resumed
        print(f"\nPaused. {status()}.")

    if input("Do you want to continue running? (y/n): ").strip().lower() != "y":
        print("Exiting.")
        break
