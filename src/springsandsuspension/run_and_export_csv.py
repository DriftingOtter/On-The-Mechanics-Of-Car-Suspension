from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from springsandsuspension.main import (
    TIME_CASES,
    Ar,
    AirFixed,
    I_max,
    MacPherson,
    MRDamper,
    freqs,
    frf,
    jerk,
    mc,
    normal_force,
    om0_air,
    om0_mac,
    om0_mr,
    zeta_air,
    zeta_mac,
    zeta_mr,
)

BASE_DIR = Path(__file__).resolve().parent
EXPORT_DIR = BASE_DIR / "exports"

# Same systems and MR modes as the three figure panels in main.py when run as __main__.
TIME_DOMAIN_SUITES = [
    (
        "normal_force",
        [
            ("MacPherson", MacPherson),
            ("Air (fixed)", AirFixed),
            ("MR (comfort)", MRDamper("comfort")),
        ],
    ),
    (
        "jerk",
        [
            ("MacPherson", MacPherson),
            ("Air (fixed)", AirFixed),
            ("MR (sport)", MRDamper("sport")),
        ],
    ),
    (
        "transient",
        [
            ("MacPherson", MacPherson),
            ("Air (fixed)", AirFixed),
            ("MR (settle)", MRDamper("settle")),
        ],
    ),
]


def _time_domain_rows():
    for suite_name, systems in TIME_DOMAIN_SUITES:
        for road_fn, t_end, road_case in TIME_CASES:
            for system_name, system in systems:
                t, x, xdd = system.run(road_fn, t_end)
                n = normal_force(xdd)
                j = jerk(t, xdd)
                for i in range(len(t)):
                    yield {
                        "suite": suite_name,
                        "road_case": road_case,
                        "system": system_name,
                        "time_s": float(t[i]),
                        "displacement_m": float(x[i]),
                        "acceleration_m_per_s2": float(xdd[i]),
                        "normal_force_N": float(n[i]),
                        "jerk_m_per_s3": float(j[i]),
                    }


def _frequency_domain_rows():
    om_r = 2 * np.pi * freqs
    suites = [
        (
            "normal_force",
            "normal_force_amplitude_N",
            [
                ("MacPherson", om0_mac, zeta_mac),
                ("Air (fixed)", om0_air, zeta_air),
                ("MR (comfort)", om0_mr, zeta_mr(I_max / 2)),
            ],
            lambda om0, zeta: mc * om_r**2 * Ar * frf(om0, zeta, freqs),
        ),
        (
            "jerk",
            "jerk_amplitude_m_per_s3",
            [
                ("MacPherson", om0_mac, zeta_mac),
                ("Air (fixed)", om0_air, zeta_air),
                ("MR (sport)", om0_mr, zeta_mr(I_max / 2)),
            ],
            lambda om0, zeta: mc * om_r**3 * Ar * frf(om0, zeta, freqs),
        ),
        (
            "transient",
            "transmissibility",
            [
                ("MacPherson", om0_mac, zeta_mac),
                ("Air (fixed)", om0_air, zeta_air),
                ("MR (settle)", om0_mr, 1.0),
            ],
            lambda om0, zeta: frf(om0, zeta, freqs),
        ),
    ]

    for suite_name, quantity, systems, value_fn in suites:
        for system_name, om0, zeta in systems:
            values = value_fn(om0, zeta)
            for freq_hz, value in zip(freqs, values):
                yield {
                    "suite": suite_name,
                    "system": system_name,
                    "frequency_hz": float(freq_hz),
                    "quantity": quantity,
                    "value": float(value),
                }


def _write_csv(path: Path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    time_csv = EXPORT_DIR / "time_domain_results.csv"
    freq_csv = EXPORT_DIR / "frequency_domain_results.csv"

    _write_csv(
        time_csv,
        _time_domain_rows(),
        [
            "suite",
            "road_case",
            "system",
            "time_s",
            "displacement_m",
            "acceleration_m_per_s2",
            "normal_force_N",
            "jerk_m_per_s3",
        ],
    )
    _write_csv(
        freq_csv,
        _frequency_domain_rows(),
        ["suite", "system", "frequency_hz", "quantity", "value"],
    )

    print(f"Saved {time_csv}")
    print(f"Saved {freq_csv}")


if __name__ == "__main__":
    main()
