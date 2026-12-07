#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_p4_p7.py
=============

Banc de test des lots P4 (porteuses adjacentes) et P7 (performance).

Objectifs
---------
1. Vérifier que le raffinement des bords retrouve la largeur occupée d'un
   plateau synthétique et rejette un plateau trop faible.
2. Vérifier que le dimensionnement du filtre est borné par le bord de la
   voisine, que la contamination est mesurée et qu'un recouvrement
   irréductible est signalé.
3. Vérifier sur une chaîne complète detect → channelize que trois
   porteuses proches sont raffinées et que leurs filtres ne se
   recouvrent plus.
4. Vérifier que le bornage P7 du cyclospectre et des moments conserve
   Rs et le roll-off, et que ``tau`` est ramené à l'origine du canal.
5. Vérifier que l'analyse parallèle donne les mêmes mesures que l'analyse
   séquentielle.

Exécution :
    python3 test_p4_p7.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from typing import Any, Dict, List, Tuple

import numpy as np

import acquisition as Q
import analyze as An
import channelize as C
import detect as D
import transponder as T

FS = 4.0e6
SNR_DB = 20.0
ROLLOFF = 0.25
SYMBOL_RATE = 0.2e6


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _run_quiet(func, *args, **kwargs) -> Tuple[Any, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        result = func(*args, **kwargs)
    return result, out.getvalue()


class _Chdir:
    def __init__(self, path: str) -> None:
        self.path = path
        self.old: str | None = None

    def __enter__(self) -> None:
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc: Any) -> None:
        if self.old is not None:
            os.chdir(self.old)


def _verdict(good: bool, label: str, detail: str = "") -> bool:
    state = "OK" if good else "ÉCHEC"
    suffix = f" : {detail}" if detail else ""
    print(f"  {state:5s} {label}{suffix}")
    return good


def _noisy_signal(
    components: List[Tuple[float, int, float]],
    duration: float,
    seed: int = 3,
) -> np.ndarray:
    """Somme de porteuses QPSK décalées en fréquence, plus bruit."""
    n = int(round(FS * duration))
    x = np.zeros(n, dtype=complex)
    for offset_hz, carrier_seed, symbol_rate in components:
        y, _ = T.generate_carrier(
            np.random.default_rng(carrier_seed),
            symbol_rate,
            ROLLOFF,
            "QPSK",
            FS,
            duration,
        )
        m = min(n, y.size)
        t = np.arange(m) / FS
        x[:m] += y[:m] * np.exp(2j * np.pi * offset_hz * t)

    power = float(np.mean(np.abs(x) ** 2))
    noise_var = power / (10.0 ** (SNR_DB / 10.0))
    rng = np.random.default_rng(seed)
    noise = (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ) * np.sqrt(noise_var / 2.0)
    return x + noise


def _plateau_psd(
    bands: List[Tuple[float, float, float]],
    noise: float = 1.0,
    df: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """PSD synthétique composée de plateaux rectangulaires.

    ``bands`` contient des triplets ``(centre, largeur, amplitude)`` où
    l'amplitude est la puissance du plateau (bruit inclus).
    """
    f = np.arange(-0.5 * FS, 0.5 * FS, df)
    psd = np.full(f.size, noise, dtype=float)
    for center, width, amplitude in bands:
        mask = np.abs(f - center) <= 0.5 * width
        psd[mask] = amplitude
    return f, psd


def _carrier(
    center: float,
    bandwidth: float,
    cid: int = 0,
    noise_db: float = 0.0,
) -> Dict[str, Any]:
    return {
        "id": cid,
        "center_freq_hz": float(center),
        "bandwidth_hz": float(bandwidth),
        "noise_psd_db": float(noise_db),
    }


# ---------------------------------------------------------------------------
# 1. Raffinement des bords
# ---------------------------------------------------------------------------

def check_refinement_unit() -> bool:
    print("\n=== P4 : raffinement des bords ===")
    ok = True
    f, psd = _plateau_psd([
        (-0.5e6, 0.30e6, 1000.0),
        (0.5e6, 0.30e6, 1000.0),
    ])
    carriers = [
        _carrier(-0.5e6, 0.36e6, 0),
        _carrier(0.5e6, 0.36e6, 1),
    ]
    result = C.refine_carrier_support(carriers[0], carriers, f, psd, 1.0)
    good = (
        result.get("success")
        and result.get("reliable")
        and abs(result["bandwidth_refined_hz"] - 0.30e6) <= 0.02e6
        and abs(result["center_refined_hz"] + 0.5e6) <= 0.005e6
    )
    ok &= _verdict(
        good,
        "plateau 0,30 MHz",
        (
            f"largeur={result.get('bandwidth_refined_hz', float('nan'))/1e3:.2f} kHz, "
            f"centre={result.get('center_refined_hz', float('nan'))/1e6:+.4f} MHz, "
            f"plateau={result.get('plateau_db', float('nan')):.1f} dB"
        ),
    )

    # Plateau à 5 dB : sous le seuil de 12 dB, le raffinement doit refuser.
    f_weak, psd_weak = _plateau_psd([(0.0, 0.30e6, 10.0 ** 0.5)])
    weak = [ _carrier(0.0, 0.36e6, 0) ]
    weak_result = C.refine_carrier_support(weak[0], weak, f_weak, psd_weak, 1.0)
    ok &= _verdict(
        not weak_result.get("success"),
        "plateau faible rejeté",
        f"raison={weak_result.get('reason')}",
    )

    # Le voisin ne doit pas être absorbé : la porteuse de droite est à
    # +0,5 MHz, la recherche est bornée à son bord rapproché.
    right_limit = result.get("right_hz", 0.0)
    ok &= _verdict(
        right_limit <= 0.35e6 + 0.01e6,
        "bord non contaminé par la voisine",
        f"bord haut={right_limit/1e3:.2f} kHz",
    )
    return ok


# ---------------------------------------------------------------------------
# 2. Bornage du filtre et contamination
# ---------------------------------------------------------------------------

def check_adjacency_unit() -> bool:
    print("\n=== P4 : filtre borné et contamination ===")
    ok = True

    # A : bande occupée [-150, +150] kHz, détection à 600 kHz.
    # B : petite voisine dans [155, 190] kHz.
    f, psd = _plateau_psd([
        (0.0, 0.30e6, 1000.0),
        (0.1725e6, 0.035e6, 1000.0),
    ])
    carriers = [
        _carrier(0.0, 0.60e6, 0),
        _carrier(0.1725e6, 0.05e6, 1),
    ]
    refinements = [
        {"success": True, "reliable": True, "bandwidth_refined_hz": 0.30e6},
        {"success": True, "reliable": True, "bandwidth_refined_hz": 0.035e6},
    ]
    adj = C.analyze_adjacency(
        carriers, refinements, f, psd, 1.0, filter_margin=0.10,
    )[0]

    good = (
        adj["filter_reduced_by_neighbor"]
        and not adj["adjacent_overlap_unresolvable"]
        and adj["filter_bandwidth_hz"] < adj["filter_desired_bandwidth_hz"]
        and adj["adjacent_contamination_linear"] == 0.0
        and adj["adjacent_contamination_linear_uncapped"] > 0.0
        and -20.0 <= adj["adjacent_contamination_db_uncapped"] <= -10.0
        and adj["adjacent_overlap_hz"] == 0.0
    )
    ok &= _verdict(
        good,
        "filtre borné au bord du voisin",
        (
            f"visé={adj['filter_desired_bandwidth_hz']/1e3:.1f} kHz, "
            f"retenu={adj['filter_bandwidth_hz']/1e3:.1f} kHz, "
            f"fuite évitée={adj['adjacent_contamination_db_uncapped']:.1f} dB"
        ),
    )

    # Recouvrement irréductible : deux bandes occupées qui se chevauchent.
    f2, psd2 = _plateau_psd([
        (0.0, 0.30e6, 1000.0),
        (0.20e6, 0.30e6, 1000.0),
    ])
    carriers2 = [_carrier(0.0, 0.30e6, 0), _carrier(0.20e6, 0.30e6, 1)]
    refinements2 = [
        {"success": True, "reliable": True, "bandwidth_refined_hz": 0.30e6},
        {"success": True, "reliable": True, "bandwidth_refined_hz": 0.30e6},
    ]
    adj2 = C.analyze_adjacency(
        carriers2, refinements2, f2, psd2, 1.0, filter_margin=0.10,
    )[0]
    # La voisine est ici entièrement incluse dans la bande propre : la
    # puissance hors bande propre est nulle, mais le recouvrement doit
    # être signalé comme irréductible.
    good2 = (
        adj2["adjacent_overlap_unresolvable"]
        and adj2["adjacent_overlap_hz"] > 0.0
        and adj2["adjacent_contamination_linear"] >= 0.0
        and not adj2["filter_reduced_by_neighbor"]
    )
    ok &= _verdict(
        good2,
        "recouvrement signalé",
        (
            f"recouvrement={adj2['adjacent_overlap_hz']/1e3:.1f} kHz, "
            f"contamination={adj2['adjacent_contamination_db']:.1f} dB"
        ),
    )
    return ok


# ---------------------------------------------------------------------------
# 3. Chaîne complète avec trois porteuses proches
# ---------------------------------------------------------------------------

def check_pipeline_adjacent() -> bool:
    print("\n=== P4 : detect → channelize, trois porteuses proches ===")
    ok = True
    occupied = SYMBOL_RATE * (1.0 + ROLLOFF)
    components = [
        (-0.5e6, 11, SYMBOL_RATE),
        (0.0e6, 12, SYMBOL_RATE),
        (0.5e6, 13, SYMBOL_RATE),
    ]

    with tempfile.TemporaryDirectory(prefix="rf_p4_") as tmp:
        y = _noisy_signal(components, 1.0)
        Q.write_iq_file(os.path.join(tmp, "signal.bin"), y, Q.FORMAT_FLOAT32)
        descriptor = Q.build_descriptor(
            0.0,
            FS,
            signal_file="signal.bin",
            format=Q.FORMAT_FLOAT32,
            n_samples=y.size,
            scale=1.0,
            bandwidth_hz=3.5e6,
            source="test_p4_p7",
        )
        Q.save_descriptor(os.path.join(tmp, "acquisition.json"), descriptor)

        with _Chdir(tmp):
            rc_detect, _ = _run_quiet(
                D.main,
                [
                    "--signal", "signal.bin",
                    "--descriptor", "acquisition.json",
                    "--output", "carriers.json",
                    "--plot", "detection.png",
                    "--no-show",
                ],
            )
            rc_refine, _ = _run_quiet(
                C.main,
                ["--carriers", "carriers.json", "--quiet", "--no-plot"],
            )
            with open("carriers.json", encoding="utf-8") as fh:
                refined = json.load(fh)

            # Même détection sans raffinement, pour comparer les filtres.
            with open("carriers.json", encoding="utf-8") as fh:
                plain_data = json.load(fh)
            plain_data["carriers"] = [
                {k: v for k, v in c.items()
                 if not k.startswith("bandwidth_refined")
                 and not k.startswith("channel_filter")
                 and not k.startswith("adjacent_")}
                for c in plain_data["carriers"]
            ]
            with open("carriers_plain.json", "w", encoding="utf-8") as fh:
                json.dump(plain_data, fh)
            rc_plain, _ = _run_quiet(
                C.main,
                [
                    "--carriers", "carriers_plain.json",
                    "--outdir", "channels_plain",
                    "--quiet", "--no-plot",
                    "--no-support-refinement",
                ],
            )
            with open("carriers_plain.json", encoding="utf-8") as fh:
                plain = json.load(fh)

    carriers = refined.get("carriers", [])
    n_refined = sum(1 for c in carriers if c.get("bandwidth_refined_used"))
    ok &= _verdict(
        rc_detect == 0 and rc_refine == 0 and rc_plain == 0,
        "exécution",
        f"detect={rc_detect}, refine={rc_refine}, plain={rc_plain}",
    )
    ok &= _verdict(len(carriers) == 3, "porteuses détectées", str(len(carriers)))
    ok &= _verdict(n_refined == 3, "porteuses raffinées", str(n_refined))

    refined_bw = [
        float(c.get("bandwidth_refined_hz") or 0.0) for c in carriers
    ]
    good_bw = all(abs(bw - occupied) <= 0.03e6 for bw in refined_bw)
    ok &= _verdict(
        good_bw,
        "largeur raffinée",
        " / ".join(f"{bw/1e3:.1f} kHz" for bw in refined_bw),
    )

    filt_refined = [float(c["channel_filter_bandwidth_hz"]) for c in carriers]
    filt_plain = [float(c["channel_filter_bandwidth_hz"]) for c in plain.get("carriers", [])]
    good_filters = (
        len(filt_plain) == 3
        and all(a < b for a, b in zip(filt_refined, filt_plain))
        and all(abs(f - occupied * 1.10) <= 0.05e6 for f in filt_refined)
    )
    ok &= _verdict(
        good_filters,
        "filtres dimensionnés sur le support raffiné",
        (
            "raffiné=" + " / ".join(f"{x/1e3:.1f}" for x in filt_refined)
            + " kHz ; sans raffinement="
            + " / ".join(f"{x/1e3:.1f}" for x in filt_plain)
            + " kHz"
        ),
    )

    contamination = [
        c.get("adjacent_contamination_db") for c in carriers
    ]
    ok &= _verdict(
        all(v is None or v < -20.0 for v in contamination),
        "contamination adjacente faible",
        str(contamination),
    )
    return ok


# ---------------------------------------------------------------------------
# 4. P7 : bornage du cyclospectre et des moments
# ---------------------------------------------------------------------------

def check_p7_bounds() -> bool:
    print("\n=== P7 : bornage du cyclospectre et des moments ===")
    ok = True
    y = _noisy_signal([(0.0, 21, 1.0e6)], 1.0, seed=5)

    with tempfile.TemporaryDirectory(prefix="rf_p7_bounds_") as tmp:
        Q.write_iq_file(os.path.join(tmp, "carrier.bin"), y, Q.FORMAT_FLOAT32)
        carrier = {
            "id": 0,
            "iq_file": "carrier.bin",
            "iq_sample_rate_hz": FS,
            "bandwidth_hz": 1.25e6,
            "iq_format": Q.FORMAT_FLOAT32,
            "iq_scale": 1.0,
            "iq_full_scale": 1.0,
            "snr_db": SNR_DB,
        }
        max_samples = 1 << 19
        bounded = An.analyze_carrier(
            carrier, tmp, cyclo_max_samples=max_samples,
        )
        full = An.analyze_carrier(
            carrier, tmp, cyclo_max_samples=0, feature_max_symbols=0,
        )

    rs_err = abs(bounded["symbol_rate_hz"] - full["symbol_rate_hz"]) / 1.0e6
    alpha_same = bounded["rolloff"] == full["rolloff"]
    raw_err = abs(bounded["rolloff_raw"] - full["rolloff_raw"])
    timing_ok = (
        bounded["symbol_timing_offset_s"] >= 0.0
        and bounded["symbol_timing_offset_s"] < 1.0 / bounded["symbol_rate_hz"]
    )
    block_ok = (
        bounded["cyclospectrum_n_samples_used"] == max_samples
        and abs(
            bounded["cyclospectrum_block_start_s"]
            - (y.size - max_samples) // 2 / FS
        ) <= 1.0 / FS
    )
    feature_ok = (
        bounded["feature_n_symbols"] <= An.DEFAULT_FEATURE_MAX_SYMBOLS + 1
        and bounded["feature_block_start_s"] > 0.0
    )
    good = (
        rs_err < 1e-3 and alpha_same and raw_err < 0.01
        and timing_ok and block_ok and feature_ok
    )
    ok &= _verdict(
        good,
        "mêmes Rs/alpha sur bloc borné",
        (
            f"Rs={bounded['symbol_rate_hz']/1e3:.2f} kBd "
            f"(plein {full['symbol_rate_hz']/1e3:.2f}), "
            f"alpha={bounded['rolloff']:.2f} "
            f"(brut {bounded['rolloff_raw']:.3f} vs {full['rolloff_raw']:.3f})"
        ),
    )
    ok &= _verdict(
        block_ok,
        "bloc cyclospectral centré",
        (
            f"{bounded['cyclospectrum_n_samples_used']} échantillons, "
            f"début={bounded['cyclospectrum_block_start_s']:.4f} s"
        ),
    )
    ok &= _verdict(
        feature_ok,
        "moments bornés",
        (
            f"{bounded['feature_n_symbols']:.0f} symboles, "
            f"début={bounded['feature_block_start_s']:.4f} s"
        ),
    )
    return ok


# ---------------------------------------------------------------------------
# 5. P7 : analyse parallèle identique à l'analyse séquentielle
# ---------------------------------------------------------------------------

def check_p7_parallel() -> bool:
    print("\n=== P7 : analyse parallèle ===")
    ok = True
    with tempfile.TemporaryDirectory(prefix="rf_p7_parallel_") as tmp:
        carriers = []
        for cid, (offset, symbol_rate, seed) in enumerate([
            (-0.5e6, 0.5e6, 31),
            (0.5e6, 1.0e6, 32),
        ]):
            y = _noisy_signal([(offset, seed, symbol_rate)], 0.6, seed=seed + 1)
            name = f"carrier_{cid:02d}.bin"
            Q.write_iq_file(os.path.join(tmp, name), y, Q.FORMAT_FLOAT32)
            carriers.append({
                "id": cid,
                "iq_file": name,
                "iq_sample_rate_hz": FS,
                "bandwidth_hz": symbol_rate * (1.0 + ROLLOFF),
                "iq_format": Q.FORMAT_FLOAT32,
                "iq_scale": 1.0,
                "iq_full_scale": 1.0,
                "snr_db": SNR_DB,
            })
        data = {"carriers": carriers}
        seq_carriers, seq_meta = An.analyze_carriers(
            data, tmp, jobs=1, progress=False,
        )
        par_carriers, par_meta = An.analyze_carriers(
            data, tmp, jobs=2, progress=False,
        )

    def _signature(items):
        return [
            (
                float(c["measured_symbol_rate_hz"]),
                float(c["measured_rolloff"]),
                str(c["measured_modulation"]),
            )
            for c in items
        ]

    seq_sig = _signature(seq_carriers)
    par_sig = _signature(par_carriers)
    same = len(seq_sig) == len(par_sig) and all(
        abs(a[0] - b[0]) <= 1e-6 * max(a[0], 1.0)
        and a[1] == b[1]
        and a[2] == b[2]
        for a, b in zip(seq_sig, par_sig)
    )
    ok &= _verdict(
        same,
        "mesures identiques",
        f"séquentiel={seq_sig} parallèle={par_sig}",
    )
    ok &= _verdict(
        seq_meta["parallelization"]["backend"] == "sequential"
        and par_meta["parallelization"]["backend"] == "ProcessPoolExecutor"
        and par_meta["parallelization"]["jobs"] == 2,
        "métadonnées de parallélisation",
        (
            f"{seq_meta['parallelization']['backend']} / "
            f"{par_meta['parallelization']['backend']} "
            f"({par_meta['parallelization']['jobs']} processus)"
        ),
    )
    return ok


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> int:
    checks = [
        check_refinement_unit,
        check_adjacency_unit,
        check_pipeline_adjacent,
        check_p7_bounds,
        check_p7_parallel,
    ]
    results = [check() for check in checks]
    ok = all(results)

    print("\n" + "=" * 70)
    if ok:
        print("RÉSULTAT : P4 (voisinage) et P7 (performance) validés.")
    else:
        print("RÉSULTAT : au moins un contrôle a échoué.")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
