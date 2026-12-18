#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_p1_p2_p3.py
================

Banc de test des lots P1 (bruit / non modulé), P2 (ajustement de
constellation) et P3 (biais du filtre de canal sur Rs et alpha).

Objectifs
---------
1. Vérifier qu'un bruit complexe gaussien seul est classé ``noise`` avec
   une modulation inconnue et une confiance nulle, sans être publié comme
   une modulation d'ordre supérieur.
2. Vérifier qu'une modulation réelle reste classée ``carrier`` et que les
   familles QPSK/OQPSK/8PSK/8APSK/16QAM/16APSK/32APSK/64APSK sont retrouvées pour
   alpha = 0,20 et 0,40 à SNR 4, 10 et 20 dB.
3. Vérifier que le fit de constellation signale son rejet (KS trop grand)
   au lieu de forcer une décision.
4. Vérifier que le roll-off est verrouillé sur un signal propre, que la
   saturation aux bornes est signalée, et que la troncature par le filtre
   de canal est détectée.
5. Vérifier le calage DVB du roll-off sur les valeurs normatives
   0,20/0,25/0,35, avec publication du résidu et de la source.

Exécution :
    python3 test_p1_p2_p3.py
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import acquisition as Q
import analyze as An
import transponder as T
import dvb_detect as Dvb

FS = 4.0e6
SYMBOL_RATE = 1.0e6
DURATION = 0.5
MODULATIONS = (
    "QPSK", "OQPSK", "8PSK", "8APSK",
    "16QAM", "16APSK", "32APSK", "64APSK",
)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _verdict(ok: bool, label: str, detail: str = "") -> bool:
    print(f"  {'OK   ' if ok else 'ÉCHEC'} {label:18s}: {detail}")
    return bool(ok)


def _noisy_carrier(
    modulation: str,
    alpha: float,
    snr_db: float,
    seed: int = 7,
) -> np.ndarray:
    """Porteuse SRRC plus un bruit complexe au SNR demandé."""
    y, _ = T.generate_carrier(
        np.random.default_rng(seed),
        SYMBOL_RATE,
        alpha,
        modulation,
        FS,
        DURATION,
    )
    power = float(np.mean(np.abs(y) ** 2))
    noise_var = power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed + 101)
    noise = (
        rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size)
    ) * np.sqrt(noise_var / 2.0)
    return y + noise


def _analyze(
    directory: str,
    y: np.ndarray,
    alpha: float,
    snr_db: float,
    name: str = "carrier",
    bandwidth_scale: float = 1.10,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    filename = f"{name}.bin"
    Q.write_iq_file(os.path.join(directory, filename), y, Q.FORMAT_FLOAT32)
    carrier = {
        "id": 0,
        "iq_file": filename,
        "iq_sample_rate_hz": FS,
        "bandwidth_hz": SYMBOL_RATE * (1.0 + alpha) * bandwidth_scale,
        "iq_format": Q.FORMAT_FLOAT32,
        "iq_scale": 1.0,
        "iq_full_scale": 1.0,
        "snr_db": snr_db,
    }
    if extra:
        carrier.update(extra)
    return An.analyze_carrier(carrier, directory)


# ---------------------------------------------------------------------------
# 1. P1 : bruit seul
# ---------------------------------------------------------------------------

def check_noise_only() -> bool:
    print("\n=== P1 : bruit seul ===")
    ok = True
    rng = np.random.default_rng(2024)
    for index, n in enumerate((100_000, 400_000)):
        noise = (
            rng.standard_normal(n) + 1j * rng.standard_normal(n)
        ) / np.sqrt(2.0)
        with tempfile.TemporaryDirectory() as tmp:
            result = _analyze(
                tmp, noise, 0.20, 0.0, name=f"noise{index}"
            )
        ok &= _verdict(
            result["signal_kind"] == "noise",
            f"bruit {n}",
            (
                f"kind={result['signal_kind']} mod={result['modulation']} "
                f"conf={result['modulation_confidence']:.2f} "
                f"KS={result['ks_rayleigh']:.3f} "
                f"anneau={result['ring_fraction']:.3f} "
                f"src={result['modulation_source']}"
            ),
        )
        ok &= _verdict(
            result["modulation"] == "?"
            and float(result["modulation_confidence"]) == 0.0,
            "modulation publiée",
            f"{result['modulation']} / {result['modulation_confidence']:.2f}",
        )
    return ok


# ---------------------------------------------------------------------------
# 2. P2 : familles de modulation sur toute la plage
# ---------------------------------------------------------------------------

def check_modulations() -> bool:
    print("\n=== P2 : ajustement de constellation ===")
    ok = True
    for alpha in (0.20, 0.40):
        for snr in (20.0, 10.0, 4.0):
            labels: List[str] = []
            row_ok = True
            for modulation in MODULATIONS:
                y = _noisy_carrier(modulation, alpha, snr, seed=11)
                with tempfile.TemporaryDirectory() as tmp:
                    result = _analyze(
                        tmp, y, alpha, snr, name=modulation.lower()
                    )
                measured = result["modulation"]
                row_ok &= measured == modulation
                labels.append(
                    f"{modulation}->{measured}"
                    f"({result['modulation_confidence']:.2f},"
                    f"k{result['modulation_n_rings']},"
                    f"KS{result['modulation_constellation_ks']:.3f})"
                )
            ok &= _verdict(
                row_ok,
                f"alpha={alpha:.2f} SNR={snr:4.0f} dB",
                " | ".join(labels),
            )
    return ok


# ---------------------------------------------------------------------------
# 3. P2 : rejet explicite d'un fit incohérent
# ---------------------------------------------------------------------------

def check_constellation_reject() -> bool:
    print("\n=== P2 : rejet d'un fit incohérent ===")
    # Une constellation à cinq anneaux ne correspond à aucun gabarit :
    # la distance KS doit dépasser le seuil de rejet, et le classifieur
    # refuser de conclure au lieu de forcer une famille.
    rng = np.random.default_rng(77)
    rings = (0.35, 0.75, 1.15, 1.55, 1.95)
    r = np.concatenate(
        [rng.normal(level, 0.03, 6000) for level in rings]
    )
    r = np.abs(r) / np.sqrt(np.mean(r ** 2))
    scores = {}
    for name, variants in An.CONSTELLATION_TEMPLATES.items():
        scores[name] = min(
            An._radial_template_ks(
                r, variant["template_radii"],
                variant["template_weights"], 0.03,
            )
            for variant in variants
        )
    best_model, best_ks = min(scores.items(), key=lambda item: item[1])
    ok = _verdict(
        best_ks > An.CONSTELLATION_KS_REJECT,
        "aucun gabarit accepté",
        (
            f"meilleur={best_model} KS={best_ks:.3f} "
            f"seuil={An.CONSTELLATION_KS_REJECT:.3f}"
        ),
    )

    constellation = {
        "available": True,
        "model": best_model,
        "best_ks": float(best_ks),
        "second_model": None,
        "second_ks": float("nan"),
        "n_rings": 5,
        "ring_means": list(rings),
        "ring_weights": [0.2] * 5,
        "sigma": 0.03,
        "single_ring": False,
        "secondary_weight": 0.8,
        "n_symbols": int(r.size),
        "timing_fraction": 0.0,
        "sampling": "aligned",
        "ks_scores": scores,
    }
    decision = An.classify_modulation(
        m4_corrected=1.9,
        p4_corrected=0.10,
        p8_corrected=0.40,
        offset_ratio=1.0,
        rolloff_raw=0.20,
        snr_db=2.0,
        rail_prominence_db=0.5,
        constellation=constellation,
    )
    ok &= _verdict(
        decision["modulation"] == "?"
        and float(decision["confidence"]) == 0.0
        and decision.get("modulation_source") == "rejected",
        "décision non forcée",
        (
            f"mod={decision['modulation']} "
            f"conf={decision['confidence']:.2f} "
            f"src={decision.get('modulation_source')}"
        ),
    )
    return ok


# ---------------------------------------------------------------------------
# 4. P3 : verrouillage, saturation et troncature du roll-off
# ---------------------------------------------------------------------------

def check_rolloff_lock() -> bool:
    print("\n=== P3 : roll-off mesuré ===")
    ok = True

    y = _noisy_carrier("QPSK", 0.25, 20.0, seed=19)
    with tempfile.TemporaryDirectory() as tmp:
        clean = _analyze(tmp, y, 0.25, 20.0, name="clean")
    ok &= _verdict(
        clean["rolloff_locked"]
        and not clean["rolloff_saturated"]
        and not clean["rolloff_truncated"],
        "signal propre verrouillé",
        (
            f"alpha={clean['rolloff']:.2f} "
            f"brut={clean['rolloff_raw']:.3f} "
            f"cohérence={clean['rolloff_consistency']:.3f} "
            f"verrouillé={clean['rolloff_locked']}"
        ),
    )

    # Saturation : un spectre plat plus large que le débit pousse
    # l'ajustement vers la borne haute ; la valeur ne doit pas être
    # publiée comme une mesure fiable.
    f = np.linspace(-3.0e6, 3.0e6, 20001)
    psd = np.ones_like(f)
    saturated = An.estimate_rolloff(
        f, psd, bandwidth_hz=1.2e6, symbol_rate_hz=1.0e6,
        center_offset_hz=0.0,
    )
    ok &= _verdict(
        saturated["saturated"]
        and float(saturated["rolloff_raw"]) >= (
            An.ROLLOFF_MAX - An.ROLLOFF_SATURATION_EPS
        ),
        "saturation détectée",
        (
            f"brut={saturated['rolloff_raw']:.3f} "
            f"seuil={An.ROLLOFF_MAX - An.ROLLOFF_SATURATION_EPS:.3f} "
            f"saturé={saturated['saturated']}"
        ),
    )

    return ok


def check_rolloff_truncation() -> bool:
    print("\n=== P3 : troncature par le filtre de canal ===")
    # Le signal occupe toute la bande du filtre : la transition SRRC est
    # coupée, la mesure doit être signalée comme tronquée.
    y = _noisy_carrier("QPSK", 0.35, 20.0, seed=31)
    with tempfile.TemporaryDirectory() as tmp:
        result = _analyze(
            tmp,
            y,
            0.35,
            20.0,
            name="truncated",
            bandwidth_scale=0.86,
            extra={
                "channel_filter_bandwidth_hz": SYMBOL_RATE * 1.35,
                "occupied_band_hz": [-0.7e6, 0.7e6],
            },
        )
    ok = _verdict(
        result["rolloff_truncated"] or result["rolloff_saturated"],
        "troncature signalée",
        (
            f"tronqué={result['rolloff_truncated']} "
            f"saturé={result['rolloff_saturated']} "
            f"bord={result['rolloff_edge_fraction']:.3f} "
            f"support={result['support_width_hz'] / (SYMBOL_RATE * 1.35):.3f}"
        ),
    )
    return ok


# ---------------------------------------------------------------------------
# 5. P3 : calage DVB sur les roll-offs normatifs
# ---------------------------------------------------------------------------

def _dvb_carrier(raw_rolloff: float) -> Dict[str, Any]:
    return {
        "id": 0,
        "measured_modulation": "16QAM",
        "analysis": {
            "rolloff": 0.15,
            "rolloff_raw": raw_rolloff,
            "modulation": "16QAM",
            "modulation_blind": "QPSK",
        },
    }


def check_dvb_snap() -> bool:
    print("\n=== P3 : calage DVB du roll-off ===")
    ok = True
    for raw, expected in ((0.22, 0.20), (0.26, 0.25), (0.33, 0.35)):
        carrier = _dvb_carrier(raw)
        result = {
            "standard": "DVB-S2",
            "modulation": "16APSK",
        }
        Dvb._reconcile_dvb_with_analysis(carrier, result, True)
        analysis = carrier["analysis"]
        ok &= _verdict(
            abs(analysis["rolloff"] - expected) < 1e-9
            and abs(analysis["rolloff_dvb_residual"] - (raw - expected)) < 1e-9,
            f"brut {raw:.2f}",
            (
                f"normatif={analysis['rolloff']:.2f} "
                f"résidu={analysis['rolloff_dvb_residual']:+.3f} "
                f"verrouillé={analysis['rolloff_locked']}"
            ),
        )
        ok &= _verdict(
            analysis["modulation"] == "16APSK"
            and analysis["modulation_source"] == "dvb_pls"
            and analysis["modulation_blind"] == "QPSK"
            and analysis["modulation_conflict"],
            f"PLS {raw:.2f}",
            (
                f"mod={analysis['modulation']} "
                f"src={analysis['modulation_source']} "
                f"aveugle={analysis['modulation_blind']} "
                f"conflit={analysis['modulation_conflict']}"
            ),
        )

    # Une seconde exécution ne doit pas prendre la valeur déjà calée pour
    # la mesure d'origine.
    carrier = _dvb_carrier(0.22)
    result = {"standard": "DVB-S2", "modulation": "QPSK"}
    Dvb._reconcile_dvb_with_analysis(carrier, result, True)
    first_measured = carrier["analysis"]["rolloff_measured"]
    Dvb._reconcile_dvb_with_analysis(carrier, result, True)
    ok &= _verdict(
        abs(carrier["analysis"]["rolloff_measured"] - first_measured) < 1e-12
        and abs(carrier["analysis"]["rolloff"] - 0.20) < 1e-12,
        "idempotence du calage",
        (
            f"mesure={carrier['analysis']['rolloff_measured']:.2f} "
            f"publié={carrier['analysis']['rolloff']:.2f}"
        ),
    )

    carrier = _dvb_carrier(0.34)
    Dvb._reconcile_dvb_with_analysis(
        carrier, {"standard": "DVB-S", "modulation": "QPSK"}, True
    )
    analysis = carrier["analysis"]
    ok &= _verdict(
        abs(analysis["rolloff"] - 0.35) < 1e-9,
        "DVB-S forcé à 0,35",
        f"alpha={analysis['rolloff']:.2f}",
    )
    return ok


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> int:
    checks = [
        check_noise_only,
        check_modulations,
        check_constellation_reject,
        check_rolloff_lock,
        check_rolloff_truncation,
        check_dvb_snap,
    ]
    results = [check() for check in checks]
    ok = all(results)

    print("\n" + "=" * 70)
    if ok:
        print("RÉSULTAT : P1 (bruit), P2 (constellation) et P3 (roll-off) validés.")
    else:
        print("RÉSULTAT : au moins un contrôle a échoué.")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
