#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_p8_timing.py
=================

Banc de test des correctifs P8 liés au timing et à l'ambiguïté de
modulation :

1. Un fit radial ambigu 16APSK/16QAM ne retombe plus sur QPSK : la
   famille d'amplitude est publiée avec ``modulation_ambiguous`` et la
   liste des candidats.
2. Un timing non fiable (pic cyclospectral faible) est signalé et une
   modulation PSK n'est plus publiée avec une confiance élevée.
3. La recherche aveugle du calage temporel (et du Rs) récupère une
   porteuse dont le timing d'analyse est faux, avec ``timing_source =
   blind_radial``.
4. Le suivi de phase par blocs est conservé seulement s'il améliore
   l'EVM, et ne tourne pas la constellation (bug du décalage 45°).
5. L'indicateur de bruit de phase (largeur de raie M-ième) distingue une
   QPSK propre d'une QPSK à marche de phase.

Exécution :
    python3 test_p8_timing.py
"""

from __future__ import annotations

import copy
import math
import os
import tempfile
from typing import Any, Dict

import numpy as np

import acquisition as Q
import analyze as An
import demodulate as M
import transponder as T

FS = 4.0e6
SYMBOL_RATE = 1.0e6
ALPHA = 0.25
SNR_DB = 20.0


def _verdict(ok: bool, label: str, detail: str = "") -> bool:
    print(f"  {'OK   ' if ok else 'ÉCHEC'} {label:18s}: {detail}")
    return bool(ok)


def _noisy_waveform(
    seed: int,
    duration: float = 0.3,
    phase_step: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, _ = T.generate_carrier(
        rng, SYMBOL_RATE, ALPHA, "QPSK", FS, duration
    )
    if phase_step:
        t = np.arange(y.size) / FS
        y = y * np.exp(1j * phase_step * (t > duration * 0.4))
    power = float(np.mean(np.abs(y) ** 2))
    noise_var = power / (10.0 ** (SNR_DB / 10.0))
    noise = (
        rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size)
    ) * np.sqrt(noise_var / 2.0)
    return y + noise


def _channel_dir(y: np.ndarray) -> str:
    directory = tempfile.mkdtemp(prefix="p8_")
    Q.write_iq_file(os.path.join(directory, "c.bin"), y, Q.FORMAT_FLOAT32)
    return directory


def _carrier(
    directory: str,
    timing_offset_s: float,
    timing_reliable: bool,
) -> Dict[str, Any]:
    return {
        "id": 0,
        "iq_file": "c.bin",
        "iq_sample_rate_hz": FS,
        "iq_format": Q.FORMAT_FLOAT32,
        "iq_scale": 1.0,
        "iq_full_scale": 1.0,
        "bandwidth_hz": SYMBOL_RATE * (1.0 + ALPHA),
        "measured_symbol_rate_hz": SYMBOL_RATE,
        "measured_rolloff": ALPHA,
        "measured_modulation": "QPSK",
        "symbol_timing_offset_s": timing_offset_s,
        "snr_db": SNR_DB,
        "analysis": {
            "symbol_timing_reliable": timing_reliable,
            "symbol_rate_center_offset_hz": 0.0,
            "symbol_rate_method": "cyclospectrum",
        },
    }


# ---------------------------------------------------------------------------
# 1. Arbitrage de modulation
# ---------------------------------------------------------------------------

def check_modulation_arbitration() -> bool:
    print("\n=== P8 : arbitrage 16APSK/16QAM vs QPSK ===")
    constellation = {
        "available": True,
        "model": "16APSK",
        "best_ks": 0.065,
        "second_model": "16QAM",
        "second_ks": 0.075,
        "n_rings": 2,
        "ring_weights": [0.15, 0.85],
        "single_ring": False,
        "ks_scores": {
            "16APSK": 0.065,
            "16QAM": 0.075,
            "QPSK": 0.130,
        },
    }
    res = An.classify_modulation(
        m4_corrected=1.0,
        p4_corrected=0.5,
        p8_corrected=1.0,
        offset_ratio=1.25,
        rolloff_raw=0.20,
        snr_db=12.0,
        rail_prominence_db=-3.0,
        constellation=constellation,
        timing_reliable=False,
    )
    candidates = {
        str(item.get("modulation"))
        for item in res.get("modulation_candidates", [])
    }
    ok = (
        res.get("modulation") == "16APSK"
        and res.get("modulation_ambiguous") is True
        and res.get("modulation_label") == "16APSK?"
        and "16QAM" in candidates
        and float(res.get("confidence", 1.0)) <= 0.40
        and res.get("modulation_conflict") is True
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    mod={res.get('modulation')} "
        f"label={res.get('modulation_label')} "
        f"candidats={sorted(candidates)} conf={res.get('confidence'):.2f}"
    )

    # QPSK propre mais timing non fiable : label QPSK?, confiance bornée.
    qpsk = {
        "available": True,
        "model": "QPSK",
        "best_ks": 0.020,
        "second_model": "8PSK",
        "second_ks": 0.030,
        "n_rings": 1,
        "ring_weights": [1.0],
        "single_ring": True,
        "ks_scores": {"QPSK": 0.020, "8PSK": 0.030},
    }
    res_qpsk = An.classify_modulation(
        m4_corrected=1.0,
        p4_corrected=0.5,
        p8_corrected=1.0,
        offset_ratio=1.25,
        rolloff_raw=0.20,
        snr_db=20.0,
        rail_prominence_db=-3.0,
        constellation=qpsk,
        timing_reliable=False,
    )
    ok_qpsk = (
        res_qpsk.get("modulation") in ("QPSK", "OQPSK")
        and res_qpsk.get("modulation_label") == "QPSK?"
        and res_qpsk.get("modulation_ambiguous") is True
        and float(res_qpsk.get("confidence", 1.0)) <= 0.40
    )
    print(
        f"  {'OK' if ok_qpsk else 'ÉCHEC'}    timing non fiable : "
        f"label={res_qpsk.get('modulation_label')} "
        f"conf={res_qpsk.get('confidence'):.2f}"
    )
    return ok and ok_qpsk


def check_oqpsk_vs_16qam() -> bool:
    print("\n=== P8 : OQPSK bas SNR vs constellation 16QAM ===")
    # Constellation radiale d'un OQPSK échantillonné en mode aligné : deux
    # anneaux apparents qui ressemblent à du 16QAM (cas du dernier run).
    constellation = {
        "available": True,
        "model": "16QAM",
        "best_ks": 0.057,
        "second_model": "16APSK",
        "second_ks": 0.062,
        "n_rings": 2,
        "ring_weights": [0.72, 0.28],
        "single_ring": False,
        "ks_scores": {"16QAM": 0.057, "16APSK": 0.062, "QPSK": 0.090},
    }
    oqpsk = An.classify_modulation(
        m4_corrected=1.278,
        p4_corrected=0.672,
        p8_corrected=0.742,
        offset_ratio=1.002,
        rolloff_raw=0.10,
        snr_db=5.4,
        rail_prominence_db=19.9,
        constellation=constellation,
        timing_reliable=True,
    )
    ok_oqpsk = (
        oqpsk.get("modulation") == "OQPSK"
        and oqpsk.get("modulation_source") == "oqpsk_evidence"
        and oqpsk.get("modulation_label") == "OQPSK?"
        and float(oqpsk.get("confidence", 1.0)) <= 0.40
    )
    print(
        f"  {'OK' if ok_oqpsk else 'ÉCHEC'}    OQPSK 5,4 dB : "
        f"mod={oqpsk.get('modulation')} "
        f"label={oqpsk.get('modulation_label')} "
        f"src={oqpsk.get('modulation_source')} "
        f"conf={oqpsk.get('confidence'):.2f}"
    )

    # Vrai 16QAM : offset_ratio ~1,19 et raies négatives -> 16QAM conservé.
    true_qam = An.classify_modulation(
        m4_corrected=1.502,
        p4_corrected=0.458,
        p8_corrected=1.538,
        offset_ratio=1.186,
        rolloff_raw=0.15,
        snr_db=12.2,
        rail_prominence_db=-2.99,
        constellation={
            **constellation,
            "model": "16QAM",
            "best_ks": 0.015,
            "second_model": "16APSK",
            "second_ks": 0.050,
            "n_rings": 3,
            "ring_weights": [0.25, 0.50, 0.25],
            "ks_scores": {"16QAM": 0.015, "16APSK": 0.050},
        },
        timing_reliable=True,
    )
    ok_qam = (
        true_qam.get("modulation") == "16QAM"
        and true_qam.get("modulation_source") == "constellation"
    )
    print(
        f"  {'OK' if ok_qam else 'ÉCHEC'}    16QAM réel : "
        f"mod={true_qam.get('modulation')} "
        f"src={true_qam.get('modulation_source')}"
    )
    return ok_oqpsk and ok_qam


# ---------------------------------------------------------------------------
# 2. Bruit de phase
# ---------------------------------------------------------------------------

def check_phase_noise_indicator() -> bool:
    print("\n=== P8 : indicateur de bruit de phase ===")
    rng = np.random.default_rng(11)
    n = 131072
    phases = rng.integers(0, 4, size=n) * (np.pi / 2.0) + np.pi / 4.0
    symbols = np.exp(1j * phases)
    noise = (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    ) * np.sqrt(0.005)
    clean = An.estimate_phase_noise(symbols + noise, 1.0e6, "QPSK")
    ok_clean = (
        clean.get("available") is True
        and clean.get("flag") is False
        and float(clean.get("linewidth_hz", 1e9)) < An.PHASE_NOISE_WARN_HZ
    )
    print(
        f"  {'OK' if ok_clean else 'ÉCHEC'}    QPSK propre : "
        f"largeur={clean.get('linewidth_hz'):.2f} Hz "
        f"flag={clean.get('flag')}"
    )

    walk = np.cumsum(rng.standard_normal(n) * 0.005)
    noisy = symbols * np.exp(1j * walk) + noise
    phase_noisy = An.estimate_phase_noise(noisy, 1.0e6, "QPSK")
    ok_noisy = (
        phase_noisy.get("available") is True
        and phase_noisy.get("flag") is True
        and float(phase_noisy.get("linewidth_hz", 0.0))
        > An.PHASE_NOISE_WARN_HZ
    )
    print(
        f"  {'OK' if ok_noisy else 'ÉCHEC'}    marche de phase : "
        f"largeur={phase_noisy.get('linewidth_hz'):.2f} Hz "
        f"flag={phase_noisy.get('flag')}"
    )
    return ok_clean and ok_noisy


# ---------------------------------------------------------------------------
# 3. Timing aveugle
# ---------------------------------------------------------------------------

def check_blind_timing() -> bool:
    print("\n=== P8 : recherche aveugle du timing ===")
    y = _noisy_waveform(seed=3)
    directory = _channel_dir(y)
    wrong_tau = 0.35 / SYMBOL_RATE

    bad = M.demodulate_carrier(
        _carrier(directory, wrong_tau, timing_reliable=True),
        directory, directory,
    )["metadata"]
    good = M.demodulate_carrier(
        _carrier(directory, wrong_tau, timing_reliable=False),
        directory, directory,
    )["metadata"]

    ok = (
        good["timing_source"] == "blind_radial"
        and good["timing_unreliable"] is True
        and float(good["evm_percent"]) < 10.0
        and float(bad["evm_percent"]) > 15.0
        and float(good["evm_percent"]) < float(bad["evm_percent"]) - 10.0
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    timing faux : "
        f"EVM={bad['evm_percent']:.1f}% -> "
        f"aveugle={good['evm_percent']:.1f}% "
        f"(source={good['timing_source']}, dt={good['timing_refinement_symbols']:+.2f}T)"
    )
    return ok


# ---------------------------------------------------------------------------
# 4. Suivi de phase
# ---------------------------------------------------------------------------

def check_phase_tracking() -> bool:
    print("\n=== P8 : suivi de phase par blocs ===")
    y = _noisy_waveform(seed=5, phase_step=0.6)
    directory = _channel_dir(y)
    meta = M.demodulate_carrier(
        _carrier(directory, 0.0, timing_reliable=False),
        directory, directory,
    )["metadata"]
    ok = (
        meta["phase_tracking_applied"] is True
        and float(meta["phase_tracking_evm_after"])
        < float(meta["phase_tracking_evm_before"]) - 2.0
        and abs(
            float(meta["evm_percent"])
            - float(meta["phase_tracking_evm_after"])
        ) < 1.0
        and float(meta["evm_percent"]) < 10.0
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    marche de phase : "
        f"EVM {meta['phase_tracking_evm_before']:.1f}% -> "
        f"{meta['phase_tracking_evm_after']:.1f}% "
        f"(finale={meta['evm_percent']:.1f}%, "
        f"appliqué={meta['phase_tracking_applied']})"
    )
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 74)
    print("test_p8_timing.py — timing aveugle, ambiguïté et bruit de phase")
    print("=" * 74)
    checks = [
        ("arbitrage modulation", check_modulation_arbitration()),
        ("OQPSK vs 16QAM", check_oqpsk_vs_16qam()),
        ("bruit de phase", check_phase_noise_indicator()),
        ("timing aveugle", check_blind_timing()),
        ("suivi de phase", check_phase_tracking()),
    ]
    failures = [name for name, ok in checks if not ok]
    print("\n" + "=" * 74)
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : correctifs P8 validés.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
