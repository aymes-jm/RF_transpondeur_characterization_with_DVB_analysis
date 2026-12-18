#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_dvb_dummy.py
=================

Vérifie la détection des trames **dummy DVB-S2** :

- une trame dummy est un PLHEADER suivi de 36 slots de symboles non
  modulés, soit ``DUMMY_FRAME_LEN = 37 * 90 = 3330`` symboles ;
- son PLS vaut 0 (MODCOD 0D, FECFRAME normal, sans pilotes) : EN 302
  307-1 Table 12 réserve MODCOD 0D à la dummy, sans ambiguïté avec la
  QPSK 1/4 qui est le MODCOD 1D ;
- ``expected_frame_len`` vaut donc 3330 pour une dummy et la longueur
  FEC normale pour une QPSK 1/4.

Objectifs
---------
1. Détecter une suite de trames dummy et publier ``DUMMY`` avec
   ``expected_frame_len = 3330``.
2. Ne pas classer une trame QPSK 1/4 normale comme dummy.
3. Vérifier l'intégration ``dvb_detect.detect_carriers_dvb`` : champs
   ``dvb_dummy`` / ``dvb_frame_type`` et modulation mesurée conservée.

Exécution :
    python3 test_dvb_dummy.py
"""

from __future__ import annotations

import os
import tempfile
from typing import Any, Dict

import numpy as np

import dvb_detect as Dvb
from detector import DVB_Detector
from dvb_tables import (
    DUMMY_FRAME_LEN,
    HEADER_LEN,
    SLOT_LEN,
    frame_length,
    modulate_plheader,
)


def _verdict(ok: bool, label: str, detail: str = "") -> bool:
    print(f"  {'OK   ' if ok else 'ÉCHEC'} {label:24s}: {detail}")
    return bool(ok)


def _dummy_frame(seed: int = 0) -> np.ndarray:
    """PLHEADER S2 + 36 slots non modulés (symbole constant)."""
    header, _ = modulate_plheader("DVB-S2", 0, 0, 0)
    payload = np.ones(36 * SLOT_LEN, dtype=np.complex128)
    frame = np.concatenate([header, payload])
    assert frame.size == DUMMY_FRAME_LEN
    return frame


def _normal_qpsk14_frame(seed: int = 1) -> np.ndarray:
    """PLHEADER S2 (MODCOD 1 = QPSK 1/4) + charge utile QPSK normale."""
    header, _ = modulate_plheader("DVB-S2", 1, 0, 0)
    total = frame_length("S2", 1, False, "NORMAL")
    assert total is not None
    rng = np.random.default_rng(seed)
    n_payload = int(total) - HEADER_LEN
    payload = np.exp(
        1j * (rng.integers(0, 4, n_payload) * np.pi / 2.0 + np.pi / 4.0)
    )
    frame = np.concatenate([header, payload])
    assert frame.size == total
    return frame


def check_detector_dummy() -> bool:
    print("\n=== Détecteur : trois trames dummy S2 ===")
    dummy = _dummy_frame()
    stream = np.tile(dummy, 3)
    detector = DVB_Detector(pfa=1e-6)
    standard, name, pilots, debug = detector.detect(iq_complex=stream)
    best = debug.get("best") or {}
    ok = (
        standard == "DVB-S2"
        and name == "DUMMY"
        and best.get("dummy") is True
        and best.get("frame_type") == "dummy"
        and int(best.get("expected_frame_len", 0)) == DUMMY_FRAME_LEN
        and best.get("next_sof") is True
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    norme={standard} modcod={name} "
        f"dummy={best.get('dummy')} len={best.get('expected_frame_len')} "
        f"next_sof={best.get('next_sof')}"
    )
    return ok


def check_normal_qpsk14_not_dummy() -> bool:
    print("\n=== Détecteur : QPSK 1/4 normale non dummy ===")
    frame = _normal_qpsk14_frame()
    stream = np.tile(frame, 2)
    detector = DVB_Detector(pfa=1e-6)
    standard, name, pilots, debug = detector.detect(iq_complex=stream)
    best = debug.get("best") or {}
    expected = frame_length("S2", 1, False, "NORMAL")
    ok = (
        standard == "DVB-S2"
        and name == "QPSK 1/4"
        and best.get("dummy") is False
        and int(best.get("expected_frame_len", 0)) == int(expected)
        and best.get("next_sof") is True
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    norme={standard} modcod={name} "
        f"dummy={best.get('dummy')} len={best.get('expected_frame_len')} "
        f"next_sof={best.get('next_sof')}"
    )
    return ok


def check_detect_one_fields() -> bool:
    print("\n=== detect_one : champs dummy ===")
    stream = np.tile(_dummy_frame(), 3)
    detector = DVB_Detector(pfa=1e-6)
    result = Dvb.detect_one(detector, stream)
    ok = (
        result.get("detected") is True
        and result.get("dummy") is True
        and result.get("frame_type") == "dummy"
        and result.get("modcod") == "DUMMY"
        and result.get("modulation") is None
        and result.get("fec_type") == "DUMMY"
        and int(result.get("expected_frame_len", 0)) == DUMMY_FRAME_LEN
        and int(result.get("n_frames", 0)) == 3
        and int(result.get("n_dummy_frames", 0)) == 3
        and abs(float(result.get("dummy_frame_ratio", -1.0)) - 1.0) < 1e-12
        and result.get("null_packet_ratio") is None
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    detected={result.get('detected')} "
        f"dummy={result.get('dummy')} modcod={result.get('modcod')} "
        f"modulation={result.get('modulation')} "
        f"len={result.get('expected_frame_len')} "
        f"dummy_frames={result.get('n_dummy_frames')}/"
        f"{result.get('n_frames')} "
        f"ratio={result.get('dummy_frame_ratio')}"
    )
    return ok


def check_integration() -> bool:
    print("\n=== Intégration detect_carriers_dvb ===")
    directory = tempfile.mkdtemp(prefix="dvb_dummy_")
    symbols_dir = os.path.join(directory, "symbols")
    os.makedirs(symbols_dir, exist_ok=True)
    stream = np.tile(_dummy_frame(), 3)
    stream.astype(np.complex64).tofile(
        os.path.join(symbols_dir, "carrier_00.iq")
    )
    data: Dict[str, Any] = {
        "source": {"f0_hz": 0.0, "sample_rate_hz": 1.0e6},
        "carriers": [{
            "id": 0,
            "measured_modulation": "QPSK",
            "measured_symbol_rate_hz": 1.0e6,
            "demodulation": {"symbols_file": "symbols/carrier_00.iq"},
        }],
    }
    carriers, metadata = Dvb.detect_carriers_dvb(
        data, directory, progress=False, dvbs=False
    )
    carrier = carriers[0]
    ok = (
        carrier.get("is_dvb") is True
        and carrier.get("dvb_dummy") is True
        and carrier.get("dvb_frame_type") == "dummy"
        and carrier.get("dvb_modcod") == "DUMMY"
        and int(carrier.get("dvb_frame_len", 0)) == DUMMY_FRAME_LEN
        and carrier.get("measured_modulation") == "QPSK"
        and int(metadata.get("n_dummy", 0)) == 1
        and int(carrier.get("dvb_n_dummy_frames", -1)) == 3
        and abs(float(carrier.get("dvb_dummy_frame_ratio", -1.0)) - 1.0) < 1e-12
        and carrier.get("dvb_null_packet_ratio") is None
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    is_dvb={carrier.get('is_dvb')} "
        f"dummy={carrier.get('dvb_dummy')} "
        f"modcod={carrier.get('dvb_modcod')} "
        f"len={carrier.get('dvb_frame_len')} "
        f"mod_mesurée={carrier.get('measured_modulation')} "
        f"n_dummy={metadata.get('n_dummy')} "
        f"dummy_frames={carrier.get('dvb_n_dummy_frames')}/"
        f"{carrier.get('dvb_n_frames')} "
        f"ratio={carrier.get('dvb_dummy_frame_ratio')}"
    )
    return ok


def check_mixed_modulation_fallback() -> bool:
    """Démodulation de repli + mise à jour du libellé par les PLS DVB."""
    import demodulate as Dem
    import dvb_detect as DV

    cases = [
        (
            {"measured_modulation": "16APSK"},
            ("16APSK", False, None, "16APSK"),
        ),
        (
            {"measured_modulation": "?",
             "analysis": {"modulation_constellation": "16APSK"}},
            ("16APSK", True, "analysis_constellation", "?"),
        ),
        (
            {"measured_modulation": "?",
             "analysis": {"modulation_candidates": [
                 {"modulation": "8PSK"}
             ]}},
            ("8PSK", True, "analysis_candidates", "?"),
        ),
        (
            {"measured_modulation": "?", "analysis": {}},
            ("QPSK", True, "default_qpsk", "?"),
        ),
    ]
    fallback_ok = all(
        Dem.select_demodulation_modulation(carrier) == expected
        for carrier, expected in cases
    )

    carrier = {
        "measured_modulation": "?",
        "modulation_label": "?",
        "analysis": {
            "modulation": "?",
            "modulation_label": "?",
            "modulation_blind": "?",
            "modulation_source": "rejected",
            "rolloff_raw": 0.20,
        },
    }
    result = {
        "detected": True,
        "standard": "DVB-S2",
        "modulation": "16APSK",
        "dummy": False,
    }
    DV._reconcile_dvb_with_analysis(carrier, result, True)
    label_ok = (
        carrier.get("measured_modulation") == "16APSK"
        and carrier.get("modulation_label") == "16APSK"
        and carrier.get("modulation_source") == "dvb_pls"
        and carrier.get("analysis", {}).get("modulation_label") == "16APSK"
        and carrier.get("analysis", {}).get("modulation_blind") == "?"
    )
    ok = fallback_ok and label_ok
    print(
        f"  {'OK' if ok else 'ÉCHEC'}    repli modulation={fallback_ok} "
        f"(constellation/candidats/QPSK), libellé PLS={label_ok}"
    )
    return ok


def main() -> int:
    print("=" * 74)
    print("test_dvb_dummy.py — trames dummy DVB-S2")
    print("=" * 74)
    checks = [
        ("détecteur dummy", check_detector_dummy()),
        ("QPSK 1/4 normale", check_normal_qpsk14_not_dummy()),
        ("champs detect_one", check_detect_one_fields()),
        ("intégration", check_integration()),
        ("repli modulation mixte", check_mixed_modulation_fallback()),
    ]
    failures = [name for name, ok in checks if not ok]
    print("\n" + "=" * 74)
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : trames dummy DVB-S2 détectées et distinguées.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
