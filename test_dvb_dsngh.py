#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_dvb_dsngh.py
=================

Validation de l'identification DVB-DSNG (ETSI EN 301 210) :

- 8PSK 2/3, 5/6, 8/9 ;
- 16QAM 3/4, 7/8.

Un flux MPEG-TS est embrouillé, codé RS(204,188), entrelacé puis encodé
selon les tables 3 et 4 de l'EN 301 210 (treillis pragmatique).  Le
détecteur ``detecteur_dsngh`` doit retrouver la modulation, le rendement,
l'orientation I/Q et restituer les paquets TS.
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, Tuple

import numpy as np

import detecteur_dsngh as S
import simulateur_dvbs as SD

MODES = ("8PSK 2/3", "8PSK 5/6", "8PSK 8/9", "16QAM 3/4", "16QAM 7/8")


def _mode_by_key(key: str) -> S._Mode:
    for mode in S._MODES:
        if f"{mode.modulation} {mode.code_rate}" == key:
            return mode
    raise KeyError(key)


def _build_interleaved_stream(seed: int = 42) -> bytes:
    """MPEG-TS -> embrouillage -> RS -> entrelacement (émission DVB-S)."""
    rng = np.random.default_rng(seed)
    ts = SD.generate_ts_packets_rng(rng, num_frames=4)
    scrambled = SD.dvbs_scramble(ts)
    rs = SD.rs_encode(scrambled)
    return SD.convolutional_interleave(
        rs, flush=True, fill_rng=np.random.default_rng(seed + 1)
    )


def _encode_mode(interleaved: bytes, mode_key: str) -> np.ndarray:
    """Encode un flux d'octets entrelacés en symboles DVB-DSNG."""
    mode = _mode_by_key(mode_key)
    nb = len(mode.group_bytes)
    n_groups = len(interleaved) // nb
    raw = np.frombuffer(
        interleaved[: n_groups * nb], dtype=np.uint8
    ).reshape(n_groups, nb)
    bits = np.unpackbits(raw[:, :, None], axis=2)  # (ng, nb, 8) MSB d'abord
    bmap: Dict[str, np.ndarray] = {
        name: bits[:, i, :]
        for i, name in enumerate(mode.group_bytes)
    }

    def bit(name: str, p: int) -> np.ndarray:
        return bmap[name][:, 7 - p]

    if mode.modulation == "16QAM" and mode.code_rate == "7/8":
        e_bits = np.concatenate(
            [bmap["A"], bmap["F"], bmap["H"]], axis=1
        )
    else:
        e_bits = bmap["A"]

    coded_flat = SD.puncture(
        SD.conv_encode_bits(e_bits.reshape(-1).astype(np.uint8)),
        mode.inner_rate,
    )
    n_coded = mode.group_symbols * mode.coded_bits_per_symbol
    coded = coded_flat[: n_groups * n_coded].reshape(n_groups, n_coded)

    if mode.modulation == "8PSK" and mode.code_rate == "2/3":
        ne1 = bmap["B"]
        u1 = ne1
        c1 = coded[:, 0::2]
        c2 = coded[:, 1::2]
        lut = np.zeros(8, dtype=np.uint8)
        for k, (lu1, lc2, lc1) in enumerate(S._LABELS_8PSK23):
            lut[4 * int(lu1) + 2 * int(lc2) + int(lc1)] = k
        index = lut[(u1 << 2) | (c2 << 1) | c1]
        symbols = S._PSK8_POINTS[index]
    elif mode.modulation == "8PSK" and mode.code_rate == "5/6":
        ne4 = np.stack([bit("B", 7), bit("B", 3), bit("D", 7), bit("D", 3),
                        bit("F", 7), bit("F", 3), bit("G", 7), bit("G", 3)], axis=1)
        ne3 = np.stack([bit("B", 6), bit("B", 2), bit("D", 6), bit("D", 2),
                        bit("F", 6), bit("F", 2), bit("G", 6), bit("G", 2)], axis=1)
        ne2 = np.stack([bit("B", 5), bit("B", 1), bit("D", 5), bit("D", 1),
                        bit("F", 5), bit("F", 1), bit("G", 5), bit("G", 1)], axis=1)
        ne1 = np.stack([bit("B", 4), bit("B", 0), bit("D", 4), bit("D", 0),
                        bit("F", 4), bit("F", 0), bit("G", 4), bit("G", 0)], axis=1)
        u2 = np.empty((n_groups, 16), dtype=np.uint8)
        u1 = np.empty((n_groups, 16), dtype=np.uint8)
        c1 = np.empty((n_groups, 16), dtype=np.uint8)
        u2[:, 0::2] = ne4
        u1[:, 0::2] = ne3
        u2[:, 1::2] = ne2
        u1[:, 1::2] = ne1
        c1[:] = coded
        index = (u2 << 2) | (u1 << 1) | c1
        symbols = S._PSK8_POINTS[index]
    elif mode.modulation == "8PSK" and mode.code_rate == "8/9":
        ne6 = np.stack([bit("B", 7), bit("B", 1), bit("F", 7), bit("F", 5)], axis=1)
        ne5 = np.stack([bit("B", 6), bit("B", 0), bit("F", 6), bit("F", 4)], axis=1)
        ne4 = np.stack([bit("B", 5), bit("D", 7), bit("D", 3), bit("F", 3)], axis=1)
        ne3 = np.stack([bit("B", 4), bit("D", 6), bit("D", 2), bit("F", 2)], axis=1)
        ne2 = np.stack([bit("B", 3), bit("D", 5), bit("D", 1), bit("F", 1)], axis=1)
        ne1 = np.stack([bit("B", 2), bit("D", 4), bit("D", 0), bit("F", 0)], axis=1)
        u2 = np.empty((n_groups, 12), dtype=np.uint8)
        u1 = np.empty((n_groups, 12), dtype=np.uint8)
        c1 = np.empty((n_groups, 12), dtype=np.uint8)
        u2[:, 0::3] = ne6
        u1[:, 0::3] = ne5
        u2[:, 1::3] = ne4
        u1[:, 1::3] = ne3
        u2[:, 2::3] = ne2
        u1[:, 2::3] = ne1
        c1[:] = coded
        index = (u2 << 2) | (u1 << 1) | c1
        symbols = S._PSK8_POINTS[index]
    elif mode.modulation == "16QAM" and mode.code_rate == "3/4":
        ne1 = np.stack([bit("B", 6), bit("B", 4), bit("B", 2), bit("B", 0),
                        bit("D", 6), bit("D", 4), bit("D", 2), bit("D", 0)], axis=1)
        ne2 = np.stack([bit("B", 7), bit("B", 5), bit("B", 3), bit("B", 1),
                        bit("D", 7), bit("D", 5), bit("D", 3), bit("D", 1)], axis=1)
        u1 = ne1
        u2 = ne2
        c1 = coded[:, 0::2]
        c2 = coded[:, 1::2]
        levels = np.array([3.0, 1.0, -1.0, -3.0]) / np.sqrt(10.0)
        real = levels[(u1 << 1) | c1]
        imag = levels[(u2 << 1) | c2]
        symbols = real + 1j * imag
    elif mode.modulation == "16QAM" and mode.code_rate == "7/8":
        ne4 = np.stack([bit("B", 7), bit("B", 3), bit("D", 7), bit("D", 3),
                        bit("G", 7), bit("G", 3), bit("L", 7), bit("L", 3)], axis=1)
        ne3 = np.stack([bit("B", 6), bit("B", 2), bit("D", 6), bit("D", 2),
                        bit("G", 6), bit("G", 2), bit("L", 6), bit("L", 2)], axis=1)
        ne2 = np.stack([bit("B", 5), bit("B", 1), bit("D", 5), bit("D", 1),
                        bit("G", 5), bit("G", 1), bit("L", 5), bit("L", 1)], axis=1)
        ne1 = np.stack([bit("B", 4), bit("B", 0), bit("D", 4), bit("D", 0),
                        bit("G", 4), bit("G", 0), bit("L", 4), bit("L", 0)], axis=1)
        u2 = np.empty((n_groups, 16), dtype=np.uint8)
        u1 = np.empty((n_groups, 16), dtype=np.uint8)
        c1 = np.empty((n_groups, 16), dtype=np.uint8)
        c2 = np.empty((n_groups, 16), dtype=np.uint8)
        u2[:, 0::2] = ne4
        u1[:, 0::2] = ne3
        u2[:, 1::2] = ne2
        u1[:, 1::2] = ne1
        c1[:, 0::2] = coded[:, 0::4]
        c2[:, 0::2] = coded[:, 1::4]
        c1[:, 1::2] = coded[:, 2::4]
        c2[:, 1::2] = coded[:, 3::4]
        levels = np.array([3.0, 1.0, -1.0, -3.0]) / np.sqrt(10.0)
        real = levels[(u1 << 1) | c1]
        imag = levels[(u2 << 1) | c2]
        symbols = real + 1j * imag
    else:
        raise ValueError(mode_key)

    flat = symbols.reshape(-1).astype(np.complex128)

    # Le démodulateur du projet aligne la constellation sur sa grille :
    # 8PSK à 0° + k*45° (décalage de -22,5° par rapport à la norme), 16QAM
    # sur la grille carrée, avec une ambiguïté de phase arbitraire.
    if mode.modulation == "8PSK":
        flat = flat * np.exp(1j * np.deg2rad(-22.5 + 45.0))
    else:
        flat = flat * np.exp(1j * np.deg2rad(180.0))
    return flat


def check_mode(mode_key: str) -> bool:
    interleaved = _build_interleaved_stream(seed=100 + MODES.index(mode_key))
    symbols = _encode_mode(interleaved, mode_key)
    modulation = mode_key.split()[0]
    result = S.detect_symbols(
        symbols, modulation=modulation, verbose=False, screening=True
    )
    ok = (
        result.is_dsngh
        and result.modulation == modulation
        and result.code_rate == mode_key.split()[1]
        and result.ts_bytes is not None
        and len(result.ts_bytes) >= 188 * 5
        and all(
            result.ts_bytes[i * 188] == 0x47
            for i in range(min(5, len(result.ts_bytes) // 188))
        )
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC':5s} {mode_key:10s} "
        f"détecté={result.modulation} {result.code_rate}, "
        f"rot={result.rotation_deg}, inv={result.iq_inverted}, "
        f"RS={result.rs_packets_ok}, "
        f"TS={0 if result.ts_bytes is None else len(result.ts_bytes) // 188}"
    )
    return ok


def check_qpsk_fallback_skip() -> bool:
    """Le repli DVB-DSNG QPSK ne doit pas rejouer un DVB-S déjà échoué."""
    import dvb_detect as DV

    rng = np.random.default_rng(7)
    symbols = (
        rng.standard_normal(20000) + 1j * rng.standard_normal(20000)
    ).astype(np.complex64)
    with tempfile.TemporaryDirectory(prefix="dsngh_fallback_") as tmp:
        symbols_dir = os.path.join(tmp, "symbols")
        os.makedirs(symbols_dir)
        symbols.tofile(os.path.join(symbols_dir, "carrier_00.iq"))
        data = {
            "carriers": [{
                "id": 0,
                "measured_modulation": "QPSK",
                "demodulation": {
                    "symbols_file": "symbols/carrier_00.iq",
                },
            }]
        }
        calls = {"dvbs": 0, "dsngh": 0}
        original = (
            DV.detect_one, DV.detect_dvbs_one, DV.detect_dsngh_one
        )

        def fake_detect_one(detector, syms, max_candidates=None):
            return DV._empty_result("aucun PLS valide")

        def fake_dvbs(syms):
            calls["dvbs"] += 1
            return DV._empty_result("aucune structure DVB-S valide")

        def fake_dsngh(syms, modulation):
            calls["dsngh"] += 1
            return DV._empty_result("aucune structure DVB-DSNG valide")

        try:
            DV.detect_one = fake_detect_one
            DV.detect_dvbs_one = fake_dvbs
            DV.detect_dsngh_one = fake_dsngh
            DV.detect_carriers_dvb(
                data, tmp, jobs=1, progress=False,
                ts_dir=os.path.join(tmp, "ts"),
                frames_dir=os.path.join(tmp, "frames"),
            )
            skipped_ok = calls["dvbs"] == 1 and calls["dsngh"] == 0

            calls["dvbs"] = 0
            calls["dsngh"] = 0
            DV.detect_carriers_dvb(
                data, tmp, jobs=1, progress=False, dvbs=False,
                ts_dir=os.path.join(tmp, "ts"),
                frames_dir=os.path.join(tmp, "frames"),
            )
            no_dvbs_ok = calls["dvbs"] == 0 and calls["dsngh"] == 1
        finally:
            DV.detect_one, DV.detect_dvbs_one, DV.detect_dsngh_one = original

    ok = skipped_ok and no_dvbs_ok
    print(
        f"  {'OK' if ok else 'ÉCHEC':5s} repli QPSK : "
        f"DVB-S échoué => DVB-DSNG non rejoué ({skipped_ok}), "
        f"--no-dvbs => DVB-DSNG tenté ({no_dvbs_ok})"
    )
    return ok


def main() -> int:
    print("=" * 74)
    print("test_dvb_dsngh.py — identification DVB-DSNG (EN 301 210)")
    print("=" * 74)
    print("\n=== Encodage/décodage des modes DVB-DSNG ===")
    failures = []
    for mode_key in MODES:
        if not check_mode(mode_key):
            failures.append(mode_key)
    print("\n=== Ordre de repli DVB-S / DVB-DSNG QPSK ===")
    if not check_qpsk_fallback_skip():
        failures.append("repli QPSK")
    print()
    if failures:
        print(f"RÉSULTAT : {len(failures)} échec(s) — {', '.join(failures)}")
        return 1
    print("RÉSULTAT : modes DVB-DSNG 8PSK et 16QAM identifiés et décodés.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
