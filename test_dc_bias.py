#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_dc_bias.py
===============

Banc de test des composantes continues indésirables du simulateur.

Objectifs
---------
1. Vérifier que l'entrelaceur DVB-S ne génère plus la longue suite de
   symboles identiques (raie DC) due aux FIFO vides au démarrage, y compris
   à durée courte (0,1 s) où la queue de flush de l'entrelaceur pourrait
   entrer dans la fenêtre livrée.
2. Vérifier que le SOF/PLS DVB-S2/S2X ne produit pas de raie significative,
   avec ou sans pilotes.  Les symboles de pilote sont aléatoires (comme le
   payload) : la représentativité du simulateur se limite au SOF, au PLS, à
   la modulation de payload et à la longueur de trame.
3. Vérifier que le prélèvement SRRC intervient après stimulation du FIR.
4. Vérifier que le détecteur DVB-S reste capable de retrouver l'alignement
   bits/octets lorsque le flux démodulé commence sur un symbole arbitraire,
   y compris lorsque l'orientation I/Q est inversée (symboles conjugués).

Exécution :
    python3 test_dc_bias.py
"""

from __future__ import annotations

from fractions import Fraction
from typing import Tuple

import numpy as np
from scipy.signal import welch

import detecteur_dvbs as D
import transponder as T

FS = 40.0e6
DURATION = 0.5
SYMBOL_RATE = 1.0e6
ROLLOFF = 0.20
CARRIER_FREQ = 5.0e6
ALPHA = ROLLOFF


def _line_to_plateau(y: np.ndarray) -> float:
    """Rapport (dB) du bin au centre de la porteuse au plateau SRRC."""
    n = len(y)
    idx = np.arange(n, dtype=np.float64)
    shifted = y * np.exp(1j * 2.0 * np.pi * CARRIER_FREQ * idx / FS)
    f, p = welch(
        shifted, fs=FS, nperseg=16384, return_onesided=False,
        noverlap=8192,
    )
    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p)
    k = int(np.argmin(np.abs(f - CARRIER_FREQ)))
    plateau = float(np.median(p[np.abs(f - CARRIER_FREQ) < 0.3e6]))
    return float(10.0 * np.log10(max(p[k], 1e-30) / plateau))


def _carrier(
    dvbs_rate: str, seed: int, duration: float = DURATION
) -> np.ndarray:
    y, _ = T.generate_carrier(
        np.random.default_rng(seed),
        SYMBOL_RATE,
        ROLLOFF,
        "QPSK",
        FS,
        duration,
        dvbs_spec={
            "code_rate": dvbs_rate,
            "bit_shift": seed % 8,
            "phase_deg": 0.0,
        },
    )
    return y


def _check_dvbs_rates(
    title: str, duration: float, mean_limit: float, line_limit: float
) -> bool:
    print(f"\n=== {title} ===")
    ok = True
    for rate in ("1/2", "2/3", "3/4", "5/6", "6/7", "7/8"):
        means = []
        lines = []
        for seed in (0, 1):
            y = _carrier(rate, seed, duration=duration)
            means.append(float(abs(np.mean(y))))
            lines.append(_line_to_plateau(y))
        max_mean = max(means)
        max_line = max(lines)
        state = (
            "OK"
            if max_mean < mean_limit and max_line < line_limit
            else "ÉCHEC"
        )
        if state != "OK":
            ok = False
        print(
            f"  {state:5s} rendement {rate:4s} : "
            f"|moyenne| max={max_mean:.5f}, "
            f"raie/plateau max={max_line:+.2f} dB"
        )
    return ok


def check_dvbs_dc() -> bool:
    return _check_dvbs_rates(
        "DVB-S : biais DC après amorçage de l'entrelaceur",
        DURATION, 4e-3, 2.0,
    )


def check_dvbs_short_duration() -> bool:
    """À 0,1 s, la queue de flush de l'entrelaceur ne doit pas entrer."""
    return _check_dvbs_rates(
        "DVB-S : durée courte 0,1 s (queue de flush exclue)",
        0.1, 4e-3, 2.0,
    )


def _dvb2_candidate(modulation: str, standard: str):
    candidates = T.dvb_modcod_candidates(T.MODULATIONS, (standard,))
    for candidate in candidates:
        if candidate["modulation"] == modulation:
            return candidate
    raise RuntimeError(f"Aucun MODCOD {standard} {modulation}")


def _dvb2_carrier(modulation: str, standard: str, pilots: int) -> np.ndarray:
    pick = _dvb2_candidate(modulation, standard)
    spec = {
        "standard": pick["standard"],
        "modcod": pick["modcod"],
        "modcod_name": pick["modcod_name"],
        "modulation": pick["modulation"],
        "bits_per_symbol": pick["bits_per_symbol"],
        "pilots": pilots,
        "frame_type": pick["frame_type"],
    }
    y, _ = T.generate_carrier(
        np.random.default_rng(3),
        SYMBOL_RATE,
        ROLLOFF,
        modulation,
        FS,
        DURATION,
        dvb_spec=spec,
    )
    return y


def check_dvb2_dc() -> bool:
    print("\n=== DVB-S2/S2X : SOF/PLS, avec et sans pilotes ===")
    ok = True
    for modulation, standard in (
        ("QPSK", "S2"), ("8PSK", "S2"), ("16APSK", "S2X"), ("32APSK", "S2X"),
        ("8APSK", "S2X"), ("64APSK", "S2X"),
    ):
        for pilots in (0, 1):
            y = _dvb2_carrier(modulation, standard, pilots=pilots)
            mean = float(abs(np.mean(y)))
            line = _line_to_plateau(y)
            state = "OK" if mean < 3e-3 and line < 1.0 else "ÉCHEC"
            if state != "OK":
                ok = False
            print(
                f"  {state:5s} {standard} {modulation:7s} P{pilots} : "
                f"|moyenne|={mean:.5f}, raie/plateau={line:+.2f} dB"
            )
    return ok


def check_srrc_window() -> bool:
    """Vérifie que le prélèvement commence après le transitoire du FIR."""
    print("\n=== SRRC : prélèvement après stimulation du FIR ===")
    ok = True
    span = T.SRRC_SPAN
    sps = T.GEN_SPS
    h = T.srrc_taps(sps, span, ALPHA)
    # Après compensation du retard de groupe, le transitoire d'entrée
    # restant vaut environ (len(h)-1)/2 échantillons à fs_gen.
    transient_sym = ((len(h) - 1) / 2.0) / sps
    for rate in (0.5e6, 1.0e6, 4.0e6):
        n_sym = int(np.ceil(DURATION * rate)) + 2 * span
        n_samples = int(round(DURATION * FS))
        fs_gen = rate * sps
        ratio = T._fraction_ratio(FS / fs_gen)
        after = ((n_sym - 1) * sps + len(h)) - (len(h) - 1) // 2
        n_res = after * ratio.numerator // ratio.denominator
        start = max(0, (n_res - n_samples) // 2)
        start_sym = start / (FS / rate)
        state = "OK" if start_sym >= transient_sym else "ÉCHEC"
        if state != "OK":
            ok = False
        print(
            f"  {state:5s} Rs={rate/1e6:.2f} MHz : début={start_sym:6.1f} "
            f"symboles, transitoire≈{transient_sym:4.1f} symboles"
        )
    return ok


def check_dvbs_detection_with_offset() -> bool:
    """Le détecteur doit retrouver un DVB-S commençant sur un symbole quelconque."""
    print("\n=== DVB-S : détection avec décalage de symboles ===")
    ok = True
    for rate in ("1/2", "2/3", "3/4", "5/6", "6/7", "7/8"):
        spec = {
            "code_rate": rate,
            "bit_shift": 1,
            "phase_deg": 0.0,
        }
        base = T.build_dvbs_symbol_sequence(
            np.random.default_rng(12), 150_000, spec
        )
        for drop in (1, 3, 7):
            shifted = base[drop:drop + 140_000]
            result = D.detect_symbols(
                shifted, verbose=False, screening=True
            )
            state = (
                "OK"
                if result.is_dvbs and result.code_rate == rate
                else "ÉCHEC"
            )
            if state != "OK":
                ok = False
            print(
                f"  {state:5s} rendement {rate:4s}, décalage {drop} symbole(s) "
                f"-> détecté={result.code_rate}, score={result.score}"
            )
    return ok


def check_dvbs_detection_iq_inverted() -> bool:
    """Le détecteur doit reconnaître un DVB-S dont l'orientation I/Q est inversée.

    C'est le cas d'un signal réel dont le spectre est inversé ou dont le
    modem utilise la convention I/Q opposée : les symboles reçus sont les
    conjugués de ceux du simulateur.
    """
    print("\n=== DVB-S : orientation I/Q inversée (symboles conjugués) ===")
    ok = True
    inverted_12 = None
    for rate in ("1/2", "2/3", "3/4", "5/6", "6/7", "7/8"):
        spec = {
            "code_rate": rate,
            "bit_shift": 3,
            "phase_deg": 0.0,
        }
        base = T.build_dvbs_symbol_sequence(
            np.random.default_rng(21), 150_000, spec
        )
        inverted = np.conj(base)
        result = D.detect_symbols(
            inverted, verbose=False, screening=True
        )
        state = (
            "OK"
            if (
                result.is_dvbs
                and result.code_rate == rate
                and result.iq_inverted is True
            )
            else "ÉCHEC"
        )
        if state != "OK":
            ok = False
        print(
            f"  {state:5s} rendement {rate:4s} : "
            f"détecté={result.code_rate}, "
            f"iq_inverted={result.iq_inverted}, score={result.score}"
        )
        if rate == "1/2":
            inverted_12 = inverted

    # Vérifie la propagation des champs dans l'adaptateur de la chaîne.
    if inverted_12 is not None:
        import dvb_detect

        chain = dvb_detect.detect_dvbs_one(inverted_12)
        chain_ok = (
            chain.get("detected") is True
            and chain.get("standard") == "DVB-S"
            and chain.get("modcod") == "QPSK 1/2"
            and chain.get("iq_inverted") is True
            and int(chain.get("n_ts_packets", 0)) > 0
            and chain.get("n_null_packets") is not None
            and chain.get("null_packet_ratio") is not None
            and 0.0 <= float(chain.get("null_packet_ratio", -1.0)) <= 1.0
            and chain.get("dummy_frame_ratio") is None
        )
        if not chain_ok:
            ok = False
        print(
            f"  {'OK' if chain_ok else 'ÉCHEC':5s} chaîne dvb_detect : "
            f"standard={chain.get('standard')}, "
            f"modcod={chain.get('modcod')}, "
            f"iq_inverted={chain.get('iq_inverted')}, "
            f"TS={chain.get('n_ts_packets')} paquets, "
            f"null={chain.get('n_null_packets')} "
            f"({chain.get('null_packet_ratio')})"
        )

        # Le rendement QPSK 6/7 (extension DVB-DSNG / DVB-S/DSNG) doit être
        # identifié comme DVB-DSNG, pas comme DVB-S.
        base_67 = T.build_dvbs_symbol_sequence(
            np.random.default_rng(23),
            150_000,
            {"code_rate": "6/7", "bit_shift": 3, "phase_deg": 0.0},
        )
        chain_67 = dvb_detect.detect_dvbs_one(np.conj(base_67))
        chain_67_ok = (
            chain_67.get("detected") is True
            and chain_67.get("standard") == "DVB-DSNG"
            and chain_67.get("modcod") == "QPSK 6/7"
            and chain_67.get("iq_inverted") is True
            and int(chain_67.get("n_ts_packets", 0)) > 0
        )
        if not chain_67_ok:
            ok = False
        print(
            f"  {'OK' if chain_67_ok else 'ÉCHEC':5s} chaîne DVB-DSNG 6/7 : "
            f"standard={chain_67.get('standard')}, "
            f"modcod={chain_67.get('modcod')}, "
            f"iq_inverted={chain_67.get('iq_inverted')}, "
            f"TS={chain_67.get('n_ts_packets')} paquets"
        )
    return ok


def check_ts_null_packet_ratio() -> bool:
    """Vérifie le ratio de null packets TS (PID = 0x1FFF)."""
    print("\n=== MPEG-TS : ratio de null packets (PID 0x1FFF) ===")
    import dvb_detect

    def packet(pid: int, sync: int = 0x47) -> bytes:
        return bytes([
            sync, (pid >> 8) & 0x1F, pid & 0xFF, 0x10,
        ]) + bytes(184)

    # 2 paquets nuls sur 5 paquets décodés ; un paquet sans sync 0x47 avec
    # PID 0x1FFF ne doit pas être compté comme un null packet valide.
    ts = b"".join([
        packet(0x0100),
        packet(0x1FFF),
        packet(0x0200),
        packet(0x1FFF, sync=0x00),
        packet(0x1FFF),
        packet(0x0300),
    ])
    n_packets, n_null, ratio = dvb_detect._ts_null_packet_stats(ts)
    ok = (
        n_packets == 6
        and n_null == 2
        and ratio is not None
        and abs(ratio - (2.0 / 6.0)) < 1e-12
        and dvb_detect._ts_null_packet_stats(None) == (0, 0, None)
    )
    print(
        f"  {'OK' if ok else 'ÉCHEC':5s} null packets : "
        f"{n_null}/{n_packets} = {ratio}"
    )
    return ok


def check_energy_dispersal_standard() -> bool:
    """Vecteur de référence energy dispersal DVB-S (EN 300 421)."""
    print("\n=== DVB-S : energy dispersal conforme EN 300 421 ===")
    import detecteur_dvbs as DD
    import simulateur_dvbs as SD

    null_packet = bytes([0x47, 0x1F, 0xFF, 0x10]) + bytes(184)
    stream = null_packet * 8
    scrambled = SD.dvbs_scramble(stream)
    expected_headers = [
        "b81c0918", "4780b253", "4702d15e", "4733eff8",
        "4705ef4c", "47c14bd7", "474fbcf1", "4737f5e0",
    ]
    headers = [
        scrambled[k * 188:k * 188 + 4].hex() for k in range(8)
    ]
    descrambled = DD.dvbs_descramble(scrambled)
    ok = headers == expected_headers and descrambled == stream
    print(
        f"  {'OK' if ok else 'ÉCHEC':5s} premier paquet scramblé="
        f"{headers[0]} (attendu {expected_headers[0]}), "
        f"inverse={'OK' if descrambled == stream else 'ÉCHEC'}"
    )
    return ok


def main() -> int:
    checks = [
        check_dvbs_dc(),
        check_dvbs_short_duration(),
        check_dvb2_dc(),
        check_srrc_window(),
        check_dvbs_detection_with_offset(),
        check_dvbs_detection_iq_inverted(),
        check_ts_null_packet_ratio(),
        check_energy_dispersal_standard(),
    ]
    print()
    if all(checks):
        print("RÉSULTAT : biais DC et transitoire SRRC conformes.")
        return 0
    print("RÉSULTAT : au moins un contrôle est en échec.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
