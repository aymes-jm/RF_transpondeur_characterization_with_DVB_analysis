#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_rolloff.py
===============

Banc de test du roll-off jusqu'à 0,40.

Objectifs
---------
1. Vérifier que le simulateur génère et annonce des roll-offs de 0,05 à
   0,40, et que la bande occupée vaut bien ``Rs * (1 + rolloff)``.
2. Vérifier que ``analyze.py`` estime correctement le roll-off publié et le
   roll-off brut pour toute la plage, y compris 0,35 et 0,40.
3. Vérifier la classification QPSK/OQPSK/16APSK à roll-off 0,40.
4. Vérifier la chaîne complète detect → channelize → analyze sur une
   porteuse QPSK à roll-off 0,40, y compris le filtre de canal.

Exécution :
    python3 test_rolloff.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from typing import Any, Dict, Tuple

import numpy as np

import acquisition as Q
import analyze as An
import channelize as C
import detect as D
import transponder as T

FS = 4.0e6
SYMBOL_RATE = 1.0e6
DURATION = 0.5
SNR_DB = 20.0

# Valeurs balayées pour la mesure ; 0,40 est la nouvelle borne.
CHECK_ALPHAS = (0.05, 0.15, 0.25, 0.30, 0.35, 0.40)


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _run_quiet(func, *args, **kwargs) -> Tuple[Any, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = func(*args, **kwargs)
    return result, out.getvalue(), err.getvalue()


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


def _noisy_carrier(
    alpha: float, modulation: str = "QPSK", seed: int = 7
) -> np.ndarray:
    """Porteuse SRRC à bande de base plus un bruit complexe à 20 dB."""
    y, _ = T.generate_carrier(
        np.random.default_rng(seed),
        SYMBOL_RATE,
        alpha,
        modulation,
        FS,
        DURATION,
    )
    power = float(np.mean(np.abs(y) ** 2))
    noise_var = power / (10.0 ** (SNR_DB / 10.0))
    rng = np.random.default_rng(1234)
    noise = (
        rng.standard_normal(y.size) + 1j * rng.standard_normal(y.size)
    ) * np.sqrt(noise_var / 2.0)
    return y + noise


def _analyze_written_carrier(
    directory: str, y: np.ndarray, alpha: float, name: str
) -> Dict[str, Any]:
    """Écrit un canal et l'analyse avec ``analyze.analyze_carrier``."""
    filename = f"{name}.bin"
    Q.write_iq_file(
        os.path.join(directory, filename), y, Q.FORMAT_FLOAT32
    )
    carrier = {
        "id": 0,
        "iq_file": filename,
        "iq_sample_rate_hz": FS,
        "bandwidth_hz": SYMBOL_RATE * (1.0 + alpha) * 1.10,
        "iq_format": Q.FORMAT_FLOAT32,
        "iq_scale": 1.0,
        "iq_full_scale": 1.0,
        "snr_db": SNR_DB,
    }
    return An.analyze_carrier(carrier, directory)


# ---------------------------------------------------------------------------
# 1. Constantes et cohérence du simulateur
# ---------------------------------------------------------------------------

def check_constants() -> bool:
    print("\n=== roll-off : constantes ===")
    ok = True

    state = (
        "OK"
        if T.MAX_ROLLOFF_FOR_BW == 0.40 and T.ROLLOFFS[-1] == 0.40
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} simulateur        : max={T.MAX_ROLLOFF_FOR_BW:.2f}, "
        f"jeu={T.ROLLOFFS}"
    )

    state = (
        "OK"
        if An.ROLLOFFS[-1] == 0.40 and An.ROLLOFF_MAX >= 0.40
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} analyse           : jeu max={An.ROLLOFFS[-1]:.2f}, "
        f"recherche brute max={An.ROLLOFF_MAX:.2f}"
    )

    state = (
        "OK"
        if T.DVB_ROLLOFFS == (0.20, 0.25, 0.35)
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(f"  {state:5s} DVB normalisé     : {T.DVB_ROLLOFFS}")

    state = (
        "OK"
        if T.DEFAULT_MIN_SYMBOL_RATE_KBDAUD == 71.4
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} débit min défaut  : "
        f"{T.DEFAULT_MIN_SYMBOL_RATE_KBDAUD:.1f} kBd"
    )

    return ok


def check_simulator_layout() -> bool:
    print("\n=== roll-off : génération et bande occupée ===")
    ok = True
    seen = set()

    for seed in range(80):
        carriers = T.allocate_carriers(
            np.random.default_rng(seed),
            n_carriers=1,
            band_bw=2.0e6,
            min_bw=0.2e6,
            max_bw=0.8e6,
            modulations=("QPSK",),
            qpsk_mode="plain",
        )
        if not carriers:
            continue
        carrier = carriers[0]
        alpha = float(carrier["rolloff"])
        rs = float(carrier["symbol_rate_hz"])
        bw = float(carrier["bandwidth_hz"])
        seen.add(alpha)
        if (
            alpha not in T.ROLLOFFS
            or abs(bw - rs * (1.0 + alpha)) > 1e-6
        ):
            ok = False
            print(
                f"  ÉCHEC graine {seed:2d} : alpha={alpha:.2f}, "
                f"B={bw:.1f}, Rs*(1+alpha)={rs * (1.0 + alpha):.1f}"
            )

    total = len(seen)
    high = sorted(a for a in seen if a >= 0.35)
    state = (
        "OK"
        if ok and 0.40 in seen and seen.issubset(set(T.ROLLOFFS))
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} 80 tirages        : {total} roll-offs distincts, "
        f"tous dans le jeu={seen.issubset(set(T.ROLLOFFS))}"
    )
    print(f"        valeurs hautes     : {high}")

    # Génération effective à 0,40.
    y, rs_eff = T.generate_carrier(
        np.random.default_rng(0), SYMBOL_RATE, 0.40, "QPSK", FS, 0.05
    )
    state = (
        "OK"
        if y.size == int(round(0.05 * FS)) and np.isfinite(rs_eff)
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(f"  {state:5s} generate_carrier  : {y.size} échantillons à alpha=0,40")

    return ok


# ---------------------------------------------------------------------------
# 2. Mesure du roll-off et du rythme
# ---------------------------------------------------------------------------

def check_measurement() -> bool:
    print("\n=== roll-off : mesure (QPSK, SNR 20 dB) ===")
    ok = True

    with tempfile.TemporaryDirectory(prefix="rf_rolloff_") as tmp:
        for alpha in CHECK_ALPHAS:
            y = _noisy_carrier(alpha)
            result = _analyze_written_carrier(tmp, y, alpha, f"a{alpha:.2f}")
            measured = float(result["rolloff"])
            raw = float(result["rolloff_raw"])
            rs = float(result["symbol_rate_hz"])
            modulation = str(result["modulation"])

            err_rs = abs(rs / SYMBOL_RATE - 1.0)
            err_raw = abs(raw - alpha)
            good = (
                measured == alpha
                and err_raw <= 0.02
                and err_rs <= 0.01
                and modulation == "QPSK"
            )
            state = "OK" if good else "ÉCHEC"
            ok &= state == "OK"
            print(
                f"  {state:5s} alpha={alpha:.2f} : publié={measured:.2f}, "
                f"brut={raw:.3f}, Rs={rs/1e6:.4f} MHz, mod={modulation}"
            )

    return ok


def check_classification_high_rolloff() -> bool:
    print("\n=== roll-off 0,40 : classification ===")
    ok = True

    with tempfile.TemporaryDirectory(prefix="rf_rolloff_cls_") as tmp:
        for modulation in ("QPSK", "OQPSK", "16APSK"):
            y = _noisy_carrier(0.40, modulation=modulation)
            result = _analyze_written_carrier(
                tmp, y, 0.40, f"cls_{modulation}"
            )
            measured = str(result["modulation"])
            rolloff = float(result["rolloff"])
            alpha_used = float(np.clip(
                result["rolloff_raw"], An.ROLLOFFS[0], An.ROLLOFFS[-1]
            ))
            good = measured == modulation and rolloff == 0.40
            state = "OK" if good else "ÉCHEC"
            ok &= state == "OK"
            print(
                f"  {state:5s} {modulation:6s} : mesuré={measured:6s}, "
                f"alpha={rolloff:.2f}, alpha classif={alpha_used:.3f}"
            )

    return ok


# ---------------------------------------------------------------------------
# 3. Chaîne complète à roll-off 0,40
# ---------------------------------------------------------------------------

def check_pipeline_040() -> bool:
    print("\n=== roll-off 0,40 : détection → canalisation → analyse ===")
    ok = True
    alpha = 0.40
    band_bw = 2.0e6

    with tempfile.TemporaryDirectory(prefix="rf_rolloff_e2e_") as tmp:
        y = _noisy_carrier(alpha)
        Q.write_iq_file(
            os.path.join(tmp, "signal.bin"), y, Q.FORMAT_FLOAT32
        )
        descriptor = Q.build_descriptor(
            0.0,
            FS,
            signal_file="signal.bin",
            format=Q.FORMAT_FLOAT32,
            n_samples=y.size,
            scale=1.0,
            bandwidth_hz=band_bw,
            source="test_rolloff",
        )
        Q.save_descriptor(os.path.join(tmp, "acquisition.json"), descriptor)

        with _Chdir(tmp):
            rc_detect, _, _ = _run_quiet(
                D.main,
                [
                    "--signal", "signal.bin",
                    "--descriptor", "acquisition.json",
                    "--output", "carriers.json",
                    "--plot", "detection.png",
                    "--no-show",
                ],
            )
            rc_chan, _, _ = _run_quiet(
                C.main,
                ["--carriers", "carriers.json", "--quiet"],
            )
            rc_ana, _, _ = _run_quiet(
                An.main,
                ["--carriers", "carriers.json", "--no-plot", "--quiet"],
            )

        with open(os.path.join(tmp, "carriers.json"), encoding="utf-8") as fh:
            data = json.load(fh)
        carriers = data.get("carriers", [])

    state = (
        "OK"
        if rc_detect == 0 and rc_chan == 0 and rc_ana == 0
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} étapes            : detect={rc_detect}, "
        f"channelize={rc_chan}, analyze={rc_ana}"
    )

    state = "OK" if len(carriers) == 1 else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} porteuse détectée : {len(carriers)}")

    if len(carriers) == 1:
        carrier = carriers[0]
        analysis = carrier.get("analysis", {})
        measured = float(carrier.get("measured_rolloff", -1.0))
        raw = float(analysis.get("rolloff_raw", np.nan))
        rs = float(carrier.get("measured_symbol_rate_hz", 0.0))
        modulation = str(carrier.get("measured_modulation", "?"))
        filt_bw = float(carrier.get("channel_filter_bandwidth_hz", 0.0))
        occupied = SYMBOL_RATE * (1.0 + alpha)

        good = (
            measured == alpha
            and np.isfinite(raw)
            and abs(raw - alpha) <= 0.02
            and abs(rs / SYMBOL_RATE - 1.0) <= 0.01
            and modulation == "QPSK"
            and filt_bw >= occupied
        )
        state = "OK" if good else "ÉCHEC"
        ok &= state == "OK"
        print(
            f"  {state:5s} mesure            : alpha={measured:.2f} "
            f"(brut {raw:.3f}), Rs={rs/1e6:.4f} MHz, mod={modulation}"
        )
        print(
            f"        filtre de canal    : {filt_bw/1e6:.3f} MHz "
            f"pour une bande occupée de {occupied/1e6:.3f} MHz"
        )

    return ok


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> int:
    checks = [
        check_constants(),
        check_simulator_layout(),
        check_measurement(),
        check_classification_high_rolloff(),
        check_pipeline_040(),
    ]

    print()
    if all(checks):
        print("RÉSULTAT : roll-off géré jusqu'à 0,40.")
        return 0
    print("RÉSULTAT : au moins un contrôle est en échec.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
