#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_n_samples.py
=================

Vérifie que le champ ``n_samples`` du descripteur d'acquisition fait foi
pour l'analyse, et non la longueur brute du fichier I/Q.

Objectifs
---------
1. ``acquisition.enforce_declared_samples`` tronque un fichier plus long que
   déclaré, refuse un fichier plus court et laisse passer le cas exact.
2. ``detect.py`` analyse uniquement les ``n_samples`` déclarés : une
   porteuse présente uniquement après cette limite ne doit pas être
   détectée, et ``carriers.json`` doit exposer la fenêtre réellement
   analysée (``source.n_samples_analyzed``).
3. ``channelize.py`` canalaise la même fenêtre, même lorsqu'il est lancé
   seul à partir d'un ``carriers.json``.
4. ``summarize.py`` reconstruit sa PSD sur cette même fenêtre.
5. Un fichier plus court que ``n_samples`` produit une erreur explicite.

Exécution :
    python3 test_n_samples.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
from typing import Any, Dict

import numpy as np
from scipy.signal import welch

import acquisition as A
import channelize as C
import detect as D
import summarize as S

FS = 4.0e6
BW = 3.0e6
N_DECL = 200_000
N_FILE = 350_000
TAIL_FREQ = 1.2e6      # présent uniquement après N_DECL
MAIN_FREQ = -0.8e6     # présent dans la fenêtre analysée
NPERSEG = 4096


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _run_quiet(func, *args, **kwargs) -> tuple:
    """Exécute ``func`` en capturant stdout et stderr."""
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = func(*args, **kwargs)
    return result, out.getvalue(), err.getvalue()


class _Chdir:
    """Change de répertoire courant de façon réversible."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.old: str | None = None

    def __enter__(self) -> None:
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc: Any) -> None:
        if self.old is not None:
            os.chdir(self.old)


def _chdir(path: str) -> _Chdir:
    return _Chdir(path)


def _make_signal() -> np.ndarray:
    """Signal avec une porteuse utile et une porteuse piégée dans la queue."""
    rng = np.random.default_rng(0)
    idx = np.arange(N_FILE, dtype=np.float64)
    noise = 0.05 * (
        rng.standard_normal(N_FILE) + 1j * rng.standard_normal(N_FILE)
    )
    x = noise + 0.3 * np.exp(1j * 2.0 * np.pi * MAIN_FREQ * idx / FS)
    tail = idx >= N_DECL
    x[tail] += 20.0 * np.exp(
        1j * 2.0 * np.pi * TAIL_FREQ * idx[tail] / FS
    )
    return x.astype(np.complex128)


def _write_dataset(directory: str, x: np.ndarray, declared: int) -> None:
    A.write_iq_file(
        os.path.join(directory, "signal.bin"), x, A.FORMAT_FLOAT32
    )
    descriptor = A.build_descriptor(
        0.0,
        FS,
        signal_file="signal.bin",
        format=A.FORMAT_FLOAT32,
        n_samples=declared,
        scale=1.0,
        bandwidth_hz=BW,
        source="test_n_samples",
    )
    A.save_descriptor(os.path.join(directory, "acquisition.json"), descriptor)


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 1. Helper de troncature
# ---------------------------------------------------------------------------

def check_helper() -> bool:
    print("\n=== n_samples : helper de troncature ===")
    ok = True

    x = np.arange(10, dtype=np.complex128)

    y, note = A.enforce_declared_samples(x, None)
    ok &= y is x and note is None

    y, note = A.enforce_declared_samples(x, 6)
    state = (
        "OK"
        if y.size == 6
        and np.array_equal(y, x[:6])
        and note is not None
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(f"  {state:5s} fichier plus long  : {y.size} échantillons, note={note!r}")

    y, note = A.enforce_declared_samples(x, 10)
    state = "OK" if y.size == 10 and note is None else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} longueur exacte   : {y.size} échantillons, note={note!r}")

    for bad in (12, 0, -3):
        try:
            A.enforce_declared_samples(x, bad)
        except ValueError:
            state = "OK"
        else:
            state = "ÉCHEC"
            ok = False
        print(f"  {state:5s} n_samples={bad:<3d}     : ValueError attendu")

    return ok


# ---------------------------------------------------------------------------
# 2. detect.py
# ---------------------------------------------------------------------------

def check_detect(directory: str, x: np.ndarray) -> bool:
    print("\n=== n_samples : détection ===")
    ok = True

    with _chdir(directory):
        rc, _, err = _run_quiet(
            D.main,
            [
                "--signal", "signal.bin",
                "--descriptor", "acquisition.json",
                "--output", "carriers.json",
                "--plot", "detection.png",
                "--no-show",
            ],
        )

    state = "OK" if rc == 0 else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} detect.py rc={rc}")

    data = _read_json(os.path.join(directory, "carriers.json"))
    source = data.get("source", {})
    state = (
        "OK"
        if source.get("n_samples") == N_DECL
        and source.get("n_samples_analyzed") == N_DECL
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} métadonnées       : n_samples={source.get('n_samples')}, "
        f"n_samples_analyzed={source.get('n_samples_analyzed')}"
    )

    state = "OK" if "analyse limitée aux" in err else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} avertissement     : {err.strip().splitlines()[-1] if err.strip() else 'aucun'}")

    # La porteuse de queue ne doit pas apparaître dans la détection.
    carriers = data.get("carriers", [])
    leaked = [
        c for c in carriers
        if abs(float(c.get("center_freq_hz", 0.0)) - TAIL_FREQ) < 100e3
    ]
    state = "OK" if not leaked else "ÉCHEC"
    ok &= state == "OK"
    print(
        f"  {state:5s} porteuse de queue: {len(leaked)} détectée(s) "
        f"à {TAIL_FREQ/1e6:+.3f} MHz"
    )

    # La porteuse utile doit rester détectée.
    useful = [
        c for c in carriers
        if abs(float(c.get("center_freq_hz", 0.0)) - MAIN_FREQ) < 100e3
    ]
    state = "OK" if useful else "ÉCHEC"
    ok &= state == "OK"
    print(
        f"  {state:5s} porteuse utile   : {len(useful)} détectée(s) "
        f"à {MAIN_FREQ/1e6:+.3f} MHz"
    )

    # Nombre de segments Welch cohérent avec la fenêtre tronquée.
    _, _, meta_full = D.compute_psd(x, FS)
    _, _, meta_decl = D.compute_psd(x[:N_DECL], FS)
    state = (
        "OK"
        if data.get("spectrum", {}).get("n_segments") == meta_decl["n_segments"]
        and meta_decl["n_segments"] < meta_full["n_segments"]
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} segments Welch    : {data.get('spectrum', {}).get('n_segments')} "
        f"(fenêtre) vs {meta_full['n_segments']} (fichier entier)"
    )

    return ok


# ---------------------------------------------------------------------------
# 3. channelize.py
# ---------------------------------------------------------------------------

def check_channelize(directory: str) -> bool:
    print("\n=== n_samples : canalisation ===")
    ok = True

    with _chdir(directory):
        rc, _, err = _run_quiet(
            C.main,
            ["--carriers", "carriers.json", "--quiet"],
        )

    state = "OK" if rc == 0 else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} channelize.py rc={rc}")
    if rc != 0:
        print(f"        {err.strip()}")

    data = _read_json(os.path.join(directory, "carriers.json"))
    info = data.get("channelization", {})
    state = (
        "OK"
        if info.get("input_n_samples") == N_DECL
        and info.get("declared_n_samples") == N_DECL
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(
        f"  {state:5s} métadonnées       : input_n_samples="
        f"{info.get('input_n_samples')}, declared_n_samples="
        f"{info.get('declared_n_samples')}"
    )

    # Chaque canal doit être dérivé des seuls N_DECL échantillons.
    carriers = data.get("carriers", [])
    too_long = []
    for carrier in carriers:
        n_ch = int(carrier.get("iq_n_samples", 0))
        decim = int(carrier.get("decimation_factor", 1))
        if n_ch * decim > N_DECL:
            too_long.append((carrier.get("id"), n_ch, decim))
    state = "OK" if not too_long else "ÉCHEC"
    ok &= state == "OK"
    print(
        f"  {state:5s} longueur canaux   : {len(carriers)} canal(aux), "
        f"{len(too_long)} trop long(s)"
    )
    if too_long:
        print(f"        {too_long[:3]}")

    return ok


# ---------------------------------------------------------------------------
# 4. summarize.py
# ---------------------------------------------------------------------------

def check_summarize(directory: str, x: np.ndarray) -> bool:
    print("\n=== n_samples : synthèse ===")
    ok = True

    data = _read_json(os.path.join(directory, "carriers.json"))
    (f_mhz, psd_db, fs, bw, *_rest), _, err = _run_quiet(
        S.load_spectrum, data, directory, nperseg=NPERSEG
    )

    state = "OK" if fs == FS and bw == BW else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} descripteur       : Fs={fs/1e6:.3f} MHz, B={bw/1e6:.3f} MHz")

    state = "OK" if "analyse limitée aux" in err else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} avertissement     : {'oui' if err.strip() else 'aucun'}")

    f, p = welch(
        x[:N_DECL],
        fs=FS,
        window="hann",
        nperseg=NPERSEG,
        noverlap=NPERSEG // 2,
        detrend=False,
        return_onesided=False,
        scaling="density",
    )
    order = np.argsort(f)
    f = f[order]
    p = np.maximum(p[order], S.EPS)
    in_band = np.abs(f) <= bw / 2.0
    expected_f = f[in_band]
    expected_db = 10.0 * np.log10(p[in_band])

    state = (
        "OK"
        if np.allclose(f_mhz * 1e6, expected_f)
        and np.allclose(psd_db, expected_db)
        else "ÉCHEC"
    )
    ok &= state == "OK"
    print(f"  {state:5s} PSD tronquée      : {psd_db.size} bins comparés")

    return ok


# ---------------------------------------------------------------------------
# 5. Fichier plus court que déclaré
# ---------------------------------------------------------------------------

def check_short_file(x: np.ndarray) -> bool:
    print("\n=== n_samples : fichier plus court que déclaré ===")
    ok = True

    with tempfile.TemporaryDirectory(prefix="rf_nsamples_short_") as tmp:
        _write_dataset(tmp, x, N_FILE + 1000)
        with _chdir(tmp):
            rc, _, err = _run_quiet(
                D.main,
                [
                    "--signal", "signal.bin",
                    "--descriptor", "acquisition.json",
                    "--output", "carriers.json",
                    "--plot", "detection.png",
                    "--no-show",
                ],
            )

    state = "OK" if rc == 1 and "échantillons seulement" in err else "ÉCHEC"
    ok &= state == "OK"
    print(f"  {state:5s} détection refusée : rc={rc}")
    if rc != 1:
        print(f"        {err.strip()}")

    return ok


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def main() -> int:
    x = _make_signal()

    checks = [check_helper()]
    with tempfile.TemporaryDirectory(prefix="rf_nsamples_") as tmp:
        _write_dataset(tmp, x, N_DECL)
        checks.append(check_detect(tmp, x))
        checks.append(check_channelize(tmp))
        checks.append(check_summarize(tmp, x))
    checks.append(check_short_file(x))

    print()
    if all(checks):
        print("RÉSULTAT : n_samples respecté par toute la chaîne.")
        return 0
    print("RÉSULTAT : au moins un contrôle est en échec.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
