#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
channelize.py
=============

Canalisation des porteuses détectées dans un signal de transpondeur.

À partir de ``carriers.json`` (produit par ``detect.py``), le script :

  1. lit le signal I/Q global ``signal.bin`` ;
  2. pour chaque porteuse, extrait son support fréquentiel par un filtre
     passe-bande idéal réalisé dans le domaine fréquentiel (FFT), puis la
     ramène en bande de base ;
  3. décime le signal avec un facteur entier choisi pour que la nouvelle
     fréquence d'échantillonnage soit juste au-dessus de la bande occupée
     (suréchantillonnage de 2,5 par défaut).  Ce facteur plus élevé que
     le strict nécessaire complexe permet d'éviter le repliement des
     statistiques réelles ``Re(y)^2`` et ``Im(y)^2`` utilisées par
     ``analyze.py`` pour estimer ``Rs`` en OQPSK ;
  4. écrit les échantillons I/Q de chaque porteuse dans un fichier
     ``carrier_XX.bin`` **float32 little-endian entrelacé I/Q**
     (``complex64``).  Le signal d'entrée est converti une seule fois en
     flottants, puis reste en flottants dans toutes les étapes suivantes :
     aucune requantification int16 n'est effectuée ;
  5. enrichit ``carriers.json`` avec, pour chaque porteuse, le nom du
     fichier IQ et la fréquence d'échantillonnage de ces IQ, ainsi que
     quelques métadonnées utiles (facteur de décimation, format, nombre
     d'échantillons, etc.).

Le signal global d'entrée peut être en ``int16_le`` ou en ``float32_le``
(format lu dans le descripteur d'acquisition).

Exemple
-------
    python3 channelize.py
    python3 channelize.py --carriers carriers.json --outdir channels
    python3 channelize.py --oversampling 2.5 --no-plot

Le module peut aussi être importé :

    from channelize import load_carriers, channelize_carriers
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import fft, fftfreq, fftshift, ifft

from acquisition import (
    DEFAULT_FORMAT,
    DEFAULT_FULL_SCALE,
    FORMAT_FLOAT32,
    enforce_declared_samples,
    load_acquisition,
    read_iq_file,
    write_iq_file,
)

try:  # scipy >= 1.4
    from scipy.fft import next_fast_len
except Exception:  # pragma: no cover
    next_fast_len = None  # type: ignore

# ---------------------------------------------------------------------------
# Constantes et valeurs par défaut
# ---------------------------------------------------------------------------

VERSION = "1.0"

DEFAULT_CARRIERS = "carriers.json"
DEFAULT_OUTDIR = "channels"
DEFAULT_PLOT = "channels.png"
DEFAULT_OVERSAMPLING = 2.50
DEFAULT_OUTPUT_FORMAT = FORMAT_FLOAT32
# Marge du filtre de canal par rapport à la bande occupée détectée.
# Elle évite de tronquer une porteuse large lorsque l'estimation de bande
# est légèrement sous-estimée, ce qui biaiserait ensuite le CFO et le Rs.
DEFAULT_FILTER_MARGIN = 0.10
MIN_FILTER_MARGIN_HZ = 0.10e6
MIN_OUTPUT_SAMPLES = 16

EPS = 1e-30


# ---------------------------------------------------------------------------
# Lecture du JSON et résolution des chemins
# ---------------------------------------------------------------------------

def load_carriers(path: str = DEFAULT_CARRIERS) -> Dict[str, Any]:
    """Charge le fichier ``carriers.json``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fichier de détection introuvable : {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "carriers" not in data or not isinstance(data["carriers"], list):
        raise ValueError("Le fichier carriers.json ne contient pas de liste 'carriers'.")
    return data


def _resolve_path(base_dir: str, path: Optional[str]) -> Optional[str]:
    """Résout un chemin relatif par rapport au répertoire de carriers.json."""
    if not path:
        return None
    if os.path.isabs(path):
        return path
    candidate = os.path.join(base_dir, path)
    if os.path.exists(candidate):
        return candidate
    # Repli : chemin relatif au répertoire courant.
    if os.path.exists(path):
        return os.path.abspath(path)
    return candidate


def _relpath_for_json(path: str, base_dir: str) -> str:
    """Retourne un chemin relatif portable pour le JSON."""
    try:
        rel = os.path.relpath(os.path.abspath(path), start=os.path.abspath(base_dir))
    except ValueError:  # lecteurs différents sous Windows
        rel = os.path.abspath(path)
    return rel.replace(os.sep, "/")


# ---------------------------------------------------------------------------
# Lecture du signal global
# ---------------------------------------------------------------------------

def load_signal(
    path: str,
    format: Optional[str] = None,
    *,
    scale: Optional[float] = None,
    full_scale: Optional[float] = None,
) -> np.ndarray:
    """Lit le signal global et le retourne en valeurs complexes flottantes.

    ``format`` vaut ``int16_le`` ou ``float32_le`` ; ``scale`` est le
    facteur de normalisation associé (pleine échelle int16 ou ``1.0`` pour
    les flottants).  La conversion en flottants est faite **une seule
    fois** ici : les canaux sont ensuite écrits en float32.
    """
    return read_iq_file(path, format, scale=scale, full_scale=full_scale)


def _next_fast_len(n: int) -> int:
    """Retourne une longueur FFT rapide proche de ``n``."""
    if next_fast_len is None:
        return n
    try:
        return int(next_fast_len(n))
    except Exception:  # pragma: no cover
        return n


# ---------------------------------------------------------------------------
# Canalisation d'une porteuse
# ---------------------------------------------------------------------------

def choose_decimation(
    fs: float,
    bandwidth_hz: float,
    oversampling: float,
) -> Tuple[int, float]:
    """Choisit le facteur de décimation entier et la fréquence de sortie.

    On veut ``Fs_ch = fs / D >= oversampling * B`` avec ``D`` entier le
    plus grand possible.  La fréquence obtenue est donc légèrement
    supérieure à la valeur strictement nécessaire, ce qui laisse une
    marge pour la transition du filtre et pour l'analyse ultérieure.
    """
    if bandwidth_hz <= 0.0:
        raise ValueError("Bande passante de porteuse invalide.")
    if oversampling < 1.0:
        raise ValueError("Le suréchantillonnage doit être supérieur ou égal à 1.")

    # On vise Fs_ch ~= oversampling * B.  L'arrondi donne un débit plus
    # proche de la cible qu'un plancher, tout en conservant une marge
    # d'au moins 5 % au-dessus de la bande occupée.
    target = oversampling * bandwidth_hz
    D = max(1, int(round(fs / target)))
    while D > 1 and fs / D < 1.05 * bandwidth_hz:
        D -= 1
    return D, fs / D


def channelize_one(
    spectrum_shifted: np.ndarray,
    freqs_shifted: np.ndarray,
    n_fft: int,
    n_input_samples: int,
    fs: float,
    center_freq_hz: float,
    bandwidth_hz: float,
    oversampling: float = DEFAULT_OVERSAMPLING,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extrait une porteuse par filtrage FFT et la décime.

    Retourne ``(y, meta)`` où ``y`` est le signal complexe en bande de
    base, exprimé dans les mêmes unités que le signal d'entrée (unités
    int16 non divisées par l'échelle).
    """
    if n_fft <= 0:
        raise ValueError("Longueur FFT invalide.")
    df_in = fs / n_fft

    D, fs_ch = choose_decimation(fs, bandwidth_hz, oversampling)
    M = n_fft // D
    if M < MIN_OUTPUT_SAMPLES:
        raise ValueError(
            f"Décimation trop forte pour la porteuse à {center_freq_hz/1e6:.3f} MHz : "
            f"seulement {M} échantillons de sortie."
        )
    M_trim = min(M, max(MIN_OUTPUT_SAMPLES, int(round(n_input_samples / D))))

    # Sélection de la bande [fc - B/2, fc + B/2] dans le spectre centré.
    half_bin_count = int(np.ceil((bandwidth_hz / 2.0) / df_in))
    half_bin_count = max(1, half_bin_count)
    center_bin = int(np.argmin(np.abs(freqs_shifted - center_freq_hz)))
    lo = max(0, center_bin - half_bin_count)
    hi = min(n_fft, center_bin + half_bin_count + 1)
    if hi - lo < 3:
        raise ValueError(
            f"Bande trop étroite ou hors spectre pour la porteuse à "
            f"{center_freq_hz/1e6:.3f} MHz."
        )

    band = spectrum_shifted[lo:hi]
    relative_bins = np.arange(lo, hi, dtype=np.int64) - center_bin

    # Correspondance des bins d'entrée vers les bins de sortie.
    # m = (k - kc) * D * M / N   (dérivé de exp(j2π k qD/N) = exp(j2π m q/M))
    m = np.rint(relative_bins.astype(np.float64) * D * M / n_fft).astype(np.int64)

    out_spectrum = np.zeros(M, dtype=np.complex128)
    np.add.at(out_spectrum, m % M, band)

    # IFFT avec conservation de l'amplitude.
    y = ifft(out_spectrum) * (M / n_fft)

    # Correction fine du décalage résiduel entre fc et le bin central.
    residual_hz = float(center_freq_hz - freqs_shifted[center_bin])
    if abs(residual_hz) > 1e-9:
        q = np.arange(M, dtype=np.float64)
        y *= np.exp(-1j * 2.0 * np.pi * residual_hz * q / fs_ch)

    y = np.ascontiguousarray(y[:M_trim])

    meta = {
        "decimation_factor": int(D),
        "iq_sample_rate_hz": float(fs_ch),
        "iq_n_samples": int(y.size),
        "channel_filter_bandwidth_hz": float(bandwidth_hz),
        "channel_oversampling": float(fs_ch / bandwidth_hz),
        "frequency_residual_hz": residual_hz,
        "spectrum_bins": int(hi - lo),
        "fft_length": int(n_fft),
    }
    return y, meta


# ---------------------------------------------------------------------------
# Écriture des IQ de canal
# ---------------------------------------------------------------------------

def write_channel_iq(path: str, y: np.ndarray) -> float:
    """Écrit un canal en float32 entrelacé I/Q little-endian.

    Le canal est déjà en unités flottantes normalisées ; aucune
    requantification n'est faite.  Retourne le facteur d'échelle associé
    (toujours ``1.0``).
    """
    if y.size == 0:
        raise ValueError("Canal vide : impossible d'écrire les IQ.")
    return write_iq_file(path, y, FORMAT_FLOAT32)


# ---------------------------------------------------------------------------
# Canalisation complète
# ---------------------------------------------------------------------------

def channelize_carriers(
    data: Dict[str, Any],
    signal_path: str,
    input_scale: float,
    outdir: str,
    base_dir: str,
    input_format: Optional[str] = None,
    input_full_scale: Optional[float] = None,
    oversampling: float = DEFAULT_OVERSAMPLING,
    filter_margin: float = DEFAULT_FILTER_MARGIN,
    n_samples: Optional[int] = None,
    progress: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Canalaise toutes les porteuses de ``data`` et enrichit leurs entrées.

    Le signal global est lu dans ``input_format`` (``int16_le`` ou
    ``float32_le``) puis converti en flottants.  Les canaux sont écrits en
    ``float32_le`` : aucune conversion inverse vers int16 n'est faite.

    ``n_samples`` limite la fenêtre analysée au nombre d'échantillons
    déclaré dans le descripteur d'acquisition (voir
    :func:`acquisition.enforce_declared_samples`) : c'est lui qui fait foi,
    pas la taille brute du fichier I/Q.

    Retourne ``(carriers, channelization_info)``.  Les fichiers IQ sont
    écrits dans ``outdir`` et les dictionnaires de porteuses sont enrichis
    des champs ``iq_file``, ``iq_sample_rate_hz``, etc.
    """
    carriers = data.get("carriers", [])
    if not carriers:
        return [], {
            "method": "FFT band-pass + integer decimation",
            "oversampling": float(oversampling),
            "n_channels": 0,
            "total_iq_bytes": 0,
        }

    if oversampling < 1.0:
        raise ValueError("Le suréchantillonnage doit être supérieur ou égal à 1.")
    if filter_margin < 0.0:
        raise ValueError("La marge de filtre doit être positive ou nulle.")
    if input_scale <= 0.0:
        raise ValueError("Facteur d'échelle d'entrée invalide.")

    os.makedirs(outdir, exist_ok=True)

    x = load_signal(
        signal_path,
        input_format,
        scale=input_scale,
        full_scale=input_full_scale,
    )
    declared_n_samples = None if n_samples is None else int(n_samples)
    x, sample_note = enforce_declared_samples(
        x,
        declared_n_samples,
        source=os.path.basename(signal_path),
    )
    if sample_note:
        print(f"[avertissement] {sample_note}", file=sys.stderr)
    n_samples = int(x.size)
    fs = float(data["source"]["sample_rate_hz"])

    n_fft = _next_fast_len(n_samples)
    if n_fft != n_samples:
        x_padded = np.zeros(n_fft, dtype=np.complex128)
        x_padded[:n_samples] = x
    else:
        x_padded = x

    spectrum = fft(x_padded)
    spectrum_shifted = fftshift(spectrum)
    freqs_shifted = fftshift(fftfreq(n_fft, d=1.0 / fs))

    if progress:
        print(
            f"[channelize] FFT globale : {n_fft} points "
            f"(résolution {fs/n_fft:.2f} Hz)"
        )

    total_bytes = 0
    enriched: List[Dict[str, Any]] = []

    for idx, carrier in enumerate(carriers):
        cid = int(carrier.get("id", idx))
        fc = float(carrier["center_freq_hz"])
        bw = float(carrier["bandwidth_hz"])
        if bw <= 0.0:
            raise ValueError(f"Porteuse {cid} : bande passante invalide ({bw}).")
        if abs(fc) > fs / 2.0:
            raise ValueError(
                f"Porteuse {cid} : fréquence centrale {fc/1e6:.3f} MHz "
                f"hors de la bande de Nyquist."
            )

        # Bande du filtre légèrement supérieure à la bande détectée :
        # une sous-estimation de quelques pourcents tronquerait le plateau
        # d'une porteuse large et biaiserait le centre PSD/CFO.
        filter_bw = min(
            fs,
            max(
                bw * (1.0 + float(filter_margin)),
                bw + MIN_FILTER_MARGIN_HZ,
            ),
        )

        y, meta = channelize_one(
            spectrum_shifted=spectrum_shifted,
            freqs_shifted=freqs_shifted,
            n_fft=n_fft,
            n_input_samples=n_samples,
            fs=fs,
            center_freq_hz=fc,
            bandwidth_hz=filter_bw,
            oversampling=oversampling,
        )

        filename = f"carrier_{cid:02d}.bin"
        filepath = os.path.join(outdir, filename)
        output_scale = write_channel_iq(filepath, y)

        peak = float(np.max(np.abs(y))) if y.size else 0.0
        rms = float(np.sqrt(np.mean(np.abs(y) ** 2))) if y.size else 0.0
        n_bytes = int(2 * y.size * 4)  # 2 voies float32

        total_bytes += n_bytes

        carrier = dict(carrier)
        carrier.update({
            "iq_file": _relpath_for_json(filepath, base_dir),
            "iq_filename": filename,
            "iq_sample_rate_hz": meta["iq_sample_rate_hz"],
            "iq_center_freq_hz": 0.0,
            "iq_format": DEFAULT_OUTPUT_FORMAT,
            "iq_scale": output_scale,
            "iq_full_scale": 1.0,
            "iq_n_samples": meta["iq_n_samples"],
            "iq_n_bytes": n_bytes,
            "iq_peak_abs": peak,
            "iq_rms": rms,
            "decimation_factor": meta["decimation_factor"],
            "channel_filter_bandwidth_hz": meta["channel_filter_bandwidth_hz"],
            "channel_detected_bandwidth_hz": bw,
            "channel_filter_margin": float(filter_margin),
            "channel_oversampling": meta["channel_oversampling"],
            "frequency_residual_hz": meta["frequency_residual_hz"],
        })
        enriched.append(carrier)

        if progress:
            print(
                f"  [#{cid:02d}] fc={fc/1e6:9.3f} MHz  B={bw/1e6:6.3f} MHz  "
                f"Fs_ch={meta['iq_sample_rate_hz']/1e3:9.2f} kHz  "
                f"D={meta['decimation_factor']:4d}  N={meta['iq_n_samples']:7d}  "
                f"-> {filename}"
            )

    info = {
        "method": "FFT band-pass (brick-wall) + integer decimation",
        "version": VERSION,
        "oversampling": float(oversampling),
        "n_channels": len(enriched),
        "total_iq_bytes": int(total_bytes),
        "input_signal": os.path.basename(signal_path),
        "input_format": input_format or DEFAULT_FORMAT,
        "input_sample_rate_hz": fs,
        "input_n_samples": n_samples,
        "declared_n_samples": declared_n_samples,
        "fft_length": int(n_fft),
        "output_directory": _relpath_for_json(outdir, base_dir),
        "iq_format": DEFAULT_OUTPUT_FORMAT,
        "iq_center_freq_hz": 0.0,
    }
    return enriched, info


# ---------------------------------------------------------------------------
# Mise à jour de carriers.json
# ---------------------------------------------------------------------------

def update_carriers_json(
    path: str,
    data: Dict[str, Any],
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
) -> None:
    """Met à jour ``carriers.json`` de façon atomique."""
    data = dict(data)
    data["carriers"] = carriers
    data["channelization"] = info

    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Figure récapitulative des canaux (optionnelle)
# ---------------------------------------------------------------------------

def plot_channels(
    carriers: List[Dict[str, Any]],
    base_dir: str,
    output_png: str,
    show: bool = False,
) -> None:
    """Trace la PSD de chaque canal sur une grille de sous-graphiques."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import welch

    n = len(carriers)
    if n == 0:
        return
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 2.7 * nrows + 0.8),
        squeeze=False,
    )

    for idx, carrier in enumerate(carriers):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        iq_path = _resolve_path(base_dir, carrier.get("iq_file"))
        if iq_path is None or not os.path.isfile(iq_path):
            ax.text(0.5, 0.5, "fichier IQ absent", ha="center", va="center")
            ax.set_axis_off()
            continue

        try:
            y = read_iq_file(
                iq_path,
                carrier.get("iq_format", DEFAULT_FORMAT),
                scale=carrier.get("iq_scale"),
                full_scale=carrier.get("iq_full_scale"),
            )
        except Exception as exc:
            ax.text(0.5, 0.5, f"IQ illisible : {exc}", ha="center", va="center")
            ax.set_axis_off()
            continue
        if y.size < 2:
            ax.text(0.5, 0.5, "canal vide", ha="center", va="center")
            ax.set_axis_off()
            continue
        fs_ch = float(carrier["iq_sample_rate_hz"])

        nperseg = min(4096, max(256, y.size // 8))
        f, psd = welch(
            y,
            fs=fs_ch,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            return_onesided=False,
            detrend=False,
            scaling="density",
        )
        order = np.argsort(f)
        f = f[order]
        psd = np.maximum(psd[order], EPS)
        psd_db = 10.0 * np.log10(psd)
        psd_db -= np.median(psd_db)

        ax.plot(f / 1e6, psd_db, lw=0.8, color="#2563eb")
        plot_bw = float(
            carrier.get(
                "channel_filter_bandwidth_hz",
                carrier["bandwidth_hz"],
            )
        )
        half = plot_bw / 2.0 / 1e6
        ax.axvline(-half, color="#dc2626", lw=0.8, ls="--")
        ax.axvline(half, color="#dc2626", lw=0.8, ls="--")
        ax.set_xlim(-1.25 * half, 1.25 * half)
        ax.set_ylim(-10.0, max(12.0, float(np.percentile(psd_db, 99.8)) + 4.0))
        ax.grid(alpha=0.25)
        ax.set_title(
            f"#{carrier['id']}  Fc={carrier['center_freq_hz']/1e6:.3f} MHz  "
            f"B={carrier['bandwidth_hz']/1e6:.3f} MHz\n"
            f"Fs_ch={fs_ch/1e3:.1f} kHz  D={carrier['decimation_factor']}",
            fontsize=8.5,
        )
        ax.set_xlabel("Fréquence baseband (MHz)", fontsize=7)
        ax.set_ylabel("PSD relative (dB)", fontsize=7)
        ax.tick_params(labelsize=7)

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_axis_off()

    fig.suptitle(
        "Canaux IQ après filtrage passe-bande et décimation",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(output_png, dpi=140)
    print(f"[figure] Canaux enregistrés dans {output_png}")

    if show:
        try:
            plt.show()
        except Exception as exc:
            print(f"[figure] Affichage interactif indisponible : {exc}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Affichage récapitulatif
# ---------------------------------------------------------------------------

def print_summary(
    carriers: List[Dict[str, Any]],
    info: Dict[str, Any],
    carriers_path: str,
    plot_path: Optional[str],
) -> None:
    print()
    print("Canalisation terminée")
    print(f"  Signal source       : {info.get('input_signal', '?')}")
    print(f"  Fs source           : {info['input_sample_rate_hz']/1e6:10.3f} MHz")
    print(f"  Porteuses traitées  : {len(carriers):10d}")
    print(f"  Suréchantillonnage  : {info['oversampling']:10.2f}")
    print(f"  Répertoire IQ       : {info.get('output_directory', '?')}")
    print(f"  Format IQ           : {info.get('iq_format', '?')}")
    print()
    if carriers:
        print(
            "  #    Fc (MHz)   B (MHz)   Fs_ch (kHz)     D    N_ch       Fichier IQ"
        )
        print("-" * 84)
        for carrier in carriers:
            print(
                f"{carrier['id']:3d} "
                f"{carrier['center_freq_hz']/1e6:10.4f} "
                f"{carrier['bandwidth_hz']/1e6:9.4f} "
                f"{carrier['iq_sample_rate_hz']/1e3:12.2f} "
                f"{carrier['decimation_factor']:5d} "
                f"{carrier['iq_n_samples']:8d}   "
                f"{carrier['iq_file']}"
            )
    else:
        print("  Aucune porteuse à canaliser.")
    total_mb = info.get("total_iq_bytes", 0) / 1e6
    print()
    print(f"  Volume IQ total     : {total_mb:10.2f} Mo")
    print(f"  JSON mis à jour     : {carriers_path}")
    if plot_path:
        print(f"  Figure              : {plot_path}")


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Canalisation des porteuses détectées : filtrage passe-bande, "
            "décimation et écriture des IQ par porteuse."
        )
    )
    parser.add_argument("--carriers", default=DEFAULT_CARRIERS,
                        help=f"Fichier de détection (défaut : {DEFAULT_CARRIERS})")
    parser.add_argument("--signal", default=None,
                        help="Fichier signal global (défaut : celui de carriers.json)")
    parser.add_argument("--params", default=None,
                        help=(
                            "Descripteur d'acquisition (F0, Fs) ou ancien "
                            "signal_params.json pour l'échelle "
                            "(défaut : celui de carriers.json)"
                        ))
    parser.add_argument("--outdir", default=None,
                        help=f"Répertoire des IQ par porteuse (défaut : {DEFAULT_OUTDIR})")
    parser.add_argument("--oversampling", type=float, default=DEFAULT_OVERSAMPLING,
                        help=f"Suréchantillonnage minimal (défaut : {DEFAULT_OVERSAMPLING})")
    parser.add_argument("--filter-margin", type=float,
                        default=DEFAULT_FILTER_MARGIN,
                        help=(
                            "Marge relative du filtre de canal par rapport "
                            "à la bande détectée "
                            f"(défaut : {DEFAULT_FILTER_MARGIN:g})"
                        ))
    parser.add_argument("--plot", default=DEFAULT_PLOT,
                        help=f"Figure récapitulative (défaut : {DEFAULT_PLOT})")
    parser.add_argument("--no-plot", action="store_true",
                        help="Ne génère pas la figure récapitulative")
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure récapitulative")
    parser.add_argument("--quiet", action="store_true",
                        help="Réduit les messages de progression")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        carriers_path = os.path.abspath(args.carriers)
        base_dir = os.path.dirname(carriers_path)
        data = load_carriers(carriers_path)

        source = data.get("source", {})
        params_path = _resolve_path(
            base_dir, args.params if args.params else source.get("params_file")
        )
        params = None
        if params_path and os.path.isfile(params_path):
            params = load_acquisition(params_path)
        output = (params or {}).get("output", {})

        signal_name = (
            args.signal
            or source.get("signal_file")
            or (params or {}).get("signal_file")
            or "signal.bin"
        )
        signal_path = _resolve_path(base_dir, signal_name)
        if signal_path is None or not os.path.isfile(signal_path):
            raise FileNotFoundError(
                f"Fichier signal introuvable : {signal_path or signal_name}"
            )

        # Format et échelle d'entrée : source de carriers.json, puis
        # descripteur d'acquisition, puis valeur par défaut.
        input_format = (
            source.get("format")
            or output.get("format")
            or (params or {}).get("format")
            or DEFAULT_FORMAT
        )
        input_scale = source.get("scale")
        if input_scale is None:
            input_scale = output.get("scale", output.get("full_scale"))
        if input_scale is None:
            input_scale = source.get("full_scale", DEFAULT_FULL_SCALE)
        input_scale = float(input_scale)
        if input_scale <= 0.0:
            raise ValueError("Facteur d'échelle d'entrée invalide.")

        input_full_scale = source.get("full_scale") or output.get("full_scale")

        # Nombre d'échantillons à analyser : le descripteur d'acquisition
        # fait foi, sinon le nombre enregistré par detect.py dans
        # carriers.json (qui reflète déjà la fenêtre analysée).
        declared_n_samples = (params or {}).get("n_samples")
        if declared_n_samples is None:
            declared_n_samples = source.get("n_samples")

        outdir = args.outdir
        if outdir is None:
            outdir = os.path.join(base_dir, DEFAULT_OUTDIR)
        elif not os.path.isabs(outdir):
            outdir = os.path.join(base_dir, outdir)

        carriers, info = channelize_carriers(
            data=data,
            signal_path=signal_path,
            input_scale=input_scale,
            outdir=outdir,
            base_dir=base_dir,
            input_format=input_format,
            input_full_scale=input_full_scale,
            oversampling=args.oversampling,
            filter_margin=args.filter_margin,
            n_samples=declared_n_samples,
            progress=not args.quiet,
        )

        update_carriers_json(carriers_path, data, carriers, info)

        plot_path = None
        if not args.no_plot:
            plot_path = args.plot
            if not os.path.isabs(plot_path):
                plot_path = os.path.join(base_dir, plot_path)
            try:
                plot_channels(
                    carriers=carriers,
                    base_dir=base_dir,
                    output_png=plot_path,
                    show=args.show,
                )
            except Exception as exc:
                print(f"[avertissement] Figure non générée : {exc}", file=sys.stderr)
                plot_path = None

        print_summary(carriers, info, carriers_path, plot_path)
    except Exception as exc:
        print(f"[erreur] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
