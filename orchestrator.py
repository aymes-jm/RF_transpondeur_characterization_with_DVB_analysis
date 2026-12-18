#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orchestrator.py
===============

Enchaîne les étapes du projet, de la simulation à la synthèse :

  1. ``transponder.py``  : simulation du signal et des porteuses ;
  2. ``detect.py``       : détection CFAR des supports ;
  3. ``channelize.py``   : filtrage/décimation par porteuse ;
  4. ``analyze.py``      : rythme symbole, rolloff, modulation ;
  5. ``demodulate.py``   : symboles synchronisés et bits ;
  6. ``dvb_detect.py``   : DVB-S2/S2X (SOF+PLS) puis DVB-S en recours QPSK ;
  7. ``summarize.py``    : spectre et vignettes de synthèse.

La **graine du générateur aléatoire est tirée au début** de chaque exécution
(``secrets.randbits``).  Elle est affichée, enregistrée dans le manifeste et
utilisée pour nommer le répertoire de run.  On peut la réimposer avec
``--seed`` pour rejouer exactement la même simulation.

Par défaut, chaque exécution crée un répertoire isolé :

    runs/run_<date>_seed<graine>/

ce qui évite d'écraser les fichiers du projet.  Utiliser ``--workdir .``
pour écrire dans le répertoire courant, éventuellement avec ``--clean``.

Exemples
--------
    python3 orchestrator.py
    python3 orchestrator.py --duration 0.05 --carriers 12
    python3 orchestrator.py --seed 123456789 --workdir runs/essai
    python3 orchestrator.py --modulations QPSK --qpsk-mode auto
    python3 orchestrator.py --dvb-share 1.0 --dvb-standards S2,S2X
    python3 orchestrator.py --workdir . --clean

Le script produit dans le répertoire de run :

  * les sorties de chaque étape (signal, JSON, figures, canaux, symboles) ;
  * ``orchestrator.log`` : journal complet de l'exécution ;
  * ``orchestrator_run.json`` : manifeste (graine, commandes, durées,
    statuts, sorties).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from acquisition import DEFAULT_FORMAT, FORMAT_FLOAT32, FORMAT_INT16
from detect import (
    DEFAULT_CFAR_MODE,
    DEFAULT_COARSE_THRESHOLD_DB,
    DEFAULT_MERGE_DIP_DB,
    DEFAULT_MERGE_MAX_GAP_RATIO,
    DEFAULT_MIN_BANDWIDTH_HZ,
    DEFAULT_MIN_PEAK_DISTANCE_HZ,
    DEFAULT_PSD_MIN_AVERAGES,
    TARGET_DF_HZ,
)
from transponder import (
    ABSOLUTE_MAX_CARRIERS,
    ABSOLUTE_MIN_CARRIERS,
    DEFAULT_SNR_MAX_DB,
    DEFAULT_SNR_MIN_DB,
    MAX_CARRIERS,
    MIN_CARRIERS,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

VERSION = "1.0"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_DURATION = 0.1
DEFAULT_F0 = 0.0
DEFAULT_FS = 40.0e6
DEFAULT_BANDWIDTH = 40.0e6
DEFAULT_IQ_FORMAT = DEFAULT_FORMAT
DEFAULT_PEAK_FRACTION = 0.5

LOG_NAME = "orchestrator.log"
MANIFEST_NAME = "orchestrator_run.json"

# Fichiers/dossiers générés par le pipeline, utilisés par --clean.
GENERATED_PATHS = [
    "signal.bin",
    "acquisition.json",
    "signal_params.json",
    "spectrum.png",
    "carriers.json",
    "detection.png",
    "channels",
    "channels.png",
    "analysis.png",
    "cyclospectrum.png",
    "symbols",
    "constellations.png",
    "dvb_s_ts",
    "summary.png",
    LOG_NAME,
    MANIFEST_NAME,
]

# Sorties principales attendues à la fin.
REQUIRED_OUTPUTS = [
    "signal.bin",
    "acquisition.json",
    "signal_params.json",
    "carriers.json",
    "summary.png",
]

# Sorties optionnelles selon le nombre de porteuses.
OPTIONAL_OUTPUTS = [
    "channels",
    "symbols",
    "detection.png",
    "channels.png",
    "analysis.png",
    "cyclospectrum.png",
    "constellations.png",
    "dvb_s_ts",
]


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def utc_now() -> str:
    """Date/heure UTC au format ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def draw_seed() -> int:
    """Tire une graine aléatoire sur 32 bits."""
    return int(secrets.randbits(32))


def _size_of(path: str) -> int:
    """Taille d'un fichier ou d'un répertoire en octets."""
    if os.path.isfile(path):
        try:
            return int(os.path.getsize(path))
        except OSError:
            return 0
    if os.path.isdir(path):
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += int(os.path.getsize(os.path.join(root, name)))
                except OSError:
                    pass
        return total
    return 0


def _count_files(path: str) -> int:
    if os.path.isfile(path):
        return 1
    if not os.path.isdir(path):
        return 0
    count = 0
    for _root, _dirs, files in os.walk(path):
        count += len(files)
    return count


def _describe_output(workdir: str, name: str) -> Dict[str, Any]:
    """Décrit une sortie relative au répertoire de run."""
    path = os.path.join(workdir, name)
    info: Dict[str, Any] = {
        "path": name,
        "exists": os.path.exists(path),
        "size_bytes": _size_of(path),
    }
    if os.path.isdir(path):
        info["n_files"] = _count_files(path)
    return info


def _remove_generated(workdir: str) -> None:
    """Supprime les sorties connues du pipeline dans ``workdir``."""
    for name in GENERATED_PATHS:
        path = os.path.join(workdir, name)
        if not os.path.lexists(path):
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def _write_manifest(path: str, manifest: Dict[str, Any]) -> None:
    """Écrit le manifeste de façon atomique."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    tmp_path = os.path.join(directory, f".{os.path.basename(path)}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _fmt_mhz(value: float) -> str:
    return f"{value / 1e6:.3f} MHz"


# ---------------------------------------------------------------------------
# Construction des commandes
# ---------------------------------------------------------------------------

def build_commands(
    seed: int,
    duration: float,
    fs: float,
    bandwidth: float,
    n_carriers: Optional[int],
    show: bool,
    modulations: Optional[str] = None,
    dvb_share: Optional[float] = None,
    dvb_standards: Optional[str] = None,
    dvb_pilots: str = "auto",
    qpsk_mode: Optional[str] = None,
    iq_format: str = DEFAULT_IQ_FORMAT,
    peak_fraction: float = DEFAULT_PEAK_FRACTION,
    detector: str = "cfar",
    unet_checkpoint: Optional[str] = None,
    unet_repo: Optional[str] = None,
    unet_device: str = "auto",
    unet_min_snr_db: float = 0.0,
    unet_threshold: Optional[float] = None,
    unet_min_interval_bins: Optional[int] = None,
    unet_max_hole_bins: Optional[int] = None,
    unet_refine_edges: bool = True,
    cfar_mode: str = DEFAULT_CFAR_MODE,
    coarse_threshold_db: float = DEFAULT_COARSE_THRESHOLD_DB,
    merge_dip_db: float = DEFAULT_MERGE_DIP_DB,
    merge_max_gap_ratio: float = DEFAULT_MERGE_MAX_GAP_RATIO,
    target_df_hz: float = TARGET_DF_HZ,
    psd_min_averages: int = DEFAULT_PSD_MIN_AVERAGES,
    min_peak_distance_hz: float = DEFAULT_MIN_PEAK_DISTANCE_HZ,
    min_bandwidth_hz: float = DEFAULT_MIN_BANDWIDTH_HZ,
    min_carriers: int = MIN_CARRIERS,
    max_carriers: int = MAX_CARRIERS,
    snr_min_db: float = DEFAULT_SNR_MIN_DB,
    snr_max_db: float = DEFAULT_SNR_MAX_DB,
) -> List[Tuple[str, str, str, List[str]]]:
    """Retourne la liste ``(nom, script, description, arguments)``."""
    sim_args = [
        "--duration", f"{duration:g}",
        "--f0", f"{DEFAULT_F0:g}",
        "--fs", f"{fs:g}",
        "--bandwidth", f"{bandwidth:g}",
        "--format", iq_format,
        "--peak-fraction", f"{peak_fraction:g}",
        "--seed", str(seed),
        "--output", "signal.bin",
        "--json", "signal_params.json",
        "--descriptor", "acquisition.json",
        "--spectrum", "spectrum.png",
        "--no-show",
    ]
    if n_carriers is not None:
        sim_args.extend(["--carriers", str(n_carriers)])
    sim_args.extend([
        "--carriers-min", str(min_carriers),
        "--carriers-max", str(max_carriers),
        "--snr-min-db", f"{snr_min_db:g}",
        "--snr-max-db", f"{snr_max_db:g}",
    ])
    if modulations:
        sim_args.extend(["--modulations", modulations])
    if dvb_share is not None:
        sim_args.extend(["--dvb-share", f"{dvb_share:g}"])
    if dvb_standards:
        sim_args.extend(["--dvb-standards", dvb_standards])
    sim_args.extend(["--dvb-pilots", str(dvb_pilots)])
    if qpsk_mode:
        sim_args.extend(["--qpsk-mode", qpsk_mode])

    detect_args = [
        "--signal", "signal.bin",
        "--descriptor", "acquisition.json",
        "--output", "carriers.json",
        "--plot", "detection.png",
        "--no-show",
        "--detector", detector,
    ]
    if detector == "unet":
        if unet_checkpoint:
            detect_args.extend(["--unet-checkpoint", unet_checkpoint])
        if unet_repo:
            detect_args.extend(["--unet-repo", unet_repo])
        detect_args.extend(["--unet-device", unet_device])
        detect_args.extend(["--unet-min-snr-db", f"{unet_min_snr_db:g}"])
        if unet_threshold is not None:
            detect_args.extend(["--unet-threshold", f"{unet_threshold:g}"])
        if unet_min_interval_bins is not None:
            detect_args.extend([
                "--unet-min-interval-bins", str(unet_min_interval_bins)
            ])
        if unet_max_hole_bins is not None:
            detect_args.extend([
                "--unet-max-hole-bins", str(unet_max_hole_bins)
            ])
        if not unet_refine_edges:
            detect_args.append("--no-unet-refine-edges")
    else:
        detect_args.extend([
            "--cfar-mode", cfar_mode,
            "--coarse-threshold-db", f"{coarse_threshold_db:g}",
            "--merge-dip-db", f"{merge_dip_db:g}",
            "--merge-max-gap-ratio", f"{merge_max_gap_ratio:g}",
            "--target-df-hz", f"{target_df_hz:g}",
            "--psd-min-averages", str(psd_min_averages),
            "--min-peak-distance-hz", f"{min_peak_distance_hz:g}",
            "--min-bandwidth-hz", f"{min_bandwidth_hz:g}",
        ])

    channelize_args = [
        "--carriers", "carriers.json",
        "--signal", "signal.bin",
        "--params", "acquisition.json",
        "--outdir", "channels",
        "--plot", "channels.png",
    ]

    analyze_args = [
        "--carriers", "carriers.json",
        "--plot", "analysis.png",
        "--cyclo-plot", "cyclospectrum.png",
    ]

    demodulate_args = [
        "--carriers", "carriers.json",
        "--outdir", "symbols",
        "--plot", "constellations.png",
    ]

    dvb_detect_args = [
        "--carriers", "carriers.json",
        "--ts-dir", "dvb_s_ts",
        "--frames-dir", "dvb_frames",
        "--quiet",
    ]

    summarize_args = [
        "--carriers", "carriers.json",
        "--signal", "signal.bin",
        "--params", "acquisition.json",
        "--output", "summary.png",
    ]
    if not show:
        summarize_args.append("--no-show")

    return [
        ("simulate", "transponder.py",
         "Simulation du transpondeur et du signal IQ",
         sim_args),
        ("detect", "detect.py",
         "Détection CFAR des porteuses",
         detect_args),
        ("channelize", "channelize.py",
         "Filtrage passe-bande et décimation par porteuse",
         channelize_args),
        ("analyze", "analyze.py",
         "Mesure du rythme symbole, du rolloff et de la modulation",
         analyze_args),
        ("demodulate", "demodulate.py",
         "Démodulation : symboles synchronisés et bits",
         demodulate_args),
        ("dvb_detect", "dvb_detect.py",
         "Détection DVB-S2/S2X : MODCOD et pilotes",
         dvb_detect_args),
        ("summarize", "summarize.py",
         "Synthèse : spectre et vignettes des porteuses",
         summarize_args),
    ]


# ---------------------------------------------------------------------------
# Exécution d'une étape
# ---------------------------------------------------------------------------

def run_step(
    index: int,
    total: int,
    name: str,
    script: str,
    description: str,
    step_args: List[str],
    workdir: str,
    seed: int,
    show: bool,
    quiet: bool,
    log_fh,
    manifest: Dict[str, Any],
    manifest_path: str,
) -> int:
    """Exécute une étape et met à jour le manifeste.

    Retourne le code de retour du sous-processus (0 = succès).
    """
    script_path = os.path.join(SCRIPT_DIR, script)
    command = [sys.executable, script_path] + step_args
    command_display = shlex.join(command)

    started_at = utc_now()
    t0 = time.perf_counter()

    step_record: Dict[str, Any] = {
        "index": index,
        "name": name,
        "description": description,
        "script": script,
        "command": command,
        "started_at": started_at,
        "status": "running",
        "returncode": None,
        "elapsed_s": None,
    }
    manifest["steps"].append(step_record)
    _write_manifest(manifest_path, manifest)

    header = (
        f"\n[{index}/{total}] {description}\n"
        f"      script : {script}\n"
        f"      graine : {seed}\n"
    )
    log_fh.write(header)
    log_fh.flush()
    if not quiet:
        print(header.rstrip())
    else:
        print(f"[{index}/{total}] {description}")

    env = os.environ.copy()
    # Toutes les étapes sont headless, sauf la synthèse finale si --show.
    if show and name == "summarize":
        env.pop("MPLBACKEND", None)
    else:
        env["MPLBACKEND"] = "Agg"

    log_fh.write(f"      commande : {command_display}\n")
    log_fh.flush()

    try:
        result = subprocess.run(
            command,
            cwd=workdir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        returncode = int(result.returncode)
        stdout = result.stdout or ""
        stderr = result.stderr or ""
    except Exception as exc:
        returncode = 1
        stdout = ""
        stderr = f"[orchestrator] Exception pendant l'exécution : {exc}\n"

    elapsed = time.perf_counter() - t0
    finished_at = utc_now()

    if stdout:
        log_fh.write(stdout)
        if not quiet:
            print(stdout.rstrip())
    if stderr:
        log_fh.write(stderr)
        if not quiet:
            print(stderr.rstrip(), file=sys.stderr)
    log_fh.flush()

    step_record.update({
        "finished_at": finished_at,
        "status": "success" if returncode == 0 else "failed",
        "returncode": returncode,
        "elapsed_s": round(elapsed, 3),
    })
    manifest["steps"][-1] = step_record
    _write_manifest(manifest_path, manifest)

    if returncode == 0:
        print(f"      -> OK ({elapsed:.1f} s)")
    else:
        print(f"      -> ÉCHEC (code {returncode}, {elapsed:.1f} s)")

    return returncode


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Enchaîne transponder.py, detect.py, channelize.py, analyze.py, "
            "demodulate.py, dvb_detect.py et summarize.py avec une graine "
            "aléatoire."
        )
    )
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION,
                        help=f"Durée simulée en secondes (défaut : {DEFAULT_DURATION})")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS,
                        help=f"Fréquence d'échantillonnage en Hz (défaut : {DEFAULT_FS:g})")
    parser.add_argument("--bandwidth", type=float, default=DEFAULT_BANDWIDTH,
                        help=f"Bande du transpondeur en Hz (défaut : {DEFAULT_BANDWIDTH:g})")
    parser.add_argument("--format", dest="iq_format", default=DEFAULT_IQ_FORMAT,
                        choices=(FORMAT_INT16, FORMAT_FLOAT32),
                        help=(
                            "Format des IQ simulés : int16_le ou float32_le "
                            f"(défaut : {DEFAULT_IQ_FORMAT})."
                        ))
    parser.add_argument("--peak-fraction", type=float,
                        default=DEFAULT_PEAK_FRACTION,
                        help=(
                            "Fraction de pleine échelle visée pour le pic "
                            f"(défaut : {DEFAULT_PEAK_FRACTION:g}, soit 6 dB "
                            "de recul pour int16_le)."
                        ))
    parser.add_argument("--cfar-mode",
                        choices=("auto", "radiometer", "fixed"),
                        default=DEFAULT_CFAR_MODE,
                        help=(
                            "Mode de détection des porteuses : auto, "
                            "radiometer (porteuses très larges / faibles "
                            f"SNR) ou fixed (défaut : {DEFAULT_CFAR_MODE})."
                        ))
    parser.add_argument("--detector",
                        choices=("cfar", "unet"),
                        default="cfar",
                        help=(
                            "Détecteur de l'étape 2 : cfar (défaut) ou unet "
                            "(U-Net 1D de RF_ML_detection, PyTorch requis)."
                        ))
    parser.add_argument("--unet-checkpoint", default=None,
                        help="Checkpoint U-Net (défaut : auto).")
    parser.add_argument("--unet-repo", default=None,
                        help="Répertoire de RF_ML_detection (défaut : auto).")
    parser.add_argument("--unet-device", default="auto",
                        metavar="auto|cpu|cuda[:N]",
                        help="Périphérique d'inférence U-Net (défaut : auto).")
    parser.add_argument("--unet-min-snr-db", type=float, default=0.0,
                        help=(
                            "SNR minimal d'une porteuse U-Net conservée "
                            "(défaut : 0 dB)."
                        ))
    parser.add_argument("--unet-threshold", type=float, default=None,
                        help="Seuil de probabilité U-Net (défaut : checkpoint).")
    parser.add_argument("--unet-min-interval-bins", type=int, default=None,
                        help="Largeur minimale d'un intervalle U-Net en bins.")
    parser.add_argument("--unet-max-hole-bins", type=int, default=None,
                        help="Trou maximal comblé dans un intervalle U-Net.")
    parser.add_argument("--no-unet-refine-edges",
                        dest="unet_refine_edges",
                        action="store_false",
                        default=True,
                        help="Conserve le masque U-Net brut sans affinage PSD.")
    parser.add_argument("--coarse-threshold-db", type=float,
                        default=DEFAULT_COARSE_THRESHOLD_DB,
                        help=(
                            "Seuil de la passe grossière CFAR "
                            f"(défaut : {DEFAULT_COARSE_THRESHOLD_DB:g})."
                        ))
    parser.add_argument("--merge-dip-db", type=float,
                        default=DEFAULT_MERGE_DIP_DB,
                        help=(
                            "Creux maximal de fusion des supports "
                            f"(défaut : {DEFAULT_MERGE_DIP_DB:g} dB)."
                        ))
    parser.add_argument("--merge-max-gap-ratio", type=float,
                        default=DEFAULT_MERGE_MAX_GAP_RATIO,
                        help=(
                            "Largeur maximale du creux relative à la plus "
                            "petite largeur de support "
                            f"(défaut : {DEFAULT_MERGE_MAX_GAP_RATIO:g})."
                        ))
    parser.add_argument("--target-df-hz", type=float,
                        default=TARGET_DF_HZ,
                        help=(
                            "Résolution visée de la PSD de Welch, en Hz "
                            f"(défaut : {TARGET_DF_HZ:g}). Une valeur plus "
                            "faible affine la détection des porteuses "
                            "étroites accolées."
                        ))
    parser.add_argument("--psd-min-averages", type=int,
                        default=DEFAULT_PSD_MIN_AVERAGES,
                        help=(
                            "Nombre minimal de segments Welch lors du choix "
                            "automatique de nperseg "
                            f"(défaut : {DEFAULT_PSD_MIN_AVERAGES})."
                        ))
    parser.add_argument("--min-peak-distance-hz", type=float,
                        default=DEFAULT_MIN_PEAK_DISTANCE_HZ,
                        help=(
                            "Distance minimale entre deux pics, en Hz "
                            f"(défaut : {DEFAULT_MIN_PEAK_DISTANCE_HZ/1e3:g} kHz ; "
                            "0 = limite de résolution)."
                        ))
    parser.add_argument("--min-bandwidth-hz", type=float,
                        default=DEFAULT_MIN_BANDWIDTH_HZ,
                        help=(
                            "Largeur minimale publiée d'une porteuse, en Hz "
                            f"(défaut : {DEFAULT_MIN_BANDWIDTH_HZ/1e3:g} kHz ; "
                            "la résolution impose au moins 2 bins)."
                        ))
    parser.add_argument("--carriers", type=int, default=None,
                        help=(
                            f"Nombre exact de porteuses "
                            f"({ABSOLUTE_MIN_CARRIERS} à "
                            f"{ABSOLUTE_MAX_CARRIERS}). Si absent, le "
                            "simulateur en tire un au hasard entre "
                            "--carriers-min et --carriers-max."
                        ))
    parser.add_argument("--carriers-min", type=int, default=MIN_CARRIERS,
                        help=(
                            "Nombre minimal de porteuses tiré lorsque "
                            f"--carriers est absent (défaut : {MIN_CARRIERS})."
                        ))
    parser.add_argument("--carriers-max", type=int, default=MAX_CARRIERS,
                        help=(
                            "Nombre maximal de porteuses tiré lorsque "
                            f"--carriers est absent (défaut : {MAX_CARRIERS})."
                        ))
    parser.add_argument("--snr-min-db", type=float, default=DEFAULT_SNR_MIN_DB,
                        help=(
                            "Borne inférieure globale de SNR en dB "
                            f"(défaut : {DEFAULT_SNR_MIN_DB:g})."
                        ))
    parser.add_argument("--snr-max-db", type=float, default=DEFAULT_SNR_MAX_DB,
                        help=(
                            "Borne supérieure globale de SNR en dB "
                            f"(défaut : {DEFAULT_SNR_MAX_DB:g})."
                        ))
    parser.add_argument("--modulations", type=str, default=None,
                        help=(
                            "Liste de modulations séparées par des virgules, "
                            "parmi QPSK,OQPSK,8PSK,8APSK,16QAM,16APSK,"
                            "32APSK,64APSK "
                            "(défaut : toutes)."
                        ))
    parser.add_argument("--dvb-share", type=float, default=None,
                        help=(
                            "Fraction des porteuses NON QPSK portant un "
                            "MODCOD DVB-S2/S2X (défaut : 0.5). Les QPSK "
                            "suivent la répartition 1/2 DVB-S, 1/4 DVB-S2/S2X, "
                            "1/4 non structuré."
                        ))
    parser.add_argument("--dvb-standards", type=str, default=None,
                        help=(
                            "Normes DVB-S2/S2X simulées, séparées par des "
                            "virgules (S2, S2X ; défaut : S2,S2X)."
                        ))
    parser.add_argument("--dvb-pilots", type=str, default="auto",
                        choices=("auto", "0", "1"),
                        help=(
                            "Pilotes DVB-S2/S2X : auto, 0 (aucun) ou 1. "
                            "Dans le simulateur, les symboles de pilote "
                            "sont aléatoires comme le payload."
                        ))
    parser.add_argument("--qpsk-mode", type=str, default=None,
                        choices=("auto", "dvbs", "dvbs2", "plain"),
                        help=(
                            "Classe des porteuses QPSK : auto = 1/2 DVB-S, "
                            "1/4 DVB-S2/S2X, 1/4 non structuré (défaut) ; "
                            "dvbs, dvbs2 ou plain forcent une classe."
                        ))
    parser.add_argument("--seed", type=int, default=None,
                        help=(
                            "Graine imposée. Si absente, une graine aléatoire "
                            "est tirée au début."
                        ))
    parser.add_argument("--workdir", default=None,
                        help=(
                            "Répertoire de run. Par défaut : "
                            "runs/run_<date>_seed<graine>/ sous le projet."
                        ))
    parser.add_argument("--clean", action="store_true",
                        help=(
                            "Supprime les sorties générées existantes dans le "
                            "répertoire de run avant de commencer."
                        ))
    parser.add_argument("--show", action="store_true",
                        help="Affiche la figure de synthèse finale.")
    parser.add_argument("--quiet", action="store_true",
                        help="Réduit la sortie des sous-processus sur la console "
                             "(le journal reste complet).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Validation des paramètres.
    if args.duration <= 0.0:
        print("[erreur] --duration doit être positif.", file=sys.stderr)
        return 2
    if args.fs <= 0.0 or args.bandwidth <= 0.0:
        print("[erreur] --fs et --bandwidth doivent être positifs.", file=sys.stderr)
        return 2
    if args.fs < args.bandwidth:
        print(
            "[erreur] --fs doit être supérieur ou égal à --bandwidth.",
            file=sys.stderr,
        )
        return 2
    if not (0.0 < args.peak_fraction <= 1.0):
        print("[erreur] --peak-fraction doit être dans ]0, 1].", file=sys.stderr)
        return 2
    if (
        args.coarse_threshold_db < 0.0
        or args.merge_dip_db < 0.0
        or args.merge_max_gap_ratio < 0.0
        or args.min_peak_distance_hz < 0.0
    ):
        print(
            "[erreur] les paramètres CFAR de fusion/occupation doivent "
            "être positifs ou nuls.",
            file=sys.stderr,
        )
        return 2
    if args.target_df_hz <= 0.0:
        print(
            "[erreur] --target-df-hz doit être strictement positif.",
            file=sys.stderr,
        )
        return 2
    if args.psd_min_averages < 1:
        print(
            "[erreur] --psd-min-averages doit être ≥ 1.",
            file=sys.stderr,
        )
        return 2
    if args.min_bandwidth_hz <= 0.0:
        print(
            "[erreur] --min-bandwidth-hz doit être > 0.",
            file=sys.stderr,
        )
        return 2
    if args.carriers is not None and not (
        ABSOLUTE_MIN_CARRIERS <= args.carriers <= ABSOLUTE_MAX_CARRIERS
    ):
        print(
            f"[erreur] --carriers doit être compris entre "
            f"{ABSOLUTE_MIN_CARRIERS} et {ABSOLUTE_MAX_CARRIERS}.",
            file=sys.stderr,
        )
        return 2
    if not (
        ABSOLUTE_MIN_CARRIERS
        <= args.carriers_min
        <= args.carriers_max
        <= ABSOLUTE_MAX_CARRIERS
    ):
        print(
            "[erreur] --carriers-min/--carriers-max doivent vérifier "
            f"{ABSOLUTE_MIN_CARRIERS} ≤ min ≤ max ≤ "
            f"{ABSOLUTE_MAX_CARRIERS}.",
            file=sys.stderr,
        )
        return 2
    if args.snr_max_db < args.snr_min_db:
        print(
            "[erreur] --snr-min-db doit être inférieur ou égal à "
            "--snr-max-db.",
            file=sys.stderr,
        )
        return 2
    if args.seed is not None and args.seed < 0:
        print("[erreur] --seed doit être un entier positif ou nul.", file=sys.stderr)
        return 2
    if args.dvb_share is not None and not (0.0 <= args.dvb_share <= 1.0):
        print("[erreur] --dvb-share doit être dans [0, 1].", file=sys.stderr)
        return 2
    if args.dvb_standards:
        standards = [
            s.strip().upper().replace("DVB-", "")
            for s in args.dvb_standards.split(",") if s.strip()
        ]
        if not standards or any(s not in ("S2", "S2X") for s in standards):
            print("[erreur] --dvb-standards doit contenir S2 et/ou S2X.",
                  file=sys.stderr)
            return 2

    # Graine : aléatoire par défaut, imposée avec --seed.
    seed_source = "cli" if args.seed is not None else "random"
    seed = int(args.seed) if args.seed is not None else draw_seed()

    # Répertoire de run.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.workdir:
        workdir = os.path.abspath(os.path.expanduser(args.workdir))
    else:
        run_name = f"run_{timestamp}_seed{seed}"
        workdir = os.path.join(SCRIPT_DIR, "runs", run_name)
        suffix = 1
        while os.path.exists(workdir):
            workdir = os.path.join(SCRIPT_DIR, "runs", f"{run_name}_{suffix}")
            suffix += 1

    try:
        os.makedirs(workdir, exist_ok=True)
    except Exception as exc:
        print(f"[erreur] Impossible de créer le répertoire {workdir} : {exc}", file=sys.stderr)
        return 1

    if args.clean:
        try:
            _remove_generated(workdir)
        except Exception as exc:
            print(f"[erreur] Nettoyage impossible dans {workdir} : {exc}", file=sys.stderr)
            return 1

    log_path = os.path.join(workdir, LOG_NAME)
    manifest_path = os.path.join(workdir, MANIFEST_NAME)

    try:
        log_fh = open(log_path, "w", encoding="utf-8")
    except Exception as exc:
        print(f"[erreur] Impossible d'ouvrir le journal {log_path} : {exc}", file=sys.stderr)
        return 1

    started_at = utc_now()
    t_start = time.perf_counter()

    manifest: Dict[str, Any] = {
        "script": "orchestrator.py",
        "version": VERSION,
        "status": "running",
        "seed": seed,
        "seed_source": seed_source,
        "started_at": started_at,
        "finished_at": None,
        "elapsed_s": None,
        "workdir": workdir,
        "script_dir": SCRIPT_DIR,
        "parameters": {
            "duration_s": float(args.duration),
            "fs_hz": float(args.fs),
            "bandwidth_hz": float(args.bandwidth),
            "iq_format": args.iq_format,
            "peak_fraction": float(args.peak_fraction),
            "detector": args.detector,
            "unet_checkpoint": args.unet_checkpoint,
            "unet_repo": args.unet_repo,
            "unet_device": args.unet_device,
            "unet_min_snr_db": float(args.unet_min_snr_db),
            "unet_threshold": args.unet_threshold,
            "unet_min_interval_bins": args.unet_min_interval_bins,
            "unet_max_hole_bins": args.unet_max_hole_bins,
            "unet_refine_edges": bool(args.unet_refine_edges),
            "cfar_mode": args.cfar_mode,
            "coarse_threshold_db": float(args.coarse_threshold_db),
            "merge_dip_db": float(args.merge_dip_db),
            "merge_max_gap_ratio": float(args.merge_max_gap_ratio),
            "target_df_hz": float(args.target_df_hz),
            "psd_min_averages": int(args.psd_min_averages),
            "min_peak_distance_hz": float(args.min_peak_distance_hz),
            "min_bandwidth_hz": float(args.min_bandwidth_hz),
            "carriers_requested": args.carriers,
            "modulations_requested": args.modulations,
            "dvb_share_requested": args.dvb_share,
            "dvb_standards_requested": args.dvb_standards,
            "qpsk_mode_requested": args.qpsk_mode,
        },
        "steps": [],
        "outputs": {},
        "warnings": [],
    }
    _write_manifest(manifest_path, manifest)

    def log_line(message: str = "", console: bool = True) -> None:
        log_fh.write(message + "\n")
        log_fh.flush()
        if console:
            print(message)

    log_line("=" * 78)
    log_line(f"orchestrator.py v{VERSION}")
    log_line(f"Début             : {started_at}")
    log_line(f"Graine            : {seed} ({'imposée' if seed_source == 'cli' else 'aléatoire'})")
    log_line(f"Répertoire de run : {workdir}")
    log_line(f"Durée             : {args.duration:g} s")
    log_line(f"Fs                : {_fmt_mhz(args.fs)}")
    log_line(f"Bande             : {_fmt_mhz(args.bandwidth)}")
    log_line(f"Format I/Q        : {args.iq_format}")
    log_line(f"Pic / pleine éch. : {args.peak_fraction:g}")
    if args.detector == "cfar":
        log_line(f"Mode CFAR         : {args.cfar_mode}")
    else:
        log_line(
            f"Détecteur         : U-Net 1D "
            f"({args.unet_checkpoint or 'checkpoint auto'})"
        )
    log_line(
        f"Fusion CFAR       : creux ≤ {args.merge_dip_db:g} dB, "
        f"largeur ≤ {args.merge_max_gap_ratio:g} × support"
    )
    log_line(
        f"Résolution PSD    : df ≈ {args.target_df_hz:g} Hz, "
        f"moyennes ≥ {args.psd_min_averages}, "
        f"distance pics ≥ {args.min_peak_distance_hz/1e3:g} kHz, "
        f"largeur min. {args.min_bandwidth_hz/1e3:g} kHz"
    )
    if args.carriers is None:
        log_line("Porteuses         : aléatoire 10–30 (généré par transponder.py)")
    else:
        log_line(f"Porteuses         : {args.carriers} demandée(s)")
    if args.modulations:
        log_line(f"Modulations       : {args.modulations}")
    else:
        log_line("Modulations       : toutes (QPSK, OQPSK, 8PSK, 8APSK, 16QAM, 16APSK, 32APSK, 64APSK)")
    if args.dvb_share is None:
        log_line("DVB non QPSK      : valeur par défaut de transponder.py (0.5)")
    else:
        log_line(f"DVB non QPSK      : fraction {args.dvb_share:g}")
    if args.dvb_standards:
        log_line(f"Normes DVB-S2/S2X : {args.dvb_standards}")
    log_line(
        "Porteuses QPSK    : 1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 non structuré"
        + (f" (mode {args.qpsk_mode})" if args.qpsk_mode else "")
    )
    log_line("=" * 78)

    print()
    print(f"[orchestrator] Graine {'imposée' if seed_source == 'cli' else 'aléatoire'} : {seed}")
    print(f"[orchestrator] Répertoire de run : {workdir}")
    print()

    commands = build_commands(
        seed=seed,
        duration=args.duration,
        fs=args.fs,
        bandwidth=args.bandwidth,
        n_carriers=args.carriers,
        show=args.show,
        modulations=args.modulations,
        dvb_share=args.dvb_share,
        dvb_standards=args.dvb_standards,
        dvb_pilots=args.dvb_pilots,
        qpsk_mode=args.qpsk_mode,
        iq_format=args.iq_format,
        peak_fraction=args.peak_fraction,
        detector=args.detector,
        unet_checkpoint=args.unet_checkpoint,
        unet_repo=args.unet_repo,
        unet_device=args.unet_device,
        unet_min_snr_db=args.unet_min_snr_db,
        unet_threshold=args.unet_threshold,
        unet_min_interval_bins=args.unet_min_interval_bins,
        unet_max_hole_bins=args.unet_max_hole_bins,
        unet_refine_edges=args.unet_refine_edges,
        cfar_mode=args.cfar_mode,
        coarse_threshold_db=args.coarse_threshold_db,
        merge_dip_db=args.merge_dip_db,
        merge_max_gap_ratio=args.merge_max_gap_ratio,
        target_df_hz=args.target_df_hz,
        psd_min_averages=args.psd_min_averages,
        min_peak_distance_hz=args.min_peak_distance_hz,
        min_bandwidth_hz=args.min_bandwidth_hz,
        min_carriers=args.carriers_min,
        max_carriers=args.carriers_max,
        snr_min_db=args.snr_min_db,
        snr_max_db=args.snr_max_db,
    )

    # Vérifie la présence des scripts avant de démarrer.
    missing = [
        script for _name, script, _desc, _args in commands
        if not os.path.isfile(os.path.join(SCRIPT_DIR, script))
    ]
    if missing:
        message = f"Scripts manquants dans {SCRIPT_DIR} : {', '.join(missing)}"
        log_line(f"[erreur] {message}")
        manifest["status"] = "failed"
        manifest["finished_at"] = utc_now()
        manifest["error"] = message
        _write_manifest(manifest_path, manifest)
        log_fh.close()
        print(f"[erreur] {message}", file=sys.stderr)
        return 1

    total = len(commands)
    error_code = 0

    try:
        for index, (name, script, description, step_args) in enumerate(commands, start=1):
            rc = run_step(
                index=index,
                total=total,
                name=name,
                script=script,
                description=description,
                step_args=step_args,
                workdir=workdir,
                seed=seed,
                show=args.show,
                quiet=args.quiet,
                log_fh=log_fh,
                manifest=manifest,
                manifest_path=manifest_path,
            )

            # Après la simulation, récupère le nombre réel de porteuses.
            if name == "simulate" and rc == 0:
                params = _read_json(os.path.join(workdir, "signal_params.json"))
                if params:
                    manifest["parameters"]["n_carriers_simulated"] = params.get("n_carriers")
                    for warning in params.get("warnings", []) or []:
                        manifest["warnings"].append(str(warning))
                acquisition = _read_json(
                    os.path.join(workdir, "acquisition.json")
                )
                if acquisition:
                    manifest["parameters"]["f0_hz"] = acquisition.get("f0_hz")
                    manifest["parameters"]["sample_rate_hz"] = acquisition.get(
                        "sample_rate_hz"
                    )
                    manifest["parameters"]["iq_format"] = acquisition.get(
                        "format", manifest["parameters"].get("iq_format")
                    )

            # Après la détection, récupère le nombre détecté.
            if name == "detect" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    manifest["parameters"]["n_carriers_detected"] = carriers_data.get("n_carriers")
                    if int(carriers_data.get("n_carriers", 0) or 0) == 0:
                        manifest["warnings"].append("Aucune porteuse détectée.")

            # Après l'analyse et la démodulation, récupère les bilans.
            if name == "analyze" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    analysis = carriers_data.get("analysis", {})
                    manifest["parameters"]["n_analyzed"] = analysis.get("n_analyzed")
            if name == "demodulate" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    demod = carriers_data.get("demodulation", {})
                    manifest["parameters"]["n_demodulated"] = demod.get("n_demodulated")
            if name == "dvb_detect" and rc == 0:
                carriers_data = _read_json(os.path.join(workdir, "carriers.json"))
                if carriers_data:
                    dvb = carriers_data.get("dvb_detection", {})
                    manifest["parameters"]["n_dvb_detected"] = dvb.get("n_detected")
                    manifest["parameters"]["n_dvb_s"] = dvb.get("n_dvb_s")
                    manifest["parameters"]["n_dvb_s2"] = dvb.get("n_dvb_s2")
                    manifest["parameters"]["n_dvb_s2x"] = dvb.get("n_dvb_s2x")
                    manifest["parameters"]["n_ts_written"] = dvb.get(
                        "n_ts_written"
                    )

            _write_manifest(manifest_path, manifest)

            if rc != 0:
                error_code = rc
                manifest["status"] = "failed"
                manifest["error"] = f"Étape '{name}' en échec (code {rc})."
                log_line(f"\n[orchestrator] ÉCHEC à l'étape '{name}' (code {rc}).")
                break
    except KeyboardInterrupt:
        error_code = 130
        manifest["status"] = "interrupted"
        manifest["error"] = "Interruption par l'utilisateur."
        log_line("\n[orchestrator] Interrompu par l'utilisateur.")
    except Exception as exc:
        error_code = 1
        manifest["status"] = "failed"
        manifest["error"] = f"Exception dans l'orchestrateur : {exc}"
        log_line(f"\n[orchestrator] Exception : {exc}")

    finished_at = utc_now()
    total_elapsed = time.perf_counter() - t_start

    # Inventaire des sorties.
    outputs: Dict[str, Any] = {}
    for name in REQUIRED_OUTPUTS + OPTIONAL_OUTPUTS:
        outputs[name] = _describe_output(workdir, name)
    manifest["outputs"] = outputs

    if error_code == 0:
        # Vérifie les sorties indispensables.
        missing_required = [
            name for name in REQUIRED_OUTPUTS
            if not outputs.get(name, {}).get("exists")
        ]
        if missing_required:
            error_code = 1
            manifest["status"] = "failed"
            manifest["error"] = (
                "Sorties indispensables manquantes : "
                + ", ".join(missing_required)
            )
            manifest["warnings"].append(manifest["error"])
            log_line(f"\n[orchestrator] {manifest['error']}")
        else:
            manifest["status"] = "success"
    else:
        if manifest.get("status") == "running":
            manifest["status"] = "failed"

    manifest["finished_at"] = finished_at
    manifest["elapsed_s"] = round(total_elapsed, 3)
    _write_manifest(manifest_path, manifest)

    # Résumé final.
    n_sim = manifest["parameters"].get("n_carriers_simulated")
    n_det = manifest["parameters"].get("n_carriers_detected")
    n_ana = manifest["parameters"].get("n_analyzed")
    n_dem = manifest["parameters"].get("n_demodulated")
    n_dvb = manifest["parameters"].get("n_dvb_detected")
    n_dvbs = manifest["parameters"].get("n_dvb_s")
    n_s2 = manifest["parameters"].get("n_dvb_s2")
    n_s2x = manifest["parameters"].get("n_dvb_s2x")
    n_ts = manifest["parameters"].get("n_ts_written")
    f0_hz = manifest["parameters"].get("f0_hz")
    fs_hz = manifest["parameters"].get("sample_rate_hz")

    log_line("")
    log_line("=" * 78)
    if error_code == 0:
        log_line("[orchestrator] Pipeline terminé avec succès.")
    else:
        log_line(f"[orchestrator] Pipeline terminé en échec (code {error_code}).")
    log_line(f"  Graine              : {seed} ({seed_source})")
    log_line(f"  Durée totale        : {total_elapsed:.1f} s")
    if f0_hz is not None:
        log_line(f"  F0 (centre RF)      : {f0_hz/1e6:.3f} MHz")
    if fs_hz is not None:
        log_line(f"  Fs acquisition      : {fs_hz/1e6:.3f} MHz")
    iq_format = manifest["parameters"].get("iq_format")
    if iq_format:
        log_line(f"  Format I/Q          : {iq_format}")
    log_line(f"  Porteuses simulées  : {n_sim if n_sim is not None else '?'}")
    log_line(f"  Porteuses détectées : {n_det if n_det is not None else '?'}")
    log_line(f"  Analysées           : {n_ana if n_ana is not None else '?'}")
    log_line(f"  Démodulées          : {n_dem if n_dem is not None else '?'}")
    log_line(f"  DVB détectées       : {n_dvb if n_dvb is not None else '?'}"
             f"  (S: {n_dvbs if n_dvbs is not None else '?'}, "
             f"S2: {n_s2 if n_s2 is not None else '?'}, "
             f"S2X: {n_s2x if n_s2x is not None else '?'})")
    if n_ts is not None:
        log_line(f"  Trames TS DVB-S     : {n_ts}  ({os.path.join(workdir, 'dvb_s_ts')})")
    log_line(f"  Répertoire          : {workdir}")
    log_line(f"  Journal             : {log_path}")
    log_line(f"  Manifeste           : {manifest_path}")
    log_line(f"  Synthèse            : {os.path.join(workdir, 'summary.png')}")
    if manifest.get("warnings"):
        log_line("  Avertissements      :")
        for warning in manifest["warnings"]:
            log_line(f"    - {warning}")
    log_line("=" * 78)

    # Commande de rejeu exacte.
    replay = [
        sys.executable,
        os.path.abspath(__file__),
        "--seed", str(seed),
        "--workdir", workdir,
        "--duration", f"{args.duration:g}",
        "--fs", f"{args.fs:g}",
        "--bandwidth", f"{args.bandwidth:g}",
        "--format", args.iq_format,
        "--peak-fraction", f"{args.peak_fraction:g}",
        "--detector", args.detector,
        "--cfar-mode", args.cfar_mode,
        "--coarse-threshold-db", f"{args.coarse_threshold_db:g}",
        "--merge-dip-db", f"{args.merge_dip_db:g}",
        "--merge-max-gap-ratio", f"{args.merge_max_gap_ratio:g}",
        "--target-df-hz", f"{args.target_df_hz:g}",
        "--psd-min-averages", str(args.psd_min_averages),
        "--min-peak-distance-hz", f"{args.min_peak_distance_hz:g}",
        "--min-bandwidth-hz", f"{args.min_bandwidth_hz:g}",
        "--carriers-min", str(args.carriers_min),
        "--carriers-max", str(args.carriers_max),
        "--snr-min-db", f"{args.snr_min_db:g}",
        "--snr-max-db", f"{args.snr_max_db:g}",
    ]
    if args.detector == "unet":
        if args.unet_checkpoint:
            replay.extend(["--unet-checkpoint", args.unet_checkpoint])
        if args.unet_repo:
            replay.extend(["--unet-repo", args.unet_repo])
        replay.extend(["--unet-device", args.unet_device])
        replay.extend(["--unet-min-snr-db", f"{args.unet_min_snr_db:g}"])
        if args.unet_threshold is not None:
            replay.extend(["--unet-threshold", f"{args.unet_threshold:g}"])
        if args.unet_min_interval_bins is not None:
            replay.extend([
                "--unet-min-interval-bins",
                str(args.unet_min_interval_bins),
            ])
        if args.unet_max_hole_bins is not None:
            replay.extend([
                "--unet-max-hole-bins", str(args.unet_max_hole_bins)
            ])
        if not args.unet_refine_edges:
            replay.append("--no-unet-refine-edges")
    if args.carriers is not None:
        replay.extend(["--carriers", str(args.carriers)])
    if args.modulations:
        replay.extend(["--modulations", args.modulations])
    if args.dvb_share is not None:
        replay.extend(["--dvb-share", f"{args.dvb_share:g}"])
    if args.dvb_standards:
        replay.extend(["--dvb-standards", args.dvb_standards])
    replay.extend(["--dvb-pilots", args.dvb_pilots])
    if args.qpsk_mode:
        replay.extend(["--qpsk-mode", args.qpsk_mode])
    replay_cmd = shlex.join(replay)
    log_line("Pour rejouer cette exécution :")
    log_line(f"  {replay_cmd}")
    log_line("")

    log_fh.close()
    return 0 if error_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
