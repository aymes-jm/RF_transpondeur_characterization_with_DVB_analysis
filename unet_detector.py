#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Détection de porteuses par U-Net 1D.

Ce module réutilise l'implémentation et les checkpoints du dépôt voisin
``RF_ML_detection`` (anciennement appelé ``RF_MF_detection`` dans certaines
notes).  Il reste **optionnel** : PyTorch et le dépôt U-Net ne sont importés
qu'au moment où la détection U-Net est demandée.  La détection CFAR de
``detect.py`` reste le mode par défaut.

Le U-Net a été entraîné sur des PSD moyennées de transpondeurs simulés
(80 MHz / 72 MHz, 8192 bins).  Pour une acquisition réelle, la PSD est
recalculée avec la même convention (Welch, Hann, 50 % de recouvrement),
recadrée sur la bande déclarée puis rééchantillonnée à la résolution
d'entraînement avant l'inférence.

Exemple d'utilisation depuis ``detect.py`` ::

    python detect.py --detector unet \\
        --descriptor acquisition.json \\
        --unet-checkpoint ../RF_ML_detection/runs/unet_2500/best.pt
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

#: Noms de dépôt acceptés (le second couvre l'orthographe historique).
DEFAULT_REPO_NAMES = ("RF_ML_detection", "RF_MF_detection")

#: Checkpoints recherchés automatiquement, par ordre de préférence.
DEFAULT_CHECKPOINT_RUNS = (
    "unet_2500",
    "unet_3500",
    "unet_2000",
    "unet_4500",
    "unet",
)

DEFAULT_UNET_NPERSEG = 8192
DEFAULT_UNET_MAX_SEGMENTS = 256
#: SNR minimal d'une porteuse U-Net conservée.  Le U-Net peut produire des
#: intervalles sur du bruit pur (surtout aux bords de bande) ; le CFAR les
#: rejette déjà via un SNR négatif, on applique la même règle ici.
DEFAULT_UNET_MIN_SNR_DB = 0.0


class UnetDependencyError(RuntimeError):
    """PyTorch ou le dépôt U-Net est absent."""


def resolve_unet_repo(repo: Optional[str] = None) -> Path:
    """Localise le dépôt ``RF_ML_detection``.

    Ordre de recherche : ``repo`` explicite, variables d'environnement
    ``RF_ML_DETECTION_DIR`` / ``RF_MF_DETECTION_DIR``, puis les répertoires
    voisins du projet courant (``../RF_ML_detection``, ``../RF_MF_detection``).
    """

    candidates: list[Path] = []
    if repo:
        candidates.append(Path(repo))
    for env_name in ("RF_ML_DETECTION_DIR", "RF_MF_DETECTION_DIR"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))

    here = Path(__file__).resolve().parent
    search_roots = (here, here.parent, Path.cwd(), Path.cwd().parent)
    for root in search_roots:
        for name in DEFAULT_REPO_NAMES:
            candidates.append(root / name)

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (
            (resolved / "unet1d.py").is_file()
            and (resolved / "acquisition_io.py").is_file()
            and (resolved / "carriers_io.py").is_file()
        ):
            return resolved

    raise FileNotFoundError(
        "Dépôt U-Net introuvable. Indiquez --unet-repo ou définissez "
        "RF_ML_DETECTION_DIR (répertoire attendu : ../RF_ML_detection)."
    )


def resolve_checkpoint(
    repo: Path,
    checkpoint: Optional[str] = None,
) -> Path:
    """Résout le checkpoint U-Net à utiliser.

    ``checkpoint`` peut être absolu ou relatif au répertoire courant, au
    dépôt U-Net ou au projet courant.  À défaut, les runs connus sont
    essayés dans l'ordre de :data:`DEFAULT_CHECKPOINT_RUNS`.
    """

    candidates: list[Path] = []
    if checkpoint:
        path = Path(checkpoint).expanduser()
        if path.is_absolute():
            candidates.append(path)
        else:
            here = Path(__file__).resolve().parent
            candidates.extend((Path.cwd() / path, repo / path, here / path))
    env_checkpoint = os.environ.get("UNET_CHECKPOINT")
    if env_checkpoint:
        candidates.append(Path(env_checkpoint).expanduser())

    here = Path(__file__).resolve().parent
    for run_name in DEFAULT_CHECKPOINT_RUNS:
        candidates.append(repo / "runs" / run_name / "best.pt")
        candidates.append(here / "runs" / run_name / "best.pt")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        "Checkpoint U-Net introuvable. Indiquez --unet-checkpoint "
        f"(essayés : {', '.join(str(path) for path in candidates[:6])}...)."
    )


def load_unet_modules(repo: Path):
    """Importe torch et les modules du dépôt U-Net, avec erreurs claires."""

    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        raise UnetDependencyError(
            "La détection U-Net nécessite PyTorch. Installez-le dans "
            "l'environnement courant (voir requirements-unet.txt) ou "
            "utilisez l'environnement virtuel de RF_ML_detection."
        ) from exc

    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    try:
        unet1d = importlib.import_module("unet1d")
        acquisition_io = importlib.import_module("acquisition_io")
        carriers_io = importlib.import_module("carriers_io")
    except Exception as exc:  # pragma: no cover - dépend du dépôt
        raise UnetDependencyError(
            f"Impossible d'importer les modules U-Net depuis {repo}: {exc}"
        ) from exc

    return torch, unet1d, acquisition_io, carriers_io


def resolve_device(torch_module, requested: str):
    """Résout ``auto`` / ``cpu`` / ``cuda`` en objet ``torch.device``."""

    requested = str(requested or "auto").lower()
    if requested == "auto":
        return torch_module.device(
            "cuda" if torch_module.cuda.is_available() else "cpu"
        )
    device = torch_module.device(requested)
    if device.type == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA demandé mais aucun GPU n'est disponible.")
    return device


def _checkpoint_setting(
    checkpoint: Dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    """Lit un réglage dans le bloc ``postprocess`` puis dans les args."""

    postprocess = checkpoint.get("postprocess") or {}
    if key in postprocess:
        return postprocess[key]
    args = checkpoint.get("args") or {}
    return args.get(key, default)


def resolve_settings(
    checkpoint: Dict[str, Any],
    threshold: Optional[float],
    min_interval_bins: Optional[int],
    max_hole_bins: Optional[int],
) -> Tuple[float, int, int]:
    """Résout les réglages CLI ou, à défaut, ceux du checkpoint."""

    threshold = float(
        threshold
        if threshold is not None
        else _checkpoint_setting(checkpoint, "threshold", 0.5)
    )
    min_interval_bins = int(
        min_interval_bins
        if min_interval_bins is not None
        else _checkpoint_setting(checkpoint, "min_interval_bins", 3)
    )
    max_hole_bins = int(
        max_hole_bins
        if max_hole_bins is not None
        else _checkpoint_setting(checkpoint, "max_hole_bins", 0)
    )
    return threshold, min_interval_bins, max_hole_bins


def load_unet_model(torch_module, unet1d, checkpoint_path: Path, device):
    """Reconstruit le U-Net et charge ses poids."""

    checkpoint = torch_module.load(
        str(checkpoint_path),
        map_location=device,
        weights_only=False,
    )
    model = unet1d.UNet1D(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def compute_unet_psd(
    acquisition_io,
    x: np.ndarray,
    sample_rate_hz: float,
    bandwidth_hz: float,
    *,
    nperseg: int = DEFAULT_UNET_NPERSEG,
    max_segments: int = DEFAULT_UNET_MAX_SEGMENTS,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Calcule une PSD compatible avec l'entraînement du U-Net.

    Retourne ``(freq_hz, psd_db, n_avg, noise_abs_db)``.  ``psd_db`` est
    normalisée au plancher de bruit (0 dB) pour le réseau, tandis que
    ``noise_abs_db`` conserve le niveau absolu de la PSD (même unité que
    ``detect.py``) afin que ``analyze.py`` retrouve un plancher cohérent
    avec le signal canalysé.
    """

    freq_hz, psd_abs_db, n_avg = acquisition_io.compute_averaged_psd(
        x,
        float(sample_rate_hz),
        bandwidth_hz=float(bandwidth_hz),
        nperseg=int(nperseg),
        max_segments=int(max_segments),
        normalize_noise=False,
    )
    freq_hz, psd_abs_db = acquisition_io.resample_psd_to_band(
        freq_hz,
        psd_abs_db,
        bandwidth_hz=float(bandwidth_hz),
        normalize_noise=False,
    )
    noise_abs_db = float(
        acquisition_io.estimate_noise_floor_db(psd_abs_db)
    )
    return freq_hz, psd_abs_db - noise_abs_db, int(n_avg), noise_abs_db


def _binary_runs(mask: np.ndarray) -> list[Tuple[int, int]]:
    """Retourne les intervalles ``[début, fin)`` de 1 dans un masque 1D."""

    mask = np.asarray(mask, dtype=bool)
    padded = np.concatenate(([False], mask, [False]))
    transitions = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [
        (int(start), int(end))
        for start, end in zip(starts, ends, strict=True)
    ]


def refine_intervals_with_psd(
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    intervals_hz: np.ndarray,
    *,
    edge_floor_db: float = 1.25,
    edge_drop_db: float = 15.0,
    margin_fraction: float = 0.15,
    min_margin_bins: int = 4,
) -> np.ndarray:
    """Affine les intervalles U-Net sur les fronts de la PSD.

    Le U-Net fournit une région d'intérêt mais son masque est lissé par le
    réseau (quelques bins de trop de chaque côté).  Pour la canalisation et
    l'analyse, on recherche les fronts réels dans un voisinage de
    l'intervalle, avec la même logique que le CFAR : niveau
    ``max(edge_floor_db, pic - edge_drop_db)`` au-dessus du plancher.

    Les intervalles bruts restent publiés dans ``unet.raw_intervals_hz``.
    """

    freq_hz = np.asarray(freq_hz, dtype=np.float64)
    psd_db = np.asarray(psd_db, dtype=np.float64)
    intervals = np.asarray(intervals_hz, dtype=np.float64).reshape(-1, 2)
    if intervals.size == 0 or freq_hz.size < 3:
        return intervals.copy()

    # Lissage léger pour éviter qu'un bin de bruit isolé ne fixe le front.
    kernel = np.asarray([1.0, 2.0, 1.0], dtype=np.float64)
    kernel /= kernel.sum()
    smoothed = np.convolve(psd_db, kernel, mode="same")

    if freq_hz.size > 1:
        bin_hz = float(np.median(np.abs(np.diff(freq_hz))))
    else:
        bin_hz = 0.0

    refined: list[list[float]] = []
    for start_hz, end_hz in intervals:
        i0 = int(np.searchsorted(freq_hz, start_hz, side="left"))
        i1 = int(np.searchsorted(freq_hz, end_hz, side="right"))
        if i1 <= i0:
            refined.append([float(start_hz), float(end_hz)])
            continue

        width = i1 - i0
        margin = max(
            int(min_margin_bins),
            int(round(margin_fraction * width)),
        )
        lo = max(0, i0 - margin)
        hi = min(freq_hz.size, i1 + margin)
        segment = smoothed[lo:hi]
        if segment.size == 0:
            refined.append([float(start_hz), float(end_hz)])
            continue

        peak = float(np.max(segment))
        level = max(float(edge_floor_db), peak - float(edge_drop_db))
        runs = _binary_runs(segment >= level)
        best: Optional[Tuple[int, int, int]] = None
        for run_start, run_end in runs:
            overlap = max(
                0,
                min(run_end, i1 - lo) - max(run_start, i0 - lo),
            )
            if overlap <= 0:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, run_start, run_end)

        if best is None:
            refined.append([float(start_hz), float(end_hz)])
            continue

        new_start = float(freq_hz[lo + best[1]] - 0.5 * bin_hz)
        new_end = float(freq_hz[lo + best[2] - 1] + 0.5 * bin_hz)
        new_start = max(new_start, float(start_hz) - margin * bin_hz)
        new_end = min(new_end, float(end_hz) + margin * bin_hz)
        if new_end > new_start:
            refined.append([new_start, new_end])
        else:
            refined.append([float(start_hz), float(end_hz)])

    return np.asarray(refined, dtype=np.float64).reshape(-1, 2)


def predict_unet(
    torch_module,
    unet1d,
    model,
    checkpoint: Dict[str, Any],
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    *,
    bandwidth_hz: float,
    threshold: float,
    min_interval_bins: int,
    max_hole_bins: int,
    device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exécute le U-Net et retourne probabilité et intervalles prédits."""

    mean = float(checkpoint["norm_mean"])
    std = float(checkpoint["norm_std"])
    x = torch_module.from_numpy(
        ((psd_db - mean) / std).astype(np.float32)
    )
    x = x.unsqueeze(0).unsqueeze(0).to(device)

    with torch_module.no_grad():
        logits = model(x)
        probability = torch_module.sigmoid(logits).float().cpu().numpy()[0, 0]

    intervals, _ = unet1d.mask_to_intervals(
        probability >= threshold,
        freq_hz,
        -0.5 * float(bandwidth_hz),
        0.5 * float(bandwidth_hz),
        min_bins=int(min_interval_bins),
        max_hole_bins=int(max_hole_bins),
        return_clean_mask=True,
    )
    return probability, intervals


def detect_unet_psd(
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    params: Dict[str, Any],
    *,
    bandwidth_hz: Optional[float] = None,
    repo: Optional[str] = None,
    checkpoint: Optional[str] = None,
    threshold: Optional[float] = None,
    min_interval_bins: Optional[int] = None,
    max_hole_bins: Optional[int] = None,
    device: str = "auto",
    n_avg: Optional[int] = None,
    signal_path: Optional[str] = None,
    params_path: Optional[str] = None,
    refine_edges: bool = False,
    noise_psd_absolute_db: Optional[float] = None,
    min_snr_db: float = DEFAULT_UNET_MIN_SNR_DB,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Détecte les porteuses sur une PSD déjà calculée.

    Retourne ``(payload, probability, intervals)`` où ``payload`` suit le
    schéma de ``carriers.json`` du projet.
    """

    repo_path = resolve_unet_repo(repo)
    torch_module, unet1d, _, carriers_io = load_unet_modules(repo_path)
    checkpoint_path = resolve_checkpoint(repo_path, checkpoint)
    device_obj = resolve_device(torch_module, device)
    model, ckpt = load_unet_model(
        torch_module, unet1d, checkpoint_path, device_obj
    )
    (
        threshold_value,
        min_bins_value,
        max_holes_value,
    ) = resolve_settings(ckpt, threshold, min_interval_bins, max_hole_bins)

    transponder = params.get("transponder", {}) or {}
    if bandwidth_hz is None:
        bandwidth_hz = float(
            transponder.get("bandwidth_hz")
            or params.get("bandwidth_hz")
            or params.get("sample_rate_hz", 0.0)
        )
    bandwidth_hz = float(bandwidth_hz)
    if bandwidth_hz <= 0.0:
        raise ValueError("Bande passante du transpondeur invalide.")

    probability, intervals = predict_unet(
        torch_module,
        unet1d,
        model,
        ckpt,
        np.asarray(freq_hz, dtype=np.float64),
        np.asarray(psd_db, dtype=np.float64),
        bandwidth_hz=bandwidth_hz,
        threshold=threshold_value,
        min_interval_bins=min_bins_value,
        max_hole_bins=max_holes_value,
        device=device_obj,
    )

    raw_intervals = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    if refine_edges:
        intervals = refine_intervals_with_psd(
            np.asarray(freq_hz, dtype=np.float64),
            np.asarray(psd_db, dtype=np.float64),
            raw_intervals,
        )
    else:
        intervals = raw_intervals

    output = params.get("output", {}) or {}
    f0_hz = float(params.get("f0_hz", 0.0))
    sample_rate_hz = float(params.get("sample_rate_hz", 0.0))
    payload = carriers_io.carriers_payload(
        intervals_hz=intervals,
        freq_hz=np.asarray(freq_hz, dtype=np.float64),
        psd_db=np.asarray(psd_db, dtype=np.float64),
        probability=probability,
        transponder_start_hz=-0.5 * bandwidth_hz,
        transponder_end_hz=0.5 * bandwidth_hz,
        threshold=threshold_value,
        min_interval_bins=min_bins_value,
        max_hole_bins=max_holes_value,
        spectrum_file=(
            os.path.basename(signal_path)
            if signal_path
            else params.get("signal_file")
        ),
        params_file=(
            os.path.basename(params_path) if params_path else None
        ),
        signal_format=str(output.get("format") or params.get("format") or ""),
        scale=float(output.get("scale", 1.0)),
        full_scale=float(output.get("full_scale", 1.0)),
        n_samples=params.get("n_samples"),
        duration_s=params.get("duration_s"),
        n_avg=n_avg,
        sample_rate_hz=sample_rate_hz,
        checkpoint=str(checkpoint_path),
        f0_hz=f0_hz,
    )

    # La PSD U-Net est normalisée à 0 dB pour le réseau.  Pour la suite de
    # la chaîne (analyze.py), noise_psd_db doit rester dans l'unité absolue
    # du signal canalysé ; snr_db et cfar_margin_db sont déjà des rapports.
    if noise_psd_absolute_db is not None:
        noise_absolute = float(noise_psd_absolute_db)
        for carrier in payload.get("carriers", []):
            normalized_noise = carrier.get("noise_psd_db")
            normalized_peak = carrier.get("peak_psd_db")
            carrier["noise_psd_db"] = noise_absolute
            if normalized_peak is not None and normalized_noise is not None:
                carrier["peak_psd_db"] = float(
                    noise_absolute
                    + (float(normalized_peak) - float(normalized_noise))
                )
        noise_floor = payload.get("noise_floor") or {}
        if noise_floor.get("level_db"):
            noise_floor["level_db"] = [
                float(noise_absolute + float(value))
                for value in noise_floor["level_db"]
            ]
            payload["noise_floor"] = noise_floor

    # Associe l'intervalle brut du réseau à chaque porteuse avant le
    # filtrage SNR (les deux listes sont alors alignées).
    carriers = list(payload.get("carriers", []))
    if len(carriers) == len(raw_intervals):
        for carrier, raw_interval in zip(
            carriers, raw_intervals, strict=True
        ):
            carrier["unet_raw_occupied_band_hz"] = [
                float(raw_interval[0]),
                float(raw_interval[1]),
            ]
            carrier["unet_raw_bandwidth_hz"] = float(
                raw_interval[1] - raw_interval[0]
            )
            carrier["support_refinement"] = (
                "psd_edge" if refine_edges else "none"
            )

    # Rejette les intervalles de bruit : le U-Net peut en produire aux
    # bords de bande, où le SNR calculé sur la PSD devient négatif.  C'est
    # la même règle que le CFAR (« pas de SNR négatif publié »).
    kept: list[Dict[str, Any]] = []
    rejected: list[Dict[str, Any]] = []
    for carrier in carriers:
        snr_db = carrier.get("snr_db")
        if snr_db is None or float(snr_db) >= float(min_snr_db):
            kept.append(carrier)
        else:
            rejected.append(carrier)
    for index, carrier in enumerate(kept):
        carrier["id"] = index
    payload["carriers"] = kept
    payload["n_carriers"] = len(kept)

    payload["unet"] = {
        "repo": str(repo_path),
        "checkpoint": str(checkpoint_path),
        "device": str(device_obj),
        "n_bins": int(np.asarray(freq_hz).size),
        "bandwidth_hz": float(bandwidth_hz),
        "threshold": float(threshold_value),
        "min_interval_bins": int(min_bins_value),
        "max_hole_bins": int(max_holes_value),
        "n_avg": None if n_avg is None else int(n_avg),
        "min_snr_db": float(min_snr_db),
        "support_refinement": "psd_edge" if refine_edges else "none",
        "noise_psd_absolute_db": (
            None
            if noise_psd_absolute_db is None
            else float(noise_psd_absolute_db)
        ),
        "n_raw_carriers": len(carriers),
        "n_kept_carriers": len(kept),
        "n_rejected_carriers": len(rejected),
        "rejected_intervals_hz": [
            [float(value) for value in carrier["occupied_band_hz"]]
            for carrier in rejected
            if carrier.get("occupied_band_hz")
        ],
        "raw_intervals_hz": [
            [float(value) for value in interval]
            for interval in raw_intervals
        ],
        "refined_intervals_hz": [
            [float(value) for value in interval]
            for interval in np.asarray(intervals).reshape(-1, 2)
        ],
    }
    return payload, probability, intervals


def detect_unet_payload(
    x: np.ndarray,
    params: Dict[str, Any],
    *,
    repo: Optional[str] = None,
    checkpoint: Optional[str] = None,
    threshold: Optional[float] = None,
    min_interval_bins: Optional[int] = None,
    max_hole_bins: Optional[int] = None,
    device: str = "auto",
    nperseg: int = DEFAULT_UNET_NPERSEG,
    max_segments: int = DEFAULT_UNET_MAX_SEGMENTS,
    signal_path: Optional[str] = None,
    params_path: Optional[str] = None,
    refine_edges: bool = False,
    min_snr_db: float = DEFAULT_UNET_MIN_SNR_DB,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Calcule la PSD U-Net depuis un signal IQ puis détecte les porteuses.

    Retourne ``(payload, freq_hz, psd_db, probability)``.
    """

    sample_rate_hz = float(params.get("sample_rate_hz", 0.0))
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz absent ou invalide.")
    transponder = params.get("transponder", {}) or {}
    bandwidth_hz = float(
        transponder.get("bandwidth_hz")
        or params.get("bandwidth_hz")
        or sample_rate_hz
    )

    repo_path = resolve_unet_repo(repo)
    _, _, acquisition_io, _ = load_unet_modules(repo_path)
    freq_hz, psd_db, n_avg, noise_abs_db = compute_unet_psd(
        acquisition_io,
        np.asarray(x),
        sample_rate_hz,
        bandwidth_hz,
        nperseg=nperseg,
        max_segments=max_segments,
    )

    local_params = dict(params)
    local_params["duration_s"] = (
        float(x.size) / sample_rate_hz if sample_rate_hz > 0 else None
    )
    payload, probability, _ = detect_unet_psd(
        freq_hz,
        psd_db,
        local_params,
        bandwidth_hz=bandwidth_hz,
        repo=str(repo_path),
        checkpoint=checkpoint,
        threshold=threshold,
        min_interval_bins=min_interval_bins,
        max_hole_bins=max_hole_bins,
        device=device,
        n_avg=n_avg,
        signal_path=signal_path,
        params_path=params_path,
        refine_edges=refine_edges,
        noise_psd_absolute_db=noise_abs_db,
        min_snr_db=min_snr_db,
    )
    return payload, freq_hz, psd_db, probability


def plot_unet_detection(
    freq_hz: np.ndarray,
    psd_db: np.ndarray,
    probability: np.ndarray,
    payload: Dict[str, Any],
    params: Dict[str, Any],
    output_png: str,
    show: bool = True,
) -> None:
    """Trace la PSD, les intervalles prédits et la probabilité U-Net."""

    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    f0_hz = float(params.get("f0_hz", 0.0))
    f_mhz = np.asarray(freq_hz, dtype=np.float64) / 1e6 + f0_hz / 1e6
    carriers = list(payload.get("carriers", []))
    detection = payload.get("detection", {}) or {}
    threshold = float(detection.get("threshold", 0.5))

    fig = plt.figure(figsize=(17.0, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.10)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    ax1.plot(f_mhz, psd_db, color="#5b7db1", lw=0.8, label="PSD (plancher = 0 dB)")
    colors = plt.get_cmap("tab20")
    handles: list[Patch] = []
    y_lo = float(np.percentile(psd_db, 1.0) - 6.0)
    y_hi = float(np.max(psd_db) + 7.0)
    for carrier in carriers:
        index = int(carrier.get("id", 0))
        color = colors(index % 20)
        lo, hi = carrier["occupied_band_hz"]
        lo_mhz = lo / 1e6 + f0_hz / 1e6
        hi_mhz = hi / 1e6 + f0_hz / 1e6
        fc_mhz = carrier["center_freq_hz"] / 1e6 + f0_hz / 1e6
        bw_mhz = carrier["bandwidth_hz"] / 1e6
        snr_db = carrier["snr_db"]
        ax1.axvspan(lo_mhz, hi_mhz, color=color, alpha=0.18, lw=0)
        ax1.annotate(
            f"#{index}",
            xy=(fc_mhz, min(y_hi - 1.0, y_lo + 12.0)),
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=color,
        )
        handles.append(
            Patch(
                facecolor=color,
                alpha=0.35,
                edgecolor=color,
                label=(
                    f"#{index}  fc={fc_mhz:8.3f} MHz  B={bw_mhz:6.3f} MHz  "
                    f"SNR={snr_db:5.2f} dB"
                ),
            )
        )

    band_bw_mhz = float(
        (params.get("transponder", {}) or {}).get("bandwidth_hz", 0.0)
    ) / 1e6
    if band_bw_mhz > 0.0:
        for edge in (f0_hz / 1e6 - band_bw_mhz / 2.0,
                     f0_hz / 1e6 + band_bw_mhz / 2.0):
            ax1.axvline(edge, color="k", lw=0.8, ls=":")
        ax1.set_xlim(
            f0_hz / 1e6 - band_bw_mhz / 2.0 * 1.02,
            f0_hz / 1e6 + band_bw_mhz / 2.0 * 1.02,
        )
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_ylabel("PSD (dB, plancher = 0 dB)")
    ax1.set_title(
        f"Détection U-Net 1D — {len(carriers)} porteuse(s) détectée(s)",
        fontsize=13,
        fontweight="bold",
    )
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelbottom=False)
    if handles:
        ax1.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(1.005, 1.0),
            fontsize=7.6,
            framealpha=0.92,
            title="Porteuses détectées",
            title_fontsize=8.5,
        )

    ax2.plot(f_mhz, probability, color="#1d4ed8", lw=0.9,
             label="Probabilité U-Net")
    ax2.axhline(threshold, color="#dc2626", lw=1.2, ls="--",
                label=f"Seuil = {threshold:.2f}")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel(
        "Fréquence RF (MHz)" if f0_hz != 0.0 else "Fréquence (MHz)"
    )
    ax2.set_ylabel("Probabilité")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8)

    fig.subplots_adjust(left=0.065, right=0.73, top=0.94, bottom=0.075)
    fig.savefig(output_png, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def print_unet_summary(
    payload: Dict[str, Any],
    output_path: str,
    plot_path: str,
) -> None:
    """Affiche un résumé de la détection U-Net."""

    unet = payload.get("unet", {}) or {}
    carriers = list(payload.get("carriers", []))
    print()
    print("  Détection U-Net 1D")
    print(f"  Checkpoint : {unet.get('checkpoint', '?')}")
    print(f"  Device     : {unet.get('device', '?')}")
    print(f"  Seuil      : {unet.get('threshold', '?')}")
    print()
    if carriers:
        print("  #    Fc RF (MHz)    B (MHz)   SNR (dB)   Confiance")
        print("-" * 58)
        for carrier in carriers:
            print(
                f"  {int(carrier.get('id', 0)):3d} "
                f"{carrier.get('center_freq_rf_hz', carrier.get('center_freq_hz', 0.0)) / 1e6:12.4f} "
                f"{carrier.get('bandwidth_hz', 0.0) / 1e6:10.4f} "
                f"{carrier.get('snr_db', 0.0):10.2f} "
                f"{carrier.get('detection_confidence', 0.0):10.3f}"
            )
    else:
        print("  Aucune porteuse détectée.")
    print()
    print(f"  JSON   : {output_path}")
    print(f"  Figure : {plot_path}")


def write_payload(payload: Dict[str, Any], output_path: str) -> None:
    """Écrit le ``carriers.json`` U-Net avec des valeurs JSON strictes."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        handle.write("\n")
    temporary.replace(destination)
