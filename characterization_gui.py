#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
characterization_gui.py
=======================

Interface graphique Tkinter pour opérer la chaîne de caractérisation RF.

L'application propose deux onglets :

  * **Processing** : chargement d'un signal réel (via son descripteur JSON)
    ou génération d'un signal simulé, puis enchaînement automatique des
    traitements (détection, canalisation, analyse, démodulation, DVB,
    synthèse).  Le spectre et le tableau des porteuses se mettent à jour
    au fur et à mesure.  La vue finale du spectre reprend exactement le
    panneau supérieur de ``summary.png``, sans les vignettes : les
    informations des vignettes sont reportées dans le tableau.
  * **Parameters** : saisie de tous les paramètres de traitement
    (simulation, détection CFAR, canalisation, analyse, démodulation,
    détection DVB, espace de travail).

L'interface reste réactive : la chaîne s'exécute dans un thread séparé et
les scripts existants sont appelés en sous-processus, exactement comme le
fait ``orchestrator.py``.

Exemple
-------
    python3 characterization_gui.py
"""

from __future__ import annotations

import io
import json
import os
import queue
import secrets
import shlex
import subprocess
import sys
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

try:  # Pillow est une dépendance de matplotlib ; repli sans vignettes.
    from PIL import Image, ImageTk
except Exception:  # pragma: no cover - environnement sans Pillow
    Image = None  # type: ignore[assignment]
    ImageTk = None  # type: ignore[assignment]

import numpy as np

from acquisition import (
    DEFAULT_FORMAT,
    FORMAT_FLOAT32,
    FORMAT_INT16,
    is_descriptor,
    load_acquisition,
)
import summarize
from transponder import (
    DEFAULT_BANDWIDTH,
    DEFAULT_DURATION,
    DEFAULT_DVB_SHARE,
    DEFAULT_F0,
    DEFAULT_FS,
    DEFAULT_PEAK_FRACTION,
    DEFAULT_QPSK_MODE,
    DEFAULT_MIN_SYMBOL_RATE_KBDAUD,
    DEFAULT_MAX_SYMBOL_RATE_KBDAUD,
    DEFAULT_SNR_MIN_DB,
    DEFAULT_SNR_MAX_DB,
    MIN_CARRIERS,
    MAX_CARRIERS,
    ABSOLUTE_MIN_CARRIERS,
    ABSOLUTE_MAX_CARRIERS,
    DVB_STANDARDS,
    MODULATIONS,
    QPSK_MODES,
    constellation_points,
)
from detect import (
    DEFAULT_CFAR_MODE,
    DEFAULT_CFAR_PERCENTILE,
    DEFAULT_COARSE_THRESHOLD_DB,
    DEFAULT_EDGE_DROP_DB,
    DEFAULT_EDGE_FLOOR_DB,
    DEFAULT_MERGE_DIP_DB,
    DEFAULT_MERGE_MAX_GAP_RATIO,
    DEFAULT_MIN_BANDWIDTH_HZ,
    DEFAULT_MIN_PEAK_DISTANCE_HZ,
    DEFAULT_PSD_MIN_AVERAGES,
    DEFAULT_PROMINENCE_DB,
    DEFAULT_RADIOMETER_MAX_BW_FRACTION,
    DEFAULT_RADIOMETER_MIN_SNR_DB,
    DEFAULT_RADIOMETER_SIGMA,
    DEFAULT_THRESHOLD_DB,
    TARGET_DF_HZ,
)
from channelize import DEFAULT_FILTER_MARGIN, DEFAULT_OVERSAMPLING
from analyze import (
    DEFAULT_CYCLO_MIN_PROMINENCE_DB,
    DEFAULT_CYCLO_SEARCH_FRACTION,
)
from demodulate import DEFAULT_CFO_SEARCH_KHZ, DEFAULT_SPAN, DEFAULT_SPS
from dvb_detect import (
    DEFAULT_DVBS_MIN_SYMBOLS,
    DEFAULT_PFA,
    DEFAULT_RM_METRIC_RATIO,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNS_ROOT = os.path.join(SCRIPT_DIR, "runs")

QUEUE_POLL_MS = 100
LOG_MAX_LINES = 1600

STEP_LABELS = {
    "detect": "Détection des porteuses",
    "channelize": "Canalisation",
    "analyze": "Caractérisation (Rs, roll-off, modulation)",
    "demodulate": "Démodulation",
    "dvb_detect": "Détection DVB-S / DSNG / S2 / S2X",
    "summarize": "Synthèse finale",
}


class PipelineCancelled(Exception):
    """Interruption demandée par l'utilisateur."""


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------

def _script(name: str) -> str:
    """Chemin absolu d'un script du projet."""
    return os.path.join(SCRIPT_DIR, name)


def _g(value: float) -> str:
    """Formate un nombre pour argparse (notation compacte)."""
    return f"{float(value):g}"


def _normalize_modulations(raw: str) -> str:
    """Valide la liste de modulations saisie dans la GUI.

    Accepte les séparateurs virgule ou point-virgule et la forme
    ``16-QAM``.  Lève ``ValueError`` avec la liste des valeurs possibles
    si un jeton est inconnu, pour éviter un échec de ``transponder.py``
    après création du répertoire de run.
    """
    text = str(raw or "").strip()
    if not text:
        return ""
    tokens = [
        token.strip().upper().replace("-", "")
        for token in text.replace(";", ",").split(",")
        if token.strip()
    ]
    unknown = [token for token in tokens if token not in MODULATIONS]
    if not tokens or unknown:
        raise ValueError(
            "Modulations inconnues : "
            + ", ".join(unknown or [text])
            + ". Valeurs possibles : "
            + ", ".join(MODULATIONS)
            + "."
        )
    return ",".join(tokens)


def _normalize_dvb_standards(raw: str) -> str:
    """Valide les normes DVB-S2/S2X saisies dans la GUI."""
    text = str(raw or "").strip()
    tokens = [
        token.strip().upper().replace("DVB-", "")
        for token in text.replace(";", ",").split(",")
        if token.strip()
    ]
    unknown = [token for token in tokens if token not in DVB_STANDARDS]
    if not tokens or unknown:
        raise ValueError(
            "Normes DVB invalides : "
            + (", ".join(unknown) if unknown else "(aucune)")
            + ". Valeurs possibles : "
            + ", ".join(DVB_STANDARDS)
            + "."
        )
    return ",".join(tokens)


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _safe_read_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        return _read_json(path)
    except Exception:
        return None


def _resolve_descriptor_signal(descriptor_path: str) -> Tuple[str, bool]:
    """Retourne ``(signal_path, est_un_descripteur_acquisition)``."""
    params = load_acquisition(descriptor_path)
    signal_name = (
        params.get("signal_file")
        or params.get("output", {}).get("file")
        or "signal.bin"
    )
    if not os.path.isabs(signal_name):
        candidate = os.path.join(
            os.path.dirname(os.path.abspath(descriptor_path)), signal_name
        )
        if os.path.isfile(candidate):
            signal_name = candidate
    signal_path = os.path.abspath(signal_name)
    if not os.path.isfile(signal_path):
        raise FileNotFoundError(f"Fichier I/Q introuvable : {signal_path}")

    raw = _read_json(descriptor_path)
    return signal_path, bool(is_descriptor(raw))


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_rs(rs: Optional[float]) -> str:
    if rs is None or rs <= 0.0:
        return "—"
    if rs >= 1e6:
        return f"{rs / 1e6:.3f} MBd"
    if rs >= 1e3:
        return f"{rs / 1e3:.1f} kBd"
    return f"{rs:.0f} Bd"


def _carrier_fc_rf(carrier: Dict[str, Any], f0_hz: float) -> Optional[float]:
    fc = _float_or_none(carrier.get("center_freq_rf_hz"))
    if fc is not None:
        return fc
    fc = _float_or_none(carrier.get("center_freq_hz"))
    if fc is None:
        return None
    return fc + float(f0_hz or 0.0)


def _display_modulation(carrier: Dict[str, Any]) -> str:
    """Libellé de modulation, avec marqueur d'ambiguïté/timing."""
    label = str(
        carrier.get("modulation_label")
        or carrier.get("measured_modulation")
        or "—"
    )
    analysis = carrier.get("analysis") or {}
    if analysis.get("symbol_timing_reliable") is False and not label.endswith("?"):
        label += " ?"
    return label


def _carrier_warnings(carrier: Dict[str, Any]) -> List[str]:
    """Avertissements affichés sur la vignette de constellation."""
    analysis = carrier.get("analysis") or {}
    warnings: List[str] = []
    if analysis.get("symbol_timing_reliable") is False:
        warnings.append("timing non fiable")
    if carrier.get("modulation_ambiguous") or analysis.get(
        "modulation_ambiguous"
    ):
        warnings.append("modulation ambiguë")
    if carrier.get("phase_noise_flag") or analysis.get("phase_noise_flag"):
        warnings.append("bruit de phase")
    return warnings


def _carrier_state(carrier: Dict[str, Any]) -> str:
    if carrier.get("is_dvb"):
        return "DVB"
    if carrier.get("demodulation"):
        return "démodulée"
    if carrier.get("measured_modulation"):
        return "analysée"
    return "détectée"


def _carrier_modcod(carrier: Dict[str, Any]) -> str:
    modcods = carrier.get("dvb_modcod_list") or []
    if modcods:
        return " / ".join(str(name) for name in modcods)
    if carrier.get("dvb_modcod"):
        return str(carrier["dvb_modcod"])
    if carrier.get("dvb_code_rate"):
        return f"rendement {carrier['dvb_code_rate']}"
    return "—"


def _carrier_majority_modcod(carrier: Dict[str, Any]) -> Optional[str]:
    modcod = carrier.get("dvb_majority_modcod")
    if modcod:
        return str(modcod)
    if carrier.get("dvb_modcod"):
        return str(carrier["dvb_modcod"])
    return None


def _carrier_pilots(carrier: Dict[str, Any]) -> str:
    standard = str(carrier.get("dvb_standard") or "")
    if "S2" not in standard:
        return "—"
    pilots = carrier.get("dvb_majority_pilots")
    if pilots is None:
        pilots = carrier.get("dvb_pilots")
    if pilots is None:
        return "—"
    return "oui" if pilots else "non"


def _carrier_fec_type(carrier: Dict[str, Any]) -> str:
    fec_type = carrier.get("dvb_majority_fec_type")
    if not fec_type:
        fec_type = carrier.get("dvb_fec_type")
    if not fec_type:
        fec_type = (carrier.get("dvb") or {}).get("fec_type")
    return str(fec_type) if fec_type else "—"


def _carrier_pls_flags(carrier: Dict[str, Any]) -> List[str]:
    """Flags DUMMY / MULTI du résumé PLS.

    - DUMMY : au moins une trame dummy a été détectée ;
    - MULTI : au moins un PLS non dummy diffère du PLS majoritaire.
    """
    flags: List[str] = []
    dummy_present = carrier.get("dvb_dummy_present")
    if dummy_present is None:
        dummy_present = (
            carrier.get("dvb_dummy")
            or "DUMMY" in (carrier.get("dvb_modcod_list") or [])
        )
    if dummy_present:
        flags.append("DUMMY")
    multi_pls = carrier.get("dvb_multi_pls")
    if multi_pls is None:
        # Repli pour un carriers.json antérieur : la liste brute permet de
        # recalculer le flag sans compter les trames dummy.
        names = {
            str(name)
            for name in (carrier.get("dvb_modcod_list") or [])
            if str(name) != "DUMMY"
        }
        multi_pls = len(names) > 1
    if multi_pls:
        flags.append("MULTI")
    return flags


def _carrier_dvb_ratio(carrier: Dict[str, Any]) -> str:
    """Ratio DVB : null TS (DVB-S/DSNG) ou trames dummy (DVB-S2/S2X)."""
    standard = str(carrier.get("dvb_standard") or "")
    dvb_block = carrier.get("dvb") or {}
    if standard in ("DVB-S", "DVB-DSNG"):
        ratio = carrier.get("dvb_null_packet_ratio")
        if ratio is None:
            ratio = dvb_block.get("null_packet_ratio")
        label = "null"
    elif standard in ("DVB-S2", "DVB-S2X"):
        ratio = carrier.get("dvb_dummy_frame_ratio")
        if ratio is None:
            ratio = dvb_block.get("dummy_frame_ratio")
        label = "dummy"
    else:
        return "—"
    if ratio is None:
        return "—"
    try:
        return f"{label} {100.0 * float(ratio):.1f} %"
    except (TypeError, ValueError):
        return "—"


def _carrier_pls_summary(carrier: Dict[str, Any]) -> str:
    """Résumé du PLS majoritaire : MODCOD, trame, pilotes et flags."""
    standard = str(carrier.get("dvb_standard") or "")
    if "S2" not in standard:
        return "—"
    modcod = _carrier_majority_modcod(carrier)
    if not modcod:
        return "—"
    frame_type = _carrier_fec_type(carrier)
    pilots = _carrier_pilots(carrier)
    text = (
        f"{modcod} · trame {frame_type} · pilotes {pilots}"
    )
    flags = _carrier_pls_flags(carrier)
    if flags:
        text += "  [" + " ".join(flags) + "]"
    return text


def _pastel(color: Sequence[float], alpha: float = 0.12) -> str:
    """Convertit une couleur matplotlib en fond pastel pour Treeview."""
    r, g, b = float(color[0]), float(color[1]), float(color[2])
    r = 1.0 - alpha * (1.0 - r)
    g = 1.0 - alpha * (1.0 - g)
    b = 1.0 - alpha * (1.0 - b)
    return f"#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}"


# ---------------------------------------------------------------------------
# Panneau des paramètres
# ---------------------------------------------------------------------------

class ParameterPanel(ttk.Frame):
    """Onglet de saisie des paramètres de traitement."""

    def __init__(self, master: tk.Misc, runs_root: str):
        super().__init__(master)
        self.vars: Dict[str, tk.Variable] = {}
        self.defaults: Dict[str, Any] = {}
        self._canvas: Optional[tk.Canvas] = None
        self._build(runs_root)

    # -- construction ----------------------------------------------------

    def _new_var(self, key: str, default: Any) -> tk.Variable:
        if isinstance(default, bool):
            var: tk.Variable = tk.BooleanVar(value=default)
        else:
            var = tk.StringVar(value=str(default))
        self.vars[key] = var
        self.defaults[key] = default
        return var

    def _entry(
        self,
        parent: ttk.LabelFrame,
        row: int,
        label: str,
        key: str,
        default: Any,
        width: int = 20,
    ) -> int:
        var = self._new_var(key, default)
        ttk.Label(parent, text=label).grid(
            row=row, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(parent, textvariable=var, width=width).grid(
            row=row, column=1, sticky="ew", pady=3
        )
        return row + 1

    def _combo(
        self,
        parent: ttk.LabelFrame,
        row: int,
        label: str,
        key: str,
        default: Any,
        values: Sequence[str],
        width: int = 18,
    ) -> int:
        var = self._new_var(key, default)
        ttk.Label(parent, text=label).grid(
            row=row, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Combobox(
            parent,
            textvariable=var,
            values=list(values),
            state="readonly",
            width=width,
        ).grid(row=row, column=1, sticky="ew", pady=3)
        return row + 1

    def _check(
        self,
        parent: ttk.LabelFrame,
        row: int,
        label: str,
        key: str,
        default: bool,
    ) -> int:
        var = self._new_var(key, default)
        ttk.Checkbutton(parent, text=label, variable=var).grid(
            row=row, column=0, columnspan=2, sticky="w", pady=3
        )
        return row + 1

    def _section(self, parent: ttk.Frame, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=(10, 6))
        frame.pack(fill="x", pady=(0, 8))
        frame.columnconfigure(1, weight=1)
        return frame

    def _build(self, runs_root: str) -> None:
        outer = ttk.Frame(self)
        outer.pack(fill="both", expand=True)

        top = ttk.Frame(outer)
        top.pack(fill="x", padx=8, pady=(8, 4))
        ttk.Label(
            top, text="Paramètres de traitement", font=("", 12, "bold")
        ).pack(side="left")
        ttk.Button(top, text="Réinitialiser", command=self.reset).pack(side="right")
        ttk.Label(
            top,
            text="Les valeurs sont appliquées au prochain lancement.",
            foreground="#6b7280",
        ).pack(side="right", padx=8)

        canvas = tk.Canvas(outer, highlightthickness=0)
        vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        canvas.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        vbar.pack(side="right", fill="y", pady=8)
        self._canvas = canvas

        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(window_id, width=e.width),
        )
        canvas.bind("<Enter>", self._bind_wheel)
        canvas.bind("<Leave>", self._unbind_wheel)

        columns = ttk.Frame(inner)
        columns.pack(fill="both", expand=True)
        left = ttk.Frame(columns)
        right = ttk.Frame(columns)
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        self._build_simulation(left)
        self._build_detection(left)
        self._build_channelization(right)
        self._build_analysis(right)
        self._build_demodulation(right)
        self._build_dvb(right)
        self._build_workspace(right, runs_root)

    def _build_simulation(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Simulation")
        row = 0
        row = self._entry(frame, row, "Durée (s)", "sim_duration", DEFAULT_DURATION)
        row = self._entry(frame, row, "F0 (Hz)", "sim_f0", DEFAULT_F0)
        row = self._entry(frame, row, "Fs (Hz)", "sim_fs", DEFAULT_FS)
        row = self._entry(frame, row, "Bande (Hz)", "sim_bandwidth", DEFAULT_BANDWIDTH)
        row = self._entry(
            frame, row, "Débit symbole min (kBd)",
            "sim_min_symbol_rate_kbaud", DEFAULT_MIN_SYMBOL_RATE_KBDAUD,
        )
        row = self._entry(
            frame, row, "Débit symbole max (kBd)",
            "sim_max_symbol_rate_kbaud", DEFAULT_MAX_SYMBOL_RATE_KBDAUD,
        )
        row = self._entry(
            frame, row, "Porteuses (vide = auto)", "sim_carriers", ""
        )
        row = self._entry(
            frame, row, "Porteuses min", "sim_carriers_min", MIN_CARRIERS
        )
        row = self._entry(
            frame, row, "Porteuses max", "sim_carriers_max", MAX_CARRIERS
        )
        row = self._entry(
            frame, row, "Modulations (vide = toutes)", "sim_modulations", ""
        )
        row = self._entry(
            frame, row, "SNR min (dB)", "sim_snr_min_db", DEFAULT_SNR_MIN_DB
        )
        row = self._entry(
            frame, row, "SNR max (dB)", "sim_snr_max_db", DEFAULT_SNR_MAX_DB
        )
        row = self._entry(frame, row, "Graine", "sim_seed", 1973)
        row = self._check(frame, row, "Graine aléatoire", "sim_random_seed", False)
        row = self._entry(
            frame, row, "Part DVB non QPSK", "sim_dvb_share", DEFAULT_DVB_SHARE
        )
        row = self._entry(
            frame, row, "Normes DVB-S2/S2X", "sim_dvb_standards", "S2,S2X"
        )
        row = self._combo(
            frame, row, "Pilotes DVB-S2/S2X", "sim_dvb_pilots",
            "auto", ("auto", "0", "1"),
        )
        row = self._combo(
            frame, row, "Mode QPSK", "sim_qpsk_mode",
            DEFAULT_QPSK_MODE, QPSK_MODES,
        )
        row = self._combo(
            frame, row, "Format I/Q", "sim_format",
            DEFAULT_FORMAT, (FORMAT_INT16, FORMAT_FLOAT32),
        )
        row = self._entry(
            frame, row, "Pic / pleine échelle", "sim_peak_fraction",
            DEFAULT_PEAK_FRACTION,
        )
        ttk.Label(
            frame,
            text=(
                "SNR min/max encadrent les plages par modulation ; si "
                "l'intersection est vide, la plage globale est utilisée."
            ),
            foreground="#6b7280",
            wraplength=420,
            justify="left",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(
            frame,
            text=(
                "DVB-S : une durée ≥ 0,3 s est conseillée pour laisser "
                "assez de symboles après le démarrage de l'entrelaceur."
            ),
            foreground="#6b7280",
            wraplength=420,
            justify="left",
        ).grid(row=row + 1, column=0, columnspan=2, sticky="w", pady=(2, 0))

    def _build_detection(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Détection (CFAR / U-Net)")
        row = 0
        row = self._combo(
            frame, row, "Détecteur", "det_detector",
            "cfar", ("cfar", "unet"),
        )
        row = self._entry(
            frame, row, "Checkpoint U-Net (vide = auto)",
            "det_unet_checkpoint", "",
        )
        row = self._entry(
            frame, row, "Dépôt U-Net (vide = auto)",
            "det_unet_repo", "",
        )
        row = self._entry(
            frame, row, "Device U-Net", "det_unet_device", "auto",
        )
        row = self._entry(
            frame, row, "Seuil U-Net (vide = checkpoint)",
            "det_unet_threshold", "",
        )
        row = self._entry(
            frame, row, "SNR min. U-Net (dB)",
            "det_unet_min_snr_db", 0.0,
        )
        row = self._combo(
            frame, row, "Affiner bords U-Net", "det_unet_refine_edges",
            "oui", ("oui", "non"),
        )
        row = self._combo(
            frame, row, "Mode CFAR", "det_cfar_mode",
            DEFAULT_CFAR_MODE, ("auto", "radiometer", "fixed"),
        )
        row = self._entry(
            frame, row, "nperseg (vide = auto)", "det_nperseg", ""
        )
        row = self._entry(
            frame, row, "Résolution PSD visée (kHz)",
            "det_target_df_khz", TARGET_DF_HZ / 1e3,
        )
        row = self._entry(
            frame, row, "Moyennes PSD minimales",
            "det_psd_min_averages", DEFAULT_PSD_MIN_AVERAGES,
        )
        row = self._entry(
            frame, row, "Distance min. pics (kHz)",
            "det_min_peak_distance_khz",
            DEFAULT_MIN_PEAK_DISTANCE_HZ / 1e3,
        )
        row = self._entry(
            frame, row, "Largeur min. porteuse (kHz)",
            "det_min_bandwidth_khz",
            DEFAULT_MIN_BANDWIDTH_HZ / 1e3,
        )
        row = self._entry(
            frame, row, "Seuil CFAR (dB)", "det_threshold_db",
            DEFAULT_THRESHOLD_DB,
        )
        row = self._entry(
            frame, row, "Percentile OS-CFAR", "det_cfar_percentile",
            DEFAULT_CFAR_PERCENTILE,
        )
        row = self._entry(
            frame, row, "Fenêtre CFAR (MHz, vide = auto)",
            "det_cfar_window_mhz", "",
        )
        row = self._entry(
            frame, row, "Seuil occupation (dB)",
            "det_coarse_threshold_db", DEFAULT_COARSE_THRESHOLD_DB,
        )
        row = self._entry(
            frame, row, "Creux de fusion (dB)", "det_merge_dip_db",
            DEFAULT_MERGE_DIP_DB,
        )
        row = self._entry(
            frame, row, "Creux max / largeur", "det_merge_max_gap_ratio",
            DEFAULT_MERGE_MAX_GAP_RATIO,
        )
        row = self._entry(
            frame, row, "Seuil radiomètre (σ)", "det_radiometer_sigma",
            DEFAULT_RADIOMETER_SIGMA,
        )
        row = self._entry(
            frame, row, "SNR intégré min (dB)",
            "det_radiometer_min_snr_db", DEFAULT_RADIOMETER_MIN_SNR_DB,
        )
        row = self._entry(
            frame, row, "BW max radiomètre (fraction)",
            "det_radiometer_max_bw_fraction",
            DEFAULT_RADIOMETER_MAX_BW_FRACTION,
        )
        row = self._entry(
            frame, row, "Proéminence (dB)", "det_prominence_db",
            DEFAULT_PROMINENCE_DB,
        )
        row = self._entry(
            frame, row, "Descente bord (dB)", "det_edge_drop_db",
            DEFAULT_EDGE_DROP_DB,
        )
        row = self._entry(
            frame, row, "Plancher bord (dB)", "det_edge_floor_db",
            DEFAULT_EDGE_FLOOR_DB,
        )
        self._check(
            frame, row, "Raffiner le plancher de bruit", "det_refine", True
        )

    def _build_channelization(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Canalisation")
        row = self._entry(
            frame, 0, "Suréchantillonnage", "chan_oversampling",
            DEFAULT_OVERSAMPLING,
        )
        self._entry(
            frame, row, "Marge de filtre", "chan_filter_margin",
            DEFAULT_FILTER_MARGIN,
        )

    def _build_analysis(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Analyse")
        row = 0
        row = self._entry(
            frame, row, "nperseg (vide = auto)", "ana_nperseg", ""
        )
        row = self._entry(
            frame, row, "Recherche cyclo (%)", "ana_cyclo_search_percent",
            100.0 * DEFAULT_CYCLO_SEARCH_FRACTION,
        )
        self._entry(
            frame, row, "Proéminence cyclo (dB)",
            "ana_cyclo_min_prominence_db", DEFAULT_CYCLO_MIN_PROMINENCE_DB,
        )

    def _build_demodulation(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Démodulation")
        row = 0
        row = self._entry(
            frame, row, "Échantillons / symbole", "dem_sps", DEFAULT_SPS
        )
        row = self._entry(
            frame, row, "Demi-longueur SRRC", "dem_span", DEFAULT_SPAN
        )
        self._entry(
            frame, row, "Recherche CFO (kHz)", "dem_cfo_search_khz",
            DEFAULT_CFO_SEARCH_KHZ,
        )

    def _build_dvb(self, parent: ttk.Frame) -> None:
        frame = self._section(parent, "Détection DVB")
        row = 0
        row = self._entry(
            frame, row, "PFA SOF", "dvb_pfa", f"{DEFAULT_PFA:g}"
        )
        row = self._entry(
            frame, row, "Ratio métrique PLS", "dvb_rm_metric_ratio",
            DEFAULT_RM_METRIC_RATIO,
        )
        row = self._entry(
            frame, row, "Candidats SOF (vide = auto)", "dvb_max_candidates", ""
        )
        row = self._entry(
            frame, row, "Symboles min. DVB-S/DSNG", "dvb_min_symbols",
            DEFAULT_DVBS_MIN_SYMBOLS,
        )
        self._check(
            frame, row, "Activer le recours DVB-S", "dvb_enable_dvbs", True
        )
        self._check(
            frame, row + 1, "Activer le repli DVB-DSNG",
            "dvb_enable_dsngh", True,
        )

    def _build_workspace(self, parent: ttk.Frame, runs_root: str) -> None:
        frame = self._section(parent, "Espace de travail et affichage")
        row = 0
        row = self._entry(
            frame, row, "Répertoire des runs", "work_runs_root", runs_root,
            width=32,
        )
        row = self._entry(
            frame, row, "nperseg du spectre", "work_spectrum_nperseg", "8192"
        )
        row = self._check(
            frame, row, "Générer les figures intermédiaires",
            "work_generate_figures", False,
        )
        self._check(
            frame, row, "Ouvrir le dossier à la fin", "work_open_folder", False
        )

    # -- défilement ------------------------------------------------------

    def _bind_wheel(self, _event: Any = None) -> None:
        if self._canvas is None:
            return
        self._canvas.bind_all("<Button-4>", self._on_wheel)
        self._canvas.bind_all("<Button-5>", self._on_wheel)
        self._canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _event: Any = None) -> None:
        if self._canvas is None:
            return
        self._canvas.unbind_all("<Button-4>")
        self._canvas.unbind_all("<Button-5>")
        self._canvas.unbind_all("<MouseWheel>")

    def _on_wheel(self, event: Any) -> None:
        if self._canvas is None:
            return
        if getattr(event, "num", None) == 4:
            self._canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self._canvas.yview_scroll(1, "units")
        else:
            delta = int(getattr(event, "delta", 0) / 120)
            self._canvas.yview_scroll(-delta, "units")

    # -- valeurs ---------------------------------------------------------

    def reset(self) -> None:
        for key, default in self.defaults.items():
            var = self.vars[key]
            if isinstance(var, tk.BooleanVar):
                var.set(bool(default))
            else:
                var.set(str(default))

    def _raw(self, key: str) -> Any:
        return self.vars[key].get()

    def _str(self, key: str) -> str:
        return str(self._raw(key)).strip()

    def _bool(self, key: str) -> bool:
        return bool(self._raw(key))

    def _float(
        self,
        key: str,
        label: str,
        *,
        optional: bool = False,
        lo: Optional[float] = None,
        hi: Optional[float] = None,
    ) -> Optional[float]:
        raw = self._str(key)
        if raw == "":
            if optional:
                return None
            raise ValueError(f"« {label} » est obligatoire.")
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"« {label} » doit être un nombre.")
        if lo is not None and value < lo:
            raise ValueError(f"« {label} » doit être ≥ {lo:g}.")
        if hi is not None and value > hi:
            raise ValueError(f"« {label} » doit être ≤ {hi:g}.")
        return value

    def _int(
        self,
        key: str,
        label: str,
        *,
        optional: bool = False,
        lo: Optional[int] = None,
        hi: Optional[int] = None,
    ) -> Optional[int]:
        raw = self._str(key)
        if raw == "":
            if optional:
                return None
            raise ValueError(f"« {label} » est obligatoire.")
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"« {label} » doit être un entier.")
        if lo is not None and value < lo:
            raise ValueError(f"« {label} » doit être ≥ {lo}.")
        if hi is not None and value > hi:
            raise ValueError(f"« {label} » doit être ≤ {hi}.")
        return value

    def collect(self, include_simulation: bool = True) -> Dict[str, Any]:
        """Valide la saisie et retourne un dictionnaire de paramètres."""
        params: Dict[str, Any] = {}

        if include_simulation:
            params["duration"] = self._float(
                "sim_duration", "Durée", lo=1e-9
            )
            params["f0"] = self._float("sim_f0", "F0")
            params["fs"] = self._float("sim_fs", "Fs", lo=1.0)
            params["bandwidth"] = self._float(
                "sim_bandwidth", "Bande", lo=1.0
            )
            if params["bandwidth"] > params["fs"]:
                raise ValueError("La bande doit être inférieure ou égale à Fs.")
            params["min_symbol_rate_kbaud"] = self._float(
                "sim_min_symbol_rate_kbaud", "Débit symbole min", lo=1e-3
            )
            params["max_symbol_rate_kbaud"] = self._float(
                "sim_max_symbol_rate_kbaud", "Débit symbole max", lo=1e-3
            )
            if (
                params["min_symbol_rate_kbaud"]
                > params["max_symbol_rate_kbaud"]
            ):
                raise ValueError(
                    "Le débit symbole min doit être inférieur ou égal au max."
                )
            params["carriers"] = self._int(
                "sim_carriers", "Porteuses",
                optional=True,
                lo=ABSOLUTE_MIN_CARRIERS,
                hi=ABSOLUTE_MAX_CARRIERS,
            )
            params["min_carriers"] = self._int(
                "sim_carriers_min", "Porteuses min",
                lo=ABSOLUTE_MIN_CARRIERS,
                hi=ABSOLUTE_MAX_CARRIERS,
            )
            params["max_carriers"] = self._int(
                "sim_carriers_max", "Porteuses max",
                lo=ABSOLUTE_MIN_CARRIERS,
                hi=ABSOLUTE_MAX_CARRIERS,
            )
            if params["min_carriers"] > params["max_carriers"]:
                raise ValueError(
                    "Le nombre de porteuses min doit être inférieur ou "
                    "égal au max."
                )
            params["snr_min_db"] = self._float(
                "sim_snr_min_db", "SNR min"
            )
            params["snr_max_db"] = self._float(
                "sim_snr_max_db", "SNR max"
            )
            if params["snr_min_db"] > params["snr_max_db"]:
                raise ValueError(
                    "Le SNR min doit être inférieur ou égal au SNR max."
                )
            params["modulations"] = _normalize_modulations(
                self._str("sim_modulations")
            )
            params["random_seed"] = self._bool("sim_random_seed")
            params["seed"] = self._int("sim_seed", "Graine", lo=0)
            if params["random_seed"]:
                params["seed"] = secrets.randbits(32)
            params["dvb_share"] = self._float(
                "sim_dvb_share", "Part DVB", lo=0.0, hi=1.0
            )
            params["dvb_standards"] = _normalize_dvb_standards(
                self._str("sim_dvb_standards")
            )
            params["dvb_pilots"] = self._str("sim_dvb_pilots")
            if params["dvb_pilots"] not in ("auto", "0", "1"):
                raise ValueError(
                    "« Pilotes DVB-S2/S2X » doit valoir auto, 0 ou 1."
                )
            params["qpsk_mode"] = self._str("sim_qpsk_mode")
            params["format"] = self._str("sim_format")
            params["peak_fraction"] = self._float(
                "sim_peak_fraction", "Pic / pleine échelle",
                lo=1e-9, hi=1.0,
            )

        params["det_nperseg"] = self._int(
            "det_nperseg", "nperseg détection", optional=True, lo=16
        )
        params["target_df_hz"] = self._float(
            "det_target_df_khz", "Résolution PSD visée", lo=1e-6
        ) * 1e3
        params["psd_min_averages"] = self._int(
            "det_psd_min_averages", "Moyennes PSD minimales", lo=1
        )
        params["min_peak_distance_hz"] = self._float(
            "det_min_peak_distance_khz", "Distance min. pics", lo=0.0
        ) * 1e3
        params["min_bandwidth_hz"] = self._float(
            "det_min_bandwidth_khz", "Largeur min. porteuse", lo=1e-6
        ) * 1e3
        params["detector"] = self._str("det_detector")
        params["unet_checkpoint"] = self._str("det_unet_checkpoint")
        params["unet_repo"] = self._str("det_unet_repo")
        params["unet_device"] = self._str("det_unet_device") or "auto"
        params["unet_threshold"] = self._float(
            "det_unet_threshold", "Seuil U-Net",
            optional=True, lo=0.0, hi=1.0,
        )
        params["unet_min_snr_db"] = self._float(
            "det_unet_min_snr_db", "SNR min. U-Net"
        )
        params["unet_refine_edges"] = (
            self._str("det_unet_refine_edges") == "oui"
        )
        params["cfar_mode"] = self._str("det_cfar_mode")
        params["threshold_db"] = self._float(
            "det_threshold_db", "Seuil CFAR"
        )
        params["cfar_percentile"] = self._float(
            "det_cfar_percentile", "Percentile OS-CFAR", lo=0.0, hi=100.0
        )
        params["cfar_window_mhz"] = self._float(
            "det_cfar_window_mhz", "Fenêtre CFAR",
            optional=True, lo=1e-9,
        )
        params["coarse_threshold_db"] = self._float(
            "det_coarse_threshold_db", "Seuil occupation", lo=0.0
        )
        params["merge_dip_db"] = self._float(
            "det_merge_dip_db", "Creux de fusion", lo=0.0
        )
        params["merge_max_gap_ratio"] = self._float(
            "det_merge_max_gap_ratio", "Creux max / largeur",
            lo=0.0,
        )
        params["radiometer_sigma"] = self._float(
            "det_radiometer_sigma", "Seuil radiomètre", lo=0.0
        )
        params["radiometer_min_snr_db"] = self._float(
            "det_radiometer_min_snr_db", "SNR intégré min"
        )
        params["radiometer_max_bw_fraction"] = self._float(
            "det_radiometer_max_bw_fraction", "BW max radiomètre",
            lo=0.01, hi=1.0,
        )
        params["prominence_db"] = self._float(
            "det_prominence_db", "Proéminence"
        )
        params["edge_drop_db"] = self._float(
            "det_edge_drop_db", "Descente bord"
        )
        params["edge_floor_db"] = self._float(
            "det_edge_floor_db", "Plancher bord"
        )
        params["refine"] = self._bool("det_refine")

        params["oversampling"] = self._float(
            "chan_oversampling", "Suréchantillonnage", lo=1.0
        )
        params["filter_margin"] = self._float(
            "chan_filter_margin", "Marge de filtre", lo=0.0
        )

        params["ana_nperseg"] = self._int(
            "ana_nperseg", "nperseg analyse", optional=True, lo=16
        )
        params["cyclo_search_percent"] = self._float(
            "ana_cyclo_search_percent", "Recherche cyclo", lo=1e-9
        )
        params["cyclo_min_prominence_db"] = self._float(
            "ana_cyclo_min_prominence_db", "Proéminence cyclo"
        )

        params["dem_sps"] = self._int("dem_sps", "SPS", lo=1)
        params["dem_span"] = self._int(
            "dem_span", "Demi-longueur SRRC", lo=0
        )
        params["dem_cfo_search_khz"] = self._float(
            "dem_cfo_search_khz", "Recherche CFO", lo=0.0
        )

        params["dvb_pfa"] = self._float(
            "dvb_pfa", "PFA SOF", lo=1e-12, hi=0.999999
        )
        params["dvb_rm_metric_ratio"] = self._float(
            "dvb_rm_metric_ratio", "Ratio métrique PLS", lo=0.0, hi=1.0
        )
        params["dvb_max_candidates"] = self._int(
            "dvb_max_candidates", "Candidats SOF", optional=True, lo=1
        )
        params["dvb_min_symbols"] = self._int(
            "dvb_min_symbols", "Symboles min. DVB-S/DSNG", lo=0
        )
        params["dvb_enable_dvbs"] = self._bool("dvb_enable_dvbs")
        params["dvb_enable_dsngh"] = self._bool("dvb_enable_dsngh")

        params["runs_root"] = (
            self._str("work_runs_root") or DEFAULT_RUNS_ROOT
        )
        params["spectrum_nperseg"] = self._int(
            "work_spectrum_nperseg", "nperseg du spectre", lo=256
        )
        params["generate_figures"] = self._bool("work_generate_figures")
        params["open_folder"] = self._bool("work_open_folder")
        return params


# ---------------------------------------------------------------------------
# Vue spectre
# ---------------------------------------------------------------------------

class SpectrumView(ttk.Frame):
    """Spectre matplotlib embarqué, identique au panneau de summary.png."""

    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self.figure = Figure(figsize=(10.0, 4.6), dpi=100, facecolor="white")
        self.ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.16)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.toolbar = NavigationToolbar2Tk(
            self.canvas, self, pack_toolbar=False
        )
        self.toolbar.update()
        self.toolbar.pack(fill="x")

        self._cache: Optional[Dict[str, Any]] = None
        self._data: Dict[str, Any] = {"carriers": []}
        self._selected_carrier_id: Optional[int] = None
        self.on_carrier_selected: Optional[Callable[[Optional[int]], None]] = None
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.show_placeholder(
            "Chargez un descripteur d'acquisition ou lancez une simulation."
        )

    def show_placeholder(self, text: str) -> None:
        self.ax.clear()
        self.ax.axis("off")
        self.ax.text(
            0.5, 0.5, text,
            ha="center", va="center", fontsize=12, color="#6b7280",
            transform=self.ax.transAxes,
        )
        self.canvas.draw_idle()

    def clear(self) -> None:
        self._cache = None
        self._data = {"carriers": []}
        self._selected_carrier_id = None
        self.show_placeholder("Traitement en cours…")

    def set_selected(
        self, carrier_id: Optional[int], redraw: bool = True
    ) -> None:
        """Met en évidence la porteuse sélectionnée sur le spectre."""
        self._selected_carrier_id = carrier_id
        if redraw:
            self.redraw()

    def _on_click(self, event: Any) -> None:
        """Sélectionne la porteuse cliquée dans le spectre."""
        if self._cache is None or event.inaxes is not self.ax:
            return
        if event.button != 1 or getattr(self.toolbar, "mode", ""):
            return
        if event.xdata is None:
            return
        carrier_id = self._carrier_at(float(event.xdata))
        if self.on_carrier_selected is not None:
            self.on_carrier_selected(carrier_id)
        else:
            self.set_selected(carrier_id)

    def _carrier_at(self, x_mhz: float) -> Optional[int]:
        """Retourne l'id de la porteuse dont le support contient ``x_mhz``."""
        if self._cache is None:
            return None
        f0_hz = float(self._cache["f0_hz"])
        best_id: Optional[int] = None
        best_dist: Optional[float] = None
        for carrier in self._data.get("carriers", []):
            fc = _float_or_none(carrier.get("center_freq_hz"))
            if fc is None:
                continue
            bw = _float_or_none(carrier.get("bandwidth_hz")) or 0.0
            occupied = carrier.get("occupied_band_hz")
            if occupied and len(occupied) == 2:
                lo, hi = float(occupied[0]), float(occupied[1])
            else:
                lo, hi = fc - bw / 2.0, fc + bw / 2.0
            lo_mhz = (lo + f0_hz) / 1e6
            hi_mhz = (hi + f0_hz) / 1e6
            if lo_mhz <= x_mhz <= hi_mhz:
                dist = abs(x_mhz - (fc + f0_hz) / 1e6)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    try:
                        best_id = int(carrier.get("id", -1))
                    except (TypeError, ValueError):
                        best_id = None
        return best_id

    def _draw_selection(self) -> None:
        """Dessine un cadre sombre autour de la porteuse sélectionnée."""
        if self._selected_carrier_id is None or self._cache is None:
            return

        selected: Optional[Dict[str, Any]] = None
        for carrier in self._data.get("carriers", []):
            try:
                if int(carrier.get("id", -1)) == int(
                    self._selected_carrier_id
                ):
                    selected = carrier
                    break
            except (TypeError, ValueError):
                continue
        if selected is None:
            return

        fc = _float_or_none(selected.get("center_freq_hz"))
        if fc is None:
            return
        bw = _float_or_none(selected.get("bandwidth_hz")) or 0.0
        occupied = selected.get("occupied_band_hz")
        if occupied and len(occupied) == 2:
            lo, hi = float(occupied[0]), float(occupied[1])
        else:
            lo, hi = fc - bw / 2.0, fc + bw / 2.0

        f0_hz = float(self._cache["f0_hz"])
        lo_mhz = (lo + f0_hz) / 1e6
        hi_mhz = (hi + f0_hz) / 1e6

        self.ax.axvspan(
            lo_mhz, hi_mhz, color="#111827", alpha=0.10, zorder=9
        )
        self.ax.axvline(lo_mhz, color="#111827", lw=1.8, zorder=10)
        self.ax.axvline(hi_mhz, color="#111827", lw=1.8, zorder=10)

    def set_spectrum(
        self,
        *,
        f_base_mhz: np.ndarray,
        psd_db: np.ndarray,
        fs: float,
        bandwidth: float,
        f0_hz: float,
    ) -> None:
        self._cache = {
            "f_base_mhz": np.asarray(f_base_mhz),
            "psd_db": np.asarray(psd_db),
            "fs": float(fs),
            "bandwidth": float(bandwidth),
            "f0_hz": float(f0_hz),
        }
        self.redraw()

    def update_data(self, data: Dict[str, Any]) -> None:
        self._data = data or {"carriers": []}
        self.redraw()

    def redraw(self) -> None:
        if self._cache is None:
            return
        cache = self._cache
        carriers = list(self._data.get("carriers", []))
        carriers.sort(key=lambda c: float(c.get("center_freq_hz", 0.0)))

        self.ax.clear()
        self.ax.axis("on")
        f_mhz = (
            np.asarray(cache["f_base_mhz"], dtype=float)
            + float(cache["f0_hz"]) / 1e6
        )
        summarize.plot_spectrum_panel(
            self.ax,
            f_mhz,
            np.asarray(cache["psd_db"], dtype=float),
            float(cache["bandwidth"]),
            float(cache["f0_hz"]),
            carriers,
            self._data,
            np.asarray(cache["f_base_mhz"], dtype=float),
        )
        self._draw_selection()
        self.figure.subplots_adjust(
            left=0.075, right=0.985, top=0.90, bottom=0.16
        )
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Tableau des porteuses
# ---------------------------------------------------------------------------

class CarrierTable(ttk.Frame):
    """Tableau enrichi au fil des étapes."""

    COLUMNS: Tuple[Tuple[str, str, int], ...] = (
        ("id", "#", 42),
        ("fc_rf", "Fc RF (MHz)", 115),
        ("bw", "B (MHz)", 90),
        ("snr", "SNR (dB)", 80),
        ("mod", "Modulation", 95),
        ("rs", "Rs", 95),
        ("alpha", "Roll-off", 70),
        ("evm", "EVM (%)", 72),
        ("dvb", "DVB", 75),
        ("fec", "Trame", 70),
        ("modcod", "MODCODs (PLS)", 200),
        ("pls", "PLS majoritaire", 260),
        ("pilots", "Pilotes", 65),
        ("ratio", "Ratio DVB", 95),
        ("state", "État", 90),
    )

    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self.tree = ttk.Treeview(
            self,
            columns=[column[0] for column in self.COLUMNS],
            show="headings",
            selectmode="browse",
        )
        for key, title, width in self.COLUMNS:
            self.tree.heading(key, text=title)
            self.tree.column(
                key, width=width, minwidth=40, anchor="w", stretch=False
            )
        self.tree.column("modcod", stretch=True)
        self.tree.column("pls", stretch=True)
        self.tree.column("state", stretch=True)

        ybar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        xbar = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._cmap = colormaps.get_cmap("tab20")
        self._selected_carrier_id: Optional[int] = None
        self._item_to_carrier: Dict[str, int] = {}
        self._carrier_to_item: Dict[int, str] = {}
        self._updating = False
        self._suppress_select = False
        self.on_carrier_selected: Optional[Callable[[Optional[int]], None]] = None
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

    def update_carriers(self, data: Dict[str, Any]) -> None:
        self._updating = True
        try:
            for item in self.tree.get_children():
                self.tree.delete(item)
            self._item_to_carrier.clear()
            self._carrier_to_item.clear()

            data = data or {}
            carriers = list(data.get("carriers", []))
            carriers.sort(key=lambda c: float(c.get("center_freq_hz", 0.0)))
            f0_hz = float(data.get("source", {}).get("f0_hz", 0.0) or 0.0)

            for k, carrier in enumerate(carriers):
                fc = _carrier_fc_rf(carrier, f0_hz)
                bw = _float_or_none(carrier.get("bandwidth_hz"))
                snr = _float_or_none(carrier.get("snr_db"))
                modulation = _display_modulation(carrier)
                rs = _float_or_none(carrier.get("measured_symbol_rate_hz"))
                alpha = _float_or_none(carrier.get("measured_rolloff"))
                demod = carrier.get("demodulation") or {}
                evm = _float_or_none(demod.get("evm_percent"))
                try:
                    carrier_id = int(carrier.get("id", k))
                except (TypeError, ValueError):
                    carrier_id = k
                values = (
                    f"{carrier_id:02d}",
                    f"{fc / 1e6:.4f}" if fc is not None else "—",
                    f"{bw / 1e6:.4f}" if bw is not None else "—",
                    f"{snr:.2f}" if snr is not None else "—",
                    str(modulation),
                    _fmt_rs(rs),
                    f"{alpha:.2f}" if alpha is not None else "—",
                    f"{evm:.2f}" if evm is not None else "—",
                    str(carrier.get("dvb_standard") or "—"),
                    _carrier_fec_type(carrier),
                    _carrier_modcod(carrier),
                    _carrier_pls_summary(carrier),
                    _carrier_pilots(carrier),
                    _carrier_dvb_ratio(carrier),
                    _carrier_state(carrier),
                )
                tag = f"carrier_{k % 20}"
                self.tree.tag_configure(
                    tag, background=_pastel(self._cmap(k % 20))
                )
                item = self.tree.insert(
                    "", "end", values=values, tags=(tag,)
                )
                self._item_to_carrier[item] = carrier_id
                self._carrier_to_item[carrier_id] = item
        finally:
            self._updating = False

        if self._selected_carrier_id is not None:
            if self._selected_carrier_id in self._carrier_to_item:
                self.select_carrier(self._selected_carrier_id)
            else:
                self.select_carrier(None)

    def select_carrier(self, carrier_id: Optional[int]) -> None:
        """Sélectionne une porteuse dans le tableau, sans rappeler le callback."""
        self._suppress_select = True
        try:
            selection = self.tree.selection()
            if carrier_id is None:
                if selection:
                    self.tree.selection_remove(*selection)
                self._selected_carrier_id = None
                return
            try:
                cid = int(carrier_id)
            except (TypeError, ValueError):
                cid = None
            item = self._carrier_to_item.get(cid) if cid is not None else None
            if item is None:
                if selection:
                    self.tree.selection_remove(*selection)
                self._selected_carrier_id = None
                return
            self.tree.selection_set(item)
            self.tree.focus(item)
            self.tree.see(item)
            self._selected_carrier_id = cid
        finally:
            self._suppress_select = False

    def _on_tree_select(self, _event: Any = None) -> None:
        if self._updating or self._suppress_select:
            return
        selection = self.tree.selection()
        if not selection:
            self._selected_carrier_id = None
            if self.on_carrier_selected is not None:
                self.on_carrier_selected(None)
            return
        carrier_id = self._item_to_carrier.get(selection[0])
        self._selected_carrier_id = carrier_id
        if self.on_carrier_selected is not None:
            self.on_carrier_selected(carrier_id)


# ---------------------------------------------------------------------------
# Vue des constellations IQ
# ---------------------------------------------------------------------------

class ConstellationView(ttk.Frame):
    """Affiche toutes les constellations après synchronisation.

    Les symboles sont lus dans les fichiers ``symbols/carrier_XX.iq``
    produits par ``demodulate.py``.  La grille est défilable ; la porteuse
    sélectionnée dans le tableau ou le spectre est encadrée en orange.
    Cliquer une constellation sélectionne à son tour la porteuse.
    """

    MAX_POINTS_PER_CARRIER = 4000

    def __init__(self, master: tk.Misc):
        super().__init__(master)
        self._run_dir: Optional[str] = None
        self._data: Dict[str, Any] = {"carriers": []}
        self._carriers: List[Dict[str, Any]] = []
        self._selected_carrier_id: Optional[int] = None
        self._tiles: Dict[int, tk.Widget] = {}
        self._tile_positions: Dict[int, Tuple[int, int]] = {}
        self._image_cache: Dict[int, Any] = {}
        self._symbol_cache: Dict[int, np.ndarray] = {}
        self._nrows = 1
        self._ncols = 1
        self.on_refresh: Optional[Callable[[], None]] = None
        self.on_carrier_selected: Optional[Callable[[Optional[int]], None]] = None

        top = ttk.Frame(self)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(
            top, text="IQ Constellation", font=("", 11, "bold")
        ).pack(side="left")
        ttk.Button(
            top, text="Actualiser", command=self._on_refresh
        ).pack(side="left", padx=8)
        self.status_var = tk.StringVar(
            value="Aucune constellation disponible."
        )
        ttk.Label(
            top, textvariable=self.status_var, foreground="#6b7280"
        ).pack(side="left", padx=12)
        ttk.Label(
            top,
            text="Cliquer une constellation pour sélectionner la porteuse.",
            foreground="#6b7280",
        ).pack(side="right")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self._viewport = tk.Canvas(body, highlightthickness=0)
        vbar = ttk.Scrollbar(
            body, orient="vertical", command=self._viewport.yview
        )
        hbar = ttk.Scrollbar(
            body, orient="horizontal", command=self._viewport.xview
        )
        self._viewport.configure(
            yscrollcommand=vbar.set, xscrollcommand=hbar.set
        )
        self._viewport.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")

        # Les vignettes sont des images PIL/Tk placées dans une grille
        # ttk.Frame.  Cela évite tout redimensionnement du canevas
        # matplotlib qui coupait les dernières colonnes sur les écrans
        # HiDPI.
        self._grid = ttk.Frame(self._viewport)
        self._window_id = self._viewport.create_window(
            (0, 0), window=self._grid, anchor="nw"
        )
        self._grid.bind("<Configure>", self._on_grid_configure)
        self._bind_wheel(self._viewport)
        self._bind_wheel(self._grid)
        self.show_placeholder(
            "Les constellations apparaîtront après la démodulation."
        )

    @property
    def selected_carrier_id(self) -> Optional[int]:
        return self._selected_carrier_id

    def clear(self) -> None:
        self._run_dir = None
        self._data = {"carriers": []}
        self._carriers = []
        self._selected_carrier_id = None
        self._tiles = {}
        self._tile_positions = {}
        self._image_cache = {}
        self._symbol_cache = {}
        self.status_var.set("Aucune constellation disponible.")
        self.show_placeholder("En attente de la démodulation…")

    # -- défilement ------------------------------------------------------

    def _bind_wheel(self, widget: tk.Misc) -> None:
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")
        widget.bind("<Button-4>", self._on_wheel_linux, add="+")
        widget.bind("<Button-5>", self._on_wheel_linux, add="+")
        widget.bind("<Shift-MouseWheel>", self._on_hwheel, add="+")

    def _on_mousewheel(self, event: Any) -> None:
        step = -1 if event.delta > 0 else 1
        self._viewport.yview_scroll(step, "units")

    def _on_wheel_linux(self, event: Any) -> None:
        step = -1 if event.num == 4 else 1
        self._viewport.yview_scroll(step, "units")

    def _on_hwheel(self, event: Any) -> None:
        step = -1 if event.delta > 0 else 1
        self._viewport.xview_scroll(step, "units")
        return "break"

    def _on_grid_configure(self, _event: Any = None) -> None:
        self._viewport.configure(scrollregion=self._viewport.bbox("all"))

    def _clear_grid(self) -> None:
        for child in self._grid.winfo_children():
            child.destroy()
        self._tiles = {}
        self._tile_positions = {}

    def show_placeholder(self, text: str) -> None:
        self._clear_grid()
        ttk.Label(
            self._grid, text=text, foreground="#6b7280", padding=28,
        ).grid(row=0, column=0, sticky="nw")
        self._grid.update_idletasks()
        self._on_grid_configure()

    def update_run(
        self, run_dir: Optional[str], data: Dict[str, Any]
    ) -> None:
        new_data = data or {"carriers": []}
        if run_dir != self._run_dir or new_data != self._data:
            self._symbol_cache = {}
            self._image_cache = {}
        self._run_dir = run_dir
        self._data = new_data

        previous_id = self._selected_carrier_id
        carriers = list(self._data.get("carriers", []))
        carriers.sort(key=lambda c: int(c.get("id", 0)))
        self._carriers = carriers

        if previous_id is not None:
            ids = set()
            for carrier in carriers:
                try:
                    ids.add(int(carrier.get("id", -1)))
                except (TypeError, ValueError):
                    continue
            if previous_id not in ids:
                previous_id = None
        if previous_id is None:
            for carrier in carriers:
                try:
                    if self._symbols_path(carrier) is not None:
                        previous_id = int(carrier.get("id", 0))
                        break
                except (TypeError, ValueError):
                    continue
        self._selected_carrier_id = previous_id

        n_symbols = sum(
            1 for c in carriers if self._symbols_path(c) is not None
        )
        if carriers:
            self.status_var.set(
                f"{n_symbols}/{len(carriers)} constellation(s) disponible(s)."
            )
        else:
            self.status_var.set("Aucune constellation disponible.")
        self._plot_all()
        if self._selected_carrier_id is not None:
            self._scroll_to(self._selected_carrier_id)

    def set_selected(self, carrier_id: Optional[int]) -> None:
        if carrier_id is None:
            if self._selected_carrier_id is None:
                return
            self._selected_carrier_id = None
            self._update_selection_styles()
            return
        try:
            cid = int(carrier_id)
        except (TypeError, ValueError):
            return
        self._selected_carrier_id = cid
        if self._tiles:
            self._update_selection_styles()
            self._scroll_to(cid)

    def select_carrier(self, carrier_id: Optional[int]) -> None:
        self.set_selected(carrier_id)

    def _on_refresh(self) -> None:
        if self.on_refresh is not None:
            self.on_refresh()
        else:
            self._plot_all()

    def _on_tile_click(self, carrier_id: int) -> None:
        if self.on_carrier_selected is not None:
            self.on_carrier_selected(int(carrier_id))
        else:
            self.set_selected(int(carrier_id))

    def _symbols_path(self, carrier: Dict[str, Any]) -> Optional[str]:
        demod = carrier.get("demodulation") or {}
        rel = demod.get("symbols_file") or carrier.get("symbols_file")
        if not rel or not self._run_dir:
            return None
        path = rel if os.path.isabs(rel) else os.path.join(
            self._run_dir, rel
        )
        return path if os.path.isfile(path) else None

    def _load_symbols(
        self, carrier: Dict[str, Any]
    ) -> Optional[np.ndarray]:
        try:
            cid = int(carrier.get("id", -1))
        except (TypeError, ValueError):
            return None
        if cid in self._symbol_cache:
            return self._symbol_cache[cid]
        path = self._symbols_path(carrier)
        if path is None:
            self._symbol_cache[cid] = np.array([], dtype=np.complex128)
            return self._symbol_cache[cid]
        try:
            symbols = np.fromfile(path, dtype="<c8")
        except Exception:
            symbols = np.array([], dtype=np.complex128)
        if symbols.size > self.MAX_POINTS_PER_CARRIER:
            idx = np.linspace(
                0, symbols.size - 1, self.MAX_POINTS_PER_CARRIER
            ).astype(np.int64)
            symbols = symbols[idx]
        self._symbol_cache[cid] = symbols
        return symbols

    def _plot_all(self) -> None:
        n = len(self._carriers)
        if n == 0:
            self.show_placeholder("Aucun symbole démodulé disponible.")
            return

        self._clear_grid()
        self._ncols = min(6, max(1, n))
        self._nrows = int(np.ceil(n / self._ncols))

        for idx, carrier in enumerate(self._carriers):
            row, col = divmod(idx, self._ncols)
            try:
                cid = int(carrier.get("id", idx))
            except (TypeError, ValueError):
                cid = idx

            tile = tk.Frame(self._grid, bd=0, padx=2, pady=2)
            tile.grid(row=row, column=col, padx=3, pady=3, sticky="n")
            photo = self._render_vignette(carrier)
            if photo is not None:
                label = tk.Label(
                    tile, image=photo, bd=0, background="white",
                    cursor="hand2",
                )
                label.image = photo  # conserve la référence Tk
                label.pack()
            else:
                label = tk.Label(
                    tile, text="vignette\nindisponible", width=22, height=10,
                    fg="#9ca3af", bg="white", cursor="hand2",
                )
                label.pack()
            label.bind(
                "<Button-1>",
                lambda _e, c=cid: self._on_tile_click(c),
            )
            for widget in (tile, label):
                self._bind_wheel(widget)
            self._tiles[cid] = tile
            self._tile_positions[cid] = (row, col)
            self._apply_tile_style(cid, tile)

        self._grid.update_idletasks()
        self._on_grid_configure()

    def _render_vignette(self, carrier: Dict[str, Any]) -> Any:
        """Rend une constellation en vignette PIL/Tk et la met en cache."""
        try:
            cid = int(carrier.get("id", -1))
        except (TypeError, ValueError):
            cid = -1
        if cid in self._image_cache:
            return self._image_cache[cid]

        if Image is None or ImageTk is None:
            return None

        # Figure hors écran : le rendu est indépendant du canevas Tk, donc
        # aucune colonne ne peut être rognée par un facteur d'échelle.
        figure = Figure(
            figsize=(2.25, 2.25), dpi=90, facecolor="white"
        )
        FigureCanvasAgg(figure)
        ax = figure.add_subplot(111)
        self._plot_one(ax, carrier, selected=False)
        try:
            figure.tight_layout(pad=0.35)
            buffer = io.BytesIO()
            figure.savefig(
                buffer, format="png", dpi=90, facecolor="white"
            )
            buffer.seek(0)
            image = Image.open(buffer).convert("RGB")
            photo = ImageTk.PhotoImage(image)
        except Exception:
            photo = None
        finally:
            figure.clear()
        self._image_cache[cid] = photo
        return photo

    def _apply_tile_style(self, cid: int, tile: tk.Widget) -> None:
        selected = cid == self._selected_carrier_id
        tile.configure(
            background="#fff7ed" if selected else "white",
            highlightthickness=3 if selected else 1,
            highlightbackground="#f59e0b" if selected else "#d1d5db",
            highlightcolor="#f59e0b" if selected else "#d1d5db",
        )

    def _update_selection_styles(self) -> None:
        for cid, tile in self._tiles.items():
            self._apply_tile_style(cid, tile)

    def _plot_one(
        self, ax: Any, carrier: Dict[str, Any], *, selected: bool
    ) -> None:
        symbols = self._load_symbols(carrier)
        if symbols is None or symbols.size == 0:
            ax.text(
                0.5, 0.5, "symboles\nindisponibles",
                ha="center", va="center", fontsize=9, color="#9ca3af",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            return

        demod = carrier.get("demodulation") or {}
        modulation = (
            carrier.get("modulation_label")
            or demod.get("modulation")
            or carrier.get("measured_modulation")
            or ""
        )
        ax.scatter(
            symbols.real, symbols.imag, s=1.5, alpha=0.35,
            color="#2563eb", linewidths=0, label="symboles",
        )
        points = np.array([], dtype=np.complex128)
        try:
            points = np.asarray(constellation_points(modulation))
        except Exception:
            points = np.array([], dtype=np.complex128)
        if points.size:
            ax.scatter(
                points.real, points.imag, s=16, marker="x",
                color="#dc2626", linewidths=1.0,
                label="constellation",
            )
            rmax = float(np.max(np.abs(points)))
        else:
            rmax = 1.0
        amp = float(np.percentile(np.abs(symbols), 99))
        lim = min(2.2, max(1.15, 1.15 * max(rmax, amp)))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.20)
        ax.set_xlabel("I", fontsize=6)
        ax.set_ylabel("Q", fontsize=6)
        ax.tick_params(labelsize=6)

        cid = int(carrier.get("id", 0))
        evm = _float_or_none(demod.get("evm_percent"))
        title = f"#{cid:02d}  {modulation}"
        if evm is not None:
            title += f"\nEVM={evm:.1f}%"
        ax.set_title(
            title,
            fontsize=7.2,
            fontweight="bold" if selected else "normal",
            color="#b45309" if selected else "#111827",
        )
        warnings = _carrier_warnings(carrier)
        if warnings:
            ax.text(
                0.02, 0.02, " · ".join(warnings),
                transform=ax.transAxes, fontsize=5.0,
                color="#b91c1c", va="bottom", ha="left",
            )
        if selected:
            ax.set_facecolor("#fff7ed")
            for spine in ax.spines.values():
                spine.set_color("#f59e0b")
                spine.set_linewidth(2.4)
        else:
            for spine in ax.spines.values():
                spine.set_color("#cbd5e1")
                spine.set_linewidth(0.8)

    def _scroll_to(self, carrier_id: int) -> None:
        tile = self._tiles.get(carrier_id)
        if tile is None:
            return
        self._grid.update_idletasks()
        self._viewport.update_idletasks()

        grid_w = max(1, self._grid.winfo_width())
        grid_h = max(1, self._grid.winfo_height())
        view_w = max(1, self._viewport.winfo_width())
        view_h = max(1, self._viewport.winfo_height())

        x = tile.winfo_x()
        y = tile.winfo_y()
        tw = max(1, tile.winfo_width())
        th = max(1, tile.winfo_height())

        if grid_w > view_w:
            target_x = max(0, min(grid_w - view_w, x - (view_w - tw) // 2))
            self._viewport.xview_moveto(target_x / grid_w)
        else:
            self._viewport.xview_moveto(0.0)
        if grid_h > view_h:
            target_y = max(0, min(grid_h - view_h, y - (view_h - th) // 2))
            self._viewport.yview_moveto(target_y / grid_h)
        else:
            self._viewport.yview_moveto(0.0)


# ---------------------------------------------------------------------------
# Application principale
# ---------------------------------------------------------------------------

class CharacterizationApp(tk.Tk):
    """Fenêtre principale."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Caractérisation RF — Transpondeur")
        self.geometry("1400x900")
        self.minsize(1050, 680)

        self._style()
        self._events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._process_lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._running = False
        self._run_dir: Optional[str] = None
        self._signal_path: Optional[str] = None
        self._descriptor_path: Optional[str] = None
        self._descriptor_is_new = True
        self._selected_carrier_id: Optional[int] = None
        self._run_log_path: Optional[str] = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(QUEUE_POLL_MS, self._poll_events)

    # -- style et construction ------------------------------------------

    def _style(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=24)
        style.configure("Treeview.Heading", font=("", 9, "bold"))
        style.configure("Status.TLabel", foreground="#374151")
        style.configure(
            "Source.TLabel", foreground="#6b7280", font=("", 9)
        )

    def _build_ui(self) -> None:
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=6, pady=6)
        self.notebook = notebook

        self.processing_tab = ttk.Frame(notebook, padding=6)
        self.constellation_tab = ttk.Frame(notebook, padding=6)
        self.parameters_tab = ParameterPanel(notebook, DEFAULT_RUNS_ROOT)
        notebook.add(self.processing_tab, text="Processing")
        notebook.add(self.constellation_tab, text="IQ Constellation")
        notebook.add(self.parameters_tab, text="Parameters")

        self._build_processing(self.processing_tab)
        self.constellation_view = ConstellationView(self.constellation_tab)
        self.constellation_view.pack(fill="both", expand=True)
        self.constellation_view.on_refresh = (
            self._refresh_constellations
        )
        self.constellation_view.on_carrier_selected = (
            self._on_constellation_carrier_selected
        )

    def _build_processing(self, parent: ttk.Frame) -> None:
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(2, weight=4)
        parent.grid_rowconfigure(3, weight=3)
        parent.grid_rowconfigure(4, weight=0)

        toolbar = ttk.Frame(parent)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self.btn_read = ttk.Button(
            toolbar, text="Read signal", command=self._on_read_signal
        )
        self.btn_simulate = ttk.Button(
            toolbar, text="Simulate", command=self._on_simulate
        )
        self.btn_stop = ttk.Button(
            toolbar, text="Arrêter", command=self._on_stop, state="disabled"
        )
        self.btn_read.pack(side="left", padx=(0, 6))
        self.btn_simulate.pack(side="left", padx=(0, 6))
        self.btn_stop.pack(side="left")

        status = ttk.Frame(parent)
        status.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        status.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(
            value="Prêt. Chargez un descripteur ou lancez une simulation."
        )
        self.source_var = tk.StringVar(value="Source : —")
        self.warning_var = tk.StringVar(value="")
        ttk.Label(
            status, textvariable=self.status_var, style="Status.TLabel"
        ).grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(
            status, mode="determinate", maximum=100.0, length=260
        )
        self.progress.grid(row=0, column=1, sticky="e")
        ttk.Label(
            status, textvariable=self.source_var, style="Source.TLabel"
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))
        ttk.Label(
            status,
            textvariable=self.warning_var,
            foreground="#b45309",
            font=("", 9, "bold"),
            wraplength=1250,
            justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))

        spectrum_frame = ttk.LabelFrame(
            parent, text="Spectre du transpondeur", padding=4
        )
        spectrum_frame.grid(row=2, column=0, sticky="nsew", pady=(0, 6))
        spectrum_frame.rowconfigure(0, weight=1)
        spectrum_frame.columnconfigure(0, weight=1)
        self.spectrum_view = SpectrumView(spectrum_frame)
        self.spectrum_view.grid(row=0, column=0, sticky="nsew")

        table_frame = ttk.LabelFrame(
            parent, text="Porteuses détectées et caractéristiques", padding=4
        )
        table_frame.grid(row=3, column=0, sticky="nsew", pady=(0, 6))
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        self.table = CarrierTable(table_frame)
        self.table.grid(row=0, column=0, sticky="nsew")
        self.table.on_carrier_selected = self._on_table_carrier_selected
        self.spectrum_view.on_carrier_selected = (
            self._on_spectrum_carrier_selected
        )

        log_frame = ttk.LabelFrame(parent, text="Journal", padding=4)
        log_frame.grid(row=4, column=0, sticky="nsew")
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(
            log_frame,
            height=7,
            wrap="none",
            state="disabled",
            font=("TkFixedFont", 9),
            background="#111827",
            foreground="#e5e7eb",
            insertbackground="#e5e7eb",
        )
        ybar = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.log_text.yview
        )
        xbar = ttk.Scrollbar(
            log_frame, orient="horizontal", command=self.log_text.xview
        )
        self.log_text.configure(yscrollcommand=ybar.set, xscrollcommand=xbar.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        ybar.grid(row=0, column=1, sticky="ns")
        xbar.grid(row=1, column=0, sticky="ew")

    # -- file d'événements ----------------------------------------------

    def _emit(self, kind: str, **payload: Any) -> None:
        self._events.put({"type": kind, **payload})

    def _poll_events(self) -> None:
        try:
            while True:
                event = self._events.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass
        self.after(QUEUE_POLL_MS, self._poll_events)

    def _handle_event(self, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "log":
            self._append_log(str(event.get("text", "")))
        elif kind == "status":
            self.status_var.set(str(event.get("text", "")))
        elif kind == "stage":
            index = int(event.get("index", 0))
            total = max(1, int(event.get("total", 1)))
            name = str(event.get("name", ""))
            self.status_var.set(f"Étape {index}/{total} : {name}")
            self.progress["value"] = 100.0 * (index - 1) / total
        elif kind == "progress":
            self.progress["value"] = float(event.get("value", 0.0))
        elif kind == "warning":
            self.warning_var.set(str(event.get("text", "")))
        elif kind == "source":
            self._signal_path = event.get("signal_path")
            self._descriptor_path = event.get("descriptor_path")
            self._run_dir = event.get("run_dir")
            self._descriptor_is_new = bool(
                event.get("is_descriptor", True)
            )
            self.source_var.set(
                f"Source : {os.path.basename(self._signal_path or '—')}"
                f"   ·   Descripteur : "
                f"{os.path.basename(self._descriptor_path or '—')}"
                f"   ·   Run : {self._run_dir or '—'}"
            )
        elif kind == "spectrum":
            self.spectrum_view.set_spectrum(
                f_base_mhz=event["f_base_mhz"],
                psd_db=event["psd_db"],
                fs=float(event["fs"]),
                bandwidth=float(event["bandwidth"]),
                f0_hz=float(event["f0_hz"]),
            )
        elif kind == "data":
            data = event.get("data") or {"carriers": []}
            available: set[int] = set()
            for carrier in data.get("carriers", []):
                try:
                    available.add(int(carrier.get("id", -1)))
                except (TypeError, ValueError):
                    continue
            if self._selected_carrier_id not in available:
                self._selected_carrier_id = None
            self.spectrum_view.set_selected(
                self._selected_carrier_id, redraw=False
            )
            self.spectrum_view.update_data(data)
            self.table.update_carriers(data)
        elif kind == "constellations":
            self.constellation_view.update_run(
                event.get("run_dir"), event.get("data") or {}
            )
            if self._selected_carrier_id is not None:
                self.constellation_view.set_selected(
                    self._selected_carrier_id
                )
            else:
                selected = self.constellation_view.selected_carrier_id
                if selected is not None:
                    self._selected_carrier_id = selected
                    self.table.select_carrier(selected)
                    self.spectrum_view.set_selected(selected)
        elif kind == "done":
            self._finish_run(True, "Traitement terminé.")
            if event.get("open_folder"):
                self._open_folder(self._run_dir)
        elif kind == "cancelled":
            self._finish_run(False, "Traitement interrompu.")
        elif kind == "error":
            message = str(event.get("message", "Erreur inconnue."))
            self._append_log(f"[GUI] ERREUR : {message}")
            self._finish_run(False, "Erreur de traitement.")
            messagebox.showerror("Erreur de traitement", message)

    def _append_log(self, line: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line + "\n")
        line_count = int(self.log_text.index("end-1c").split(".")[0])
        if line_count > LOG_MAX_LINES:
            self.log_text.delete(
                "1.0", f"{line_count - LOG_MAX_LINES + 200}.0"
            )
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        if self._run_log_path:
            try:
                with open(
                    self._run_log_path, "a", encoding="utf-8"
                ) as fh:
                    fh.write(line + "\n")
            except OSError:
                self._run_log_path = None

    def _finish_run(self, success: bool, message: str) -> None:
        self._running = False
        self.btn_read.configure(state="normal")
        self.btn_simulate.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.status_var.set(message)
        if success:
            self.progress["value"] = 100.0
        with self._process_lock:
            self._process = None

    # -- sélection croisée table / spectre ------------------------------

    def _on_table_carrier_selected(
        self, carrier_id: Optional[int]
    ) -> None:
        """Une ligne du tableau a été sélectionnée : mettre le spectre à jour."""
        self._selected_carrier_id = carrier_id
        self.spectrum_view.set_selected(carrier_id)
        self.constellation_view.select_carrier(carrier_id)

    def _on_spectrum_carrier_selected(
        self, carrier_id: Optional[int]
    ) -> None:
        """Une porteuse a été cliquée dans le spectre : sélectionner la ligne."""
        self._selected_carrier_id = carrier_id
        self.table.select_carrier(carrier_id)
        self.spectrum_view.set_selected(carrier_id)
        self.constellation_view.select_carrier(carrier_id)

    def _on_constellation_carrier_selected(
        self, carrier_id: Optional[int]
    ) -> None:
        """Une constellation a été cliquée : sélectionner partout."""
        self._selected_carrier_id = carrier_id
        self.table.select_carrier(carrier_id)
        self.spectrum_view.set_selected(carrier_id)
        self.constellation_view.set_selected(carrier_id)

    def _refresh_constellations(self) -> None:
        if not self._run_dir:
            return
        data = _safe_read_json(
            os.path.join(self._run_dir, "carriers.json")
        )
        if data is not None:
            self.constellation_view.update_run(self._run_dir, data)
            if self._selected_carrier_id is not None:
                self.constellation_view.set_selected(
                    self._selected_carrier_id
                )
            else:
                selected = self.constellation_view.selected_carrier_id
                if selected is not None:
                    self._selected_carrier_id = selected
                    self.table.select_carrier(selected)
                    self.spectrum_view.set_selected(selected)

    # -- lancement -------------------------------------------------------

    def _on_read_signal(self) -> None:
        if self._running:
            return
        path = filedialog.askopenfilename(
            title="Choisir le descripteur d'acquisition",
            filetypes=(("Descripteur JSON", "*.json"), ("Tous", "*")),
        )
        if not path:
            return
        try:
            params = self.parameters_tab.collect(include_simulation=False)
            signal_path, is_new = _resolve_descriptor_signal(path)
        except Exception as exc:
            messagebox.showerror("Signal invalide", str(exc))
            return

        try:
            run_dir = self._create_run_dir(
                "read", descriptor_path=path,
                runs_root=params["runs_root"],
            )
        except Exception as exc:
            messagebox.showerror("Répertoire de run", str(exc))
            return

        self._start_run(
            mode="read",
            descriptor_path=os.path.abspath(path),
            signal_path=signal_path,
            is_descriptor=is_new,
            params=params,
            run_dir=run_dir,
        )

    def _on_simulate(self) -> None:
        if self._running:
            return
        try:
            params = self.parameters_tab.collect(include_simulation=True)
        except Exception as exc:
            messagebox.showerror("Paramètres invalides", str(exc))
            return

        try:
            run_dir = self._create_run_dir(
                "simulate", runs_root=params["runs_root"]
            )
        except Exception as exc:
            messagebox.showerror("Répertoire de run", str(exc))
            return

        self._start_run(
            mode="simulate",
            descriptor_path=None,
            signal_path=None,
            is_descriptor=True,
            params=params,
            run_dir=run_dir,
        )

    def _create_run_dir(
        self,
        mode: str,
        *,
        runs_root: str,
        descriptor_path: Optional[str] = None,
    ) -> str:
        root = os.path.abspath(os.path.expanduser(runs_root))
        os.makedirs(root, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if mode == "simulate":
            name = f"gui_sim_{stamp}"
        else:
            stem = os.path.splitext(
                os.path.basename(descriptor_path or "signal")
            )[0] or "signal"
            name = f"gui_{stem}_{stamp}"
        path = os.path.join(root, name)
        suffix = 1
        while os.path.exists(path):
            path = os.path.join(root, f"{name}_{suffix}")
            suffix += 1
        os.makedirs(path, exist_ok=False)
        return path

    def _start_run(
        self,
        *,
        mode: str,
        descriptor_path: Optional[str],
        signal_path: Optional[str],
        is_descriptor: bool,
        params: Dict[str, Any],
        run_dir: str,
    ) -> None:
        self._running = True
        self._stop_event.clear()
        self.btn_read.configure(state="disabled")
        self.btn_simulate.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.progress["value"] = 0.0
        self.status_var.set("Démarrage du traitement…")
        self.warning_var.set("")
        self.source_var.set(f"Run : {run_dir}")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._run_log_path = os.path.join(run_dir, "run.log")
        try:
            with open(self._run_log_path, "w", encoding="utf-8") as fh:
                fh.write(f"Run : {run_dir}\n")
                fh.write(f"Mode : {mode}\n")
                fh.write("=" * 78 + "\n")
        except OSError:
            self._run_log_path = None
        self._selected_carrier_id = None
        self.spectrum_view.clear()
        self.constellation_view.clear()
        self.table.select_carrier(None)
        self.table.update_carriers({"carriers": []})

        self._run_dir = run_dir
        self._signal_path = signal_path
        self._descriptor_path = descriptor_path
        self._descriptor_is_new = is_descriptor

        worker = threading.Thread(
            target=self._pipeline_worker,
            args=(
                mode, descriptor_path, signal_path, is_descriptor,
                params, run_dir,
            ),
            daemon=True,
        )
        worker.start()

    def _on_stop(self) -> None:
        if not self._running:
            return
        self.status_var.set("Interruption demandée…")
        self._stop_event.set()
        with self._process_lock:
            proc = self._process
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _on_close(self) -> None:
        if self._running:
            if not messagebox.askyesno(
                "Quitter",
                "Un traitement est en cours. Voulez-vous l'interrompre "
                "et quitter ?",
            ):
                return
            self._stop_event.set()
            with self._process_lock:
                proc = self._process
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        self.destroy()

    def _open_folder(self, path: Optional[str]) -> None:
        if not path:
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            self._append_log(f"[GUI] Impossible d'ouvrir le dossier : {exc}")

    # -- worker ----------------------------------------------------------

    def _pipeline_worker(
        self,
        mode: str,
        descriptor_path: Optional[str],
        signal_path: Optional[str],
        is_descriptor: bool,
        params: Dict[str, Any],
        run_dir: str,
    ) -> None:
        try:
            if mode == "simulate":
                total = 7
                self._emit(
                    "stage", index=1, total=total,
                    name="Simulation du transpondeur",
                )
                self._run_command(self._simulation_command(params), run_dir)
                signal_path = os.path.join(run_dir, "signal.bin")
                descriptor_path = os.path.join(run_dir, "acquisition.json")
                is_descriptor = True
                self._emit("progress", value=100.0 / total)

                sim_params = _safe_read_json(
                    os.path.join(run_dir, "signal_params.json")
                )
                warnings = (
                    sim_params.get("warnings", []) if sim_params else []
                )
                if warnings:
                    self._emit(
                        "warning",
                        text=(
                            f"Attention : {len(warnings)} porteuse(s) DVB-S "
                            "ont une marge utile insuffisante pour la "
                            "détection. Détail dans le journal ; augmentez "
                            "la durée de simulation (0,3 s ou plus conseillé)."
                        ),
                    )

                self._emit(
                    "source",
                    signal_path=signal_path,
                    descriptor_path=descriptor_path,
                    run_dir=run_dir,
                    is_descriptor=True,
                )
                self._emit("data", data={"carriers": []})
                self._emit("status", text="Calcul du spectre initial…")
                self._emit_spectrum(
                    run_dir, signal_path, descriptor_path, params,
                    {"carriers": []},
                )
                start_index = 2
            else:
                total = 6
                if signal_path is None or descriptor_path is None:
                    raise RuntimeError(
                        "Descripteur ou fichier I/Q manquant."
                    )
                self._emit(
                    "source",
                    signal_path=signal_path,
                    descriptor_path=descriptor_path,
                    run_dir=run_dir,
                    is_descriptor=is_descriptor,
                )
                self._emit("data", data={"carriers": []})
                self._emit("status", text="Calcul du spectre initial…")
                self._emit_spectrum(
                    run_dir, signal_path, descriptor_path, params,
                    {"carriers": []},
                )
                start_index = 1

            steps = self._processing_commands(
                params, signal_path, descriptor_path, is_descriptor
            )
            for index, (name, command) in enumerate(
                steps, start=start_index
            ):
                if self._stop_event.is_set():
                    raise PipelineCancelled()
                self._emit(
                    "stage", index=index, total=total,
                    name=STEP_LABELS[name],
                )
                self._run_command(command, run_dir)
                data = _safe_read_json(
                    os.path.join(run_dir, "carriers.json")
                )
                if data is not None:
                    self._emit("data", data=data)
                    if name == "demodulate":
                        self._emit(
                            "constellations",
                            run_dir=run_dir,
                            data=data,
                        )
                self._emit("progress", value=100.0 * index / total)

            self._emit(
                "done", run_dir=run_dir,
                open_folder=bool(params.get("open_folder")),
            )
        except PipelineCancelled:
            self._emit("cancelled")
        except Exception as exc:
            self._emit("error", message=str(exc))
        finally:
            with self._process_lock:
                self._process = None

    def _run_command(
        self, command: Sequence[str], run_dir: str
    ) -> None:
        if self._stop_event.is_set():
            raise PipelineCancelled()

        self._emit("log", text="$ " + shlex.join(command))
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.Popen(
            list(command),
            cwd=run_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        with self._process_lock:
            self._process = proc

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                if self._stop_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise PipelineCancelled()
                self._emit("log", text=line.rstrip("\n"))
            returncode = proc.wait()
        finally:
            with self._process_lock:
                self._process = None

        if self._stop_event.is_set():
            raise PipelineCancelled()
        if returncode != 0:
            script = os.path.basename(command[1])
            raise RuntimeError(
                f"La commande {script} a échoué (code {returncode}). "
                "Consultez le journal pour le détail."
            )

    def _emit_spectrum(
        self,
        run_dir: str,
        signal_path: str,
        descriptor_path: str,
        params: Dict[str, Any],
        data: Dict[str, Any],
    ) -> None:
        try:
            (
                f_base_mhz,
                psd_db,
                fs,
                bandwidth,
                _signal_used,
                _params_used,
                f0_hz,
            ) = summarize.load_spectrum(
                data=data or {"carriers": []},
                base_dir=run_dir,
                signal_path=signal_path,
                params_path=descriptor_path,
                nperseg=params.get("spectrum_nperseg"),
            )
        except Exception as exc:
            self._emit("log", text=f"[GUI] Spectre indisponible : {exc}")
            return
        self._emit(
            "spectrum",
            f_base_mhz=f_base_mhz,
            psd_db=psd_db,
            fs=fs,
            bandwidth=bandwidth,
            f0_hz=f0_hz,
        )

    # -- construction des commandes -------------------------------------

    def _simulation_command(self, params: Dict[str, Any]) -> List[str]:
        command = [
            sys.executable, _script("transponder.py"),
            "--duration", _g(params["duration"]),
            "--f0", _g(params["f0"]),
            "--fs", _g(params["fs"]),
            "--bandwidth", _g(params["bandwidth"]),
            "--min-symbol-rate-kbaud", _g(
                params["min_symbol_rate_kbaud"]
            ),
            "--max-symbol-rate-kbaud", _g(
                params["max_symbol_rate_kbaud"]
            ),
            "--carriers-min", str(params["min_carriers"]),
            "--carriers-max", str(params["max_carriers"]),
            "--snr-min-db", _g(params["snr_min_db"]),
            "--snr-max-db", _g(params["snr_max_db"]),
            "--format", params["format"],
            "--peak-fraction", _g(params["peak_fraction"]),
            "--seed", str(params["seed"]),
            "--output", "signal.bin",
            "--json", "signal_params.json",
            "--descriptor", "acquisition.json",
            "--spectrum", "spectrum.png",
            "--no-show",
            "--dvb-share", _g(params["dvb_share"]),
            "--dvb-standards", params["dvb_standards"],
            "--dvb-pilots", params["dvb_pilots"],
            "--qpsk-mode", params["qpsk_mode"],
        ]
        if params.get("carriers") is not None:
            command += ["--carriers", str(params["carriers"])]
        if params.get("modulations"):
            command += ["--modulations", params["modulations"]]
        return command

    def _processing_commands(
        self,
        params: Dict[str, Any],
        signal_path: str,
        descriptor_path: str,
        is_descriptor: bool,
    ) -> List[Tuple[str, List[str]]]:
        return [
            (
                "detect",
                self._detect_command(
                    params, signal_path, descriptor_path, is_descriptor
                ),
            ),
            (
                "channelize",
                self._channelize_command(
                    params, signal_path, descriptor_path
                ),
            ),
            ("analyze", self._analyze_command(params)),
            ("demodulate", self._demodulate_command(params)),
            ("dvb_detect", self._dvb_detect_command(params)),
            (
                "summarize",
                self._summarize_command(
                    params, signal_path, descriptor_path
                ),
            ),
        ]

    def _detect_command(
        self,
        params: Dict[str, Any],
        signal_path: str,
        descriptor_path: str,
        is_descriptor: bool,
    ) -> List[str]:
        detector = params.get("detector", "cfar")
        command = [
            sys.executable, _script("detect.py"),
            "--signal", signal_path,
            "--descriptor" if is_descriptor else "--params", descriptor_path,
            "--output", "carriers.json",
            "--plot", "detection.png",
            "--no-show",
            "--detector", detector,
        ]
        if detector == "unet":
            command += [
                "--unet-device", params.get("unet_device") or "auto",
                "--unet-min-snr-db", _g(params.get("unet_min_snr_db", 0.0)),
            ]
            if params.get("unet_checkpoint"):
                command += [
                    "--unet-checkpoint", params["unet_checkpoint"]
                ]
            if params.get("unet_repo"):
                command += ["--unet-repo", params["unet_repo"]]
            if params.get("unet_threshold") is not None:
                command += [
                    "--unet-threshold", _g(params["unet_threshold"])
                ]
            if not params.get("unet_refine_edges", True):
                command += ["--no-unet-refine-edges"]
            return command

        command += [
            "--cfar-mode", params["cfar_mode"],
            "--threshold-db", _g(params["threshold_db"]),
            "--cfar-percentile", _g(params["cfar_percentile"]),
            "--coarse-threshold-db", _g(
                params["coarse_threshold_db"]
            ),
            "--merge-dip-db", _g(params["merge_dip_db"]),
            "--merge-max-gap-ratio", _g(
                params["merge_max_gap_ratio"]
            ),
            "--target-df-hz", _g(params["target_df_hz"]),
            "--psd-min-averages", str(params["psd_min_averages"]),
            "--min-peak-distance-hz", _g(
                params["min_peak_distance_hz"]
            ),
            "--min-bandwidth-hz", _g(params["min_bandwidth_hz"]),
            "--radiometer-sigma", _g(params["radiometer_sigma"]),
            "--radiometer-min-snr-db", _g(
                params["radiometer_min_snr_db"]
            ),
            "--radiometer-max-bw-fraction", _g(
                params["radiometer_max_bw_fraction"]
            ),
            "--prominence-db", _g(params["prominence_db"]),
            "--edge-drop-db", _g(params["edge_drop_db"]),
            "--edge-floor-db", _g(params["edge_floor_db"]),
        ]
        if params.get("det_nperseg") is not None:
            command += ["--nperseg", str(params["det_nperseg"])]
        if params.get("cfar_window_mhz") is not None:
            command += [
                "--cfar-window-mhz", _g(params["cfar_window_mhz"])
            ]
        if not params.get("refine", True):
            command += ["--no-refine"]
        return command

    def _channelize_command(
        self,
        params: Dict[str, Any],
        signal_path: str,
        descriptor_path: str,
    ) -> List[str]:
        command = [
            sys.executable, _script("channelize.py"),
            "--carriers", "carriers.json",
            "--signal", signal_path,
            "--params", descriptor_path,
            "--outdir", "channels",
            "--oversampling", _g(params["oversampling"]),
            "--filter-margin", _g(params["filter_margin"]),
            "--quiet",
        ]
        if params.get("generate_figures"):
            command += ["--plot", "channels.png"]
        else:
            command += ["--no-plot"]
        return command

    def _analyze_command(self, params: Dict[str, Any]) -> List[str]:
        command = [
            sys.executable, _script("analyze.py"),
            "--carriers", "carriers.json",
            "--quiet",
        ]
        if params.get("generate_figures"):
            command += [
                "--plot", "analysis.png",
                "--cyclo-plot", "cyclospectrum.png",
            ]
        else:
            command += ["--no-plot"]
        if params.get("ana_nperseg") is not None:
            command += ["--nperseg", str(params["ana_nperseg"])]
        command += [
            "--cyclo-search-percent", _g(params["cyclo_search_percent"]),
            "--cyclo-min-prominence-db",
            _g(params["cyclo_min_prominence_db"]),
        ]
        return command

    def _demodulate_command(self, params: Dict[str, Any]) -> List[str]:
        command = [
            sys.executable, _script("demodulate.py"),
            "--carriers", "carriers.json",
            "--outdir", "symbols",
            "--sps", str(params["dem_sps"]),
            "--span", str(params["dem_span"]),
            "--cfo-search-khz", _g(params["dem_cfo_search_khz"]),
            "--quiet",
        ]
        if params.get("generate_figures"):
            command += ["--plot", "constellations.png"]
        else:
            command += ["--no-plot"]
        return command

    def _dvb_detect_command(self, params: Dict[str, Any]) -> List[str]:
        command = [
            sys.executable, _script("dvb_detect.py"),
            "--carriers", "carriers.json",
            "--symbols-dir", "symbols",
            "--ts-dir", "dvb_s_ts",
            "--frames-dir", "dvb_frames",
            "--pfa", _g(params["dvb_pfa"]),
            "--rm-metric-ratio", _g(params["dvb_rm_metric_ratio"]),
            "--dvbs-min-symbols", str(params["dvb_min_symbols"]),
            "--quiet",
        ]
        if params.get("dvb_max_candidates") is not None:
            command += [
                "--max-candidates", str(params["dvb_max_candidates"])
            ]
        if not params.get("dvb_enable_dvbs", True):
            command += ["--no-dvbs"]
        if not params.get("dvb_enable_dsngh", True):
            command += ["--no-dsngh"]
        return command

    def _summarize_command(
        self,
        params: Dict[str, Any],
        signal_path: str,
        descriptor_path: str,
    ) -> List[str]:
        command = [
            sys.executable, _script("summarize.py"),
            "--carriers", "carriers.json",
            "--signal", signal_path,
            "--params", descriptor_path,
            "--output", "summary.png",
            "--no-show",
        ]
        if params.get("spectrum_nperseg") is not None:
            command += [
                "--nperseg", str(params["spectrum_nperseg"])
            ]
        return command


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def main() -> int:
    try:
        app = CharacterizationApp()
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        print(f"Impossible de démarrer la GUI : {exc}", file=sys.stderr)
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
