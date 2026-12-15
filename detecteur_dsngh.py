"""
Détecteur DVB-DSNG (ETSI EN 301 210) pour signaux IQ synchronisés.

Le DVB-DSNG étend le DVB-S à la 8PSK et à la 16QAM avec un codage
« pragmatic trellis » : le code convolutif K=7 (171,133) du DVB-S est
appliqué à une partie des bits (branche E), l'autre partie étant transmise
sans codage (branche NE).  Les tables 3 et 4 de l'EN 301 210 définissent la
conversion parallèle/parallèle des octets et le séquenceur de symboles ; les
figures 7, 10 et 13 donnent les correspondances bits/constellation.

Modes reconnus :
    - 8PSK 2/3, 8PSK 5/6, 8PSK 8/9 ;
    - 16QAM 3/4, 16QAM 7/8.

Le QPSK du DVB-DSNG est identique au DVB-S (mêmes taux de codage et même
chaîne Viterbi/RS) : il est délégué à ``detecteur_dvbs`` lorsque le DVB-S
n'a pas abouti.

Le détecteur teste les deux orientations I/Q (directe ou conjuguée), les
rotations de constellation (8PSK : 8 rotations de 45° ; 16QAM : 4 rotations
de 90°) et les décalages de groupe du séquenceur.  La validation finale est
la même que pour le DVB-S : désentrelacement convolutif, Reed-Solomon
RS(204,188), chaîne de sync bytes MPEG-TS et extraction du flux TS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

import detecteur_dvbs as dvbs


# ---------------------------------------------------------------------------
# Constantes et modes
# ---------------------------------------------------------------------------

SCREEN_SYMBOLS = 32768
# Préfiltrage en deux temps : un premier passage très court classe toutes les
# hypothèses, puis seules les meilleures sont re-notées sur SCREEN_SYMBOLS.
SCREEN_SHORT_SYMBOLS = 4096
SCREEN_SHORT_TOP_K = 64
SCREEN_SYNC_PACKETS = 20
MIN_RS_PACKETS = 2
MAX_FULL_CANDIDATES = 16

#: Demi-largeur (en Hz) inutile ici : le détecteur travaille sur les
#: symboles déjà démodulés.


class DSNGHResult(NamedTuple):
    """Résultat de la détection DVB-DSNG."""

    is_dsngh: bool
    modulation: Optional[str] = None
    code_rate: Optional[str] = None
    ts_bytes: Optional[bytes] = None
    rotation_deg: Optional[float] = None
    iq_inverted: Optional[bool] = None
    group_offset: Optional[int] = None
    score: int = 0
    total_sync: int = 0
    rs_packets_ok: int = 0


@dataclass(frozen=True)
class _Mode:
    modulation: str
    code_rate: str
    group_symbols: int
    group_bytes: Tuple[str, ...]
    inner_rate: str
    coded_bits_per_symbol: int
    constellation: str
    e_bits_per_group: int


_MODES: Tuple[_Mode, ...] = (
    _Mode("8PSK", "2/3", 8, ("A", "B"), "1/2", 2, "8psk23", 8),
    _Mode("8PSK", "5/6", 16, ("A", "B", "D", "F", "G"), "1/2", 1, "8psk", 8),
    _Mode("8PSK", "8/9", 12, ("A", "B", "D", "F"), "2/3", 1, "8psk", 8),
    _Mode("16QAM", "3/4", 8, ("A", "B", "D"), "1/2", 2, "16qam", 8),
    _Mode(
        "16QAM", "7/8", 16,
        ("A", "B", "D", "F", "G", "H", "L"),
        "3/4", 2, "16qam", 24,
    ),
)

_MODES_BY_MODULATION: Dict[str, Tuple[_Mode, ...]] = {
    "8PSK": tuple(m for m in _MODES if m.modulation == "8PSK"),
    "16QAM": tuple(m for m in _MODES if m.modulation == "16QAM"),
    "QPSK": (),
}

#: Constellations 8PSK DVB-DSNG (points à 22,5° + k*45°).
_PSK8_POINTS = np.exp(1j * np.deg2rad(22.5 + 45.0 * np.arange(8)))
#: Figure 7 (8PSK 2/3) : colonnes (U1, C2, C1).
_LABELS_8PSK23 = np.array(
    [
        (0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
        (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0),
    ],
    dtype=np.uint8,
)
#: Figures 5/6 et 8/9 : U2,U1,C1 est la représentation binaire de k.
_LABELS_8PSK_NAT = np.array(
    [
        ((k >> 2) & 1, (k >> 1) & 1, k & 1) for k in range(8)
    ],
    dtype=np.uint8,
)

#: 16QAM (figure 13) : niveaux I/Q [-3,-1,+1,+3]/sqrt(10).
_QAM_LEVELS = np.array([3.0, 1.0, -1.0, -3.0], dtype=np.float64) / np.sqrt(10.0)
#: Correspondance niveau -> (U, C) : -3->11, -1->10, +1->01, +3->00
#: dans l'ordre des niveaux [3,1,-1,-3] : (0,0),(0,1),(1,0),(1,1).
_QAM_UC = np.array([(0, 0), (0, 1), (1, 0), (1, 1)], dtype=np.uint8)
_QAM_THRESHOLD = 2.0 / np.sqrt(10.0)


# ---------------------------------------------------------------------------
# Démodulation souple / dure
# ---------------------------------------------------------------------------

def _soft_bit_from_labels(
    distances_sq: np.ndarray,
    labels: np.ndarray,
    column: int,
) -> np.ndarray:
    """Différence de distance au plus proche point de bit 0 / bit 1.

    ``distances_sq`` est de forme (N, M) et contient les distances
    euclidiennes au carré aux M points.  Une valeur positive signifie que le
    bit 0 est plus probable (convention de ``viterbi_soft``).
    """
    mask0 = labels[:, column] == 0
    mask1 = ~mask0
    d0 = np.min(distances_sq[:, mask0], axis=1)
    d1 = np.min(distances_sq[:, mask1], axis=1)
    return (d1 - d0).astype(np.float32)


def _extract_8psk(
    aligned: np.ndarray,
    mode: _Mode,
    soft: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Extrait les bits durs U et les bits codés C (souples ou durs)."""
    if soft:
        distances_sq = np.abs(
            aligned[:, None] - _PSK8_POINTS[None, :]
        ) ** 2
        index = np.argmin(distances_sq, axis=1)
        if mode.constellation == "8psk23":
            u1 = _LABELS_8PSK23[index, 0]
            c1_soft = _soft_bit_from_labels(
                distances_sq, _LABELS_8PSK23, 2
            )
            c2_soft = _soft_bit_from_labels(
                distances_sq, _LABELS_8PSK23, 1
            )
            return u1, None, c1_soft, c2_soft
        u2 = _LABELS_8PSK_NAT[index, 0]
        u1 = _LABELS_8PSK_NAT[index, 1]
        c1_soft = _soft_bit_from_labels(
            distances_sq, _LABELS_8PSK_NAT, 2
        )
        return u1, u2, c1_soft, None

    # Décisions dures rapides par quantification d'angle : les points sont
    # à 22,5° + k*45° dans le repère aligné.
    angle = np.angle(aligned)
    index = (
        np.floor((angle - np.pi / 8.0) / (np.pi / 4.0) + 0.5)
        .astype(np.int64)
        % 8
    )
    if mode.constellation == "8psk23":
        c1 = _LABELS_8PSK23[index, 2]
        c2 = _LABELS_8PSK23[index, 1]
        u1 = _LABELS_8PSK23[index, 0]
        return (
            u1,
            None,
            (1.0 - 2.0 * c1).astype(np.float32),
            (1.0 - 2.0 * c2).astype(np.float32),
        )
    c1 = index & 1
    u1 = (index >> 1) & 1
    u2 = (index >> 2) & 1
    return (
        u1.astype(np.uint8),
        u2.astype(np.uint8),
        (1.0 - 2.0 * c1).astype(np.float32),
        None,
    )


def _qam_level_index(values: np.ndarray) -> np.ndarray:
    """Indice de niveau 16QAM (0:+3, 1:+1, 2:-1, 3:-3) pour I ou Q."""
    return np.where(
        values > _QAM_THRESHOLD,
        0,
        np.where(
            values > 0.0,
            1,
            np.where(values > -_QAM_THRESHOLD, 2, 3),
        ),
    ).astype(np.int64)


def _extract_16qam(
    aligned: np.ndarray,
    soft: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extrait U1,U2 et les bits codés C1,C2 (souples ou durs)."""
    real = aligned.real
    imag = aligned.imag
    i_idx = _qam_level_index(real)
    q_idx = _qam_level_index(imag)
    u1 = _QAM_UC[i_idx, 0]
    c1 = _QAM_UC[i_idx, 1]
    u2 = _QAM_UC[q_idx, 0]
    c2 = _QAM_UC[q_idx, 1]
    if not soft:
        return (
            u1, u2,
            (1.0 - 2.0 * c1).astype(np.float32),
            (1.0 - 2.0 * c2).astype(np.float32),
        )

    # C1=0 pour les niveaux +3 et -1 ; C1=1 pour +1 et -3.
    c1_d0 = np.minimum(
        np.abs(real - _QAM_LEVELS[0]),
        np.abs(real - _QAM_LEVELS[2]),
    )
    c1_d1 = np.minimum(
        np.abs(real - _QAM_LEVELS[1]),
        np.abs(real - _QAM_LEVELS[3]),
    )
    c1_soft = (c1_d1 ** 2 - c1_d0 ** 2).astype(np.float32)
    c2_d0 = np.minimum(
        np.abs(imag - _QAM_LEVELS[0]),
        np.abs(imag - _QAM_LEVELS[2]),
    )
    c2_d1 = np.minimum(
        np.abs(imag - _QAM_LEVELS[1]),
        np.abs(imag - _QAM_LEVELS[3]),
    )
    c2_soft = (c2_d1 ** 2 - c2_d0 ** 2).astype(np.float32)
    return u1, u2, c1_soft, c2_soft


# ---------------------------------------------------------------------------
# Reconstruction des octets
# ---------------------------------------------------------------------------

def _pack_bits(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.astype(np.uint8), axis=1).ravel()


def _build_bytes(
    mode: _Mode,
    eb: np.ndarray,
    u1: np.ndarray,
    u2: Optional[np.ndarray],
    n_groups: int,
) -> bytes:
    """Inverse la conversion P/P et le séquenceur de symboles (tables 3/4)."""
    rate = mode.code_rate

    if mode.modulation == "8PSK" and rate == "2/3":
        # E1 = A0..A7 (A7..A0 en série) ; NE1 = B0..B7 (B7..B0).
        A = _pack_bits(eb)
        B = _pack_bits(u1.reshape(n_groups, 8))
        return np.stack([A, B], axis=1).ravel().tobytes()

    if mode.modulation == "8PSK" and rate == "5/6":
        A = _pack_bits(eb)
        u1g = u1.reshape(n_groups, 16)
        u2g = u2.reshape(n_groups, 16)
        # D=2 : premier symbole = NE4/NE3/X1, second = NE2/NE1/Y1.
        NE4 = u2g[:, 0::2]
        NE3 = u1g[:, 0::2]
        NE2 = u2g[:, 1::2]
        NE1 = u1g[:, 1::2]
        B = _pack_bits(np.stack([
            NE4[:, 0], NE3[:, 0], NE2[:, 0], NE1[:, 0],
            NE4[:, 1], NE3[:, 1], NE2[:, 1], NE1[:, 1],
        ], axis=1))
        D = _pack_bits(np.stack([
            NE4[:, 2], NE3[:, 2], NE2[:, 2], NE1[:, 2],
            NE4[:, 3], NE3[:, 3], NE2[:, 3], NE1[:, 3],
        ], axis=1))
        F = _pack_bits(np.stack([
            NE4[:, 4], NE3[:, 4], NE2[:, 4], NE1[:, 4],
            NE4[:, 5], NE3[:, 5], NE2[:, 5], NE1[:, 5],
        ], axis=1))
        G = _pack_bits(np.stack([
            NE4[:, 6], NE3[:, 6], NE2[:, 6], NE1[:, 6],
            NE4[:, 7], NE3[:, 7], NE2[:, 7], NE1[:, 7],
        ], axis=1))
        return np.stack([A, B, D, F, G], axis=1).ravel().tobytes()

    if mode.modulation == "8PSK" and rate == "8/9":
        A = _pack_bits(eb)
        u1g = u1.reshape(n_groups, 12)
        u2g = u2.reshape(n_groups, 12)
        # D=3 : (NE6,NE5) / (NE4,NE3) / (NE2,NE1).
        NE6 = u2g[:, 0::3]
        NE5 = u1g[:, 0::3]
        NE4 = u2g[:, 1::3]
        NE3 = u1g[:, 1::3]
        NE2 = u2g[:, 2::3]
        NE1 = u1g[:, 2::3]
        B = _pack_bits(np.stack([
            NE6[:, 0], NE5[:, 0], NE4[:, 0], NE3[:, 0],
            NE2[:, 0], NE1[:, 0], NE6[:, 1], NE5[:, 1],
        ], axis=1))
        D = _pack_bits(np.stack([
            NE4[:, 1], NE3[:, 1], NE2[:, 1], NE1[:, 1],
            NE4[:, 2], NE3[:, 2], NE2[:, 2], NE1[:, 2],
        ], axis=1))
        F = _pack_bits(np.stack([
            NE6[:, 2], NE5[:, 2], NE6[:, 3], NE5[:, 3],
            NE4[:, 3], NE3[:, 3], NE2[:, 3], NE1[:, 3],
        ], axis=1))
        return np.stack([A, B, D, F], axis=1).ravel().tobytes()

    if mode.modulation == "16QAM" and rate == "3/4":
        A = _pack_bits(eb)
        NE1 = u1.reshape(n_groups, 8)
        NE2 = u2.reshape(n_groups, 8)
        B = _pack_bits(np.stack([
            NE2[:, 0], NE1[:, 0], NE2[:, 1], NE1[:, 1],
            NE2[:, 2], NE1[:, 2], NE2[:, 3], NE1[:, 3],
        ], axis=1))
        D = _pack_bits(np.stack([
            NE2[:, 4], NE1[:, 4], NE2[:, 5], NE1[:, 5],
            NE2[:, 6], NE1[:, 6], NE2[:, 7], NE1[:, 7],
        ], axis=1))
        return np.stack([A, B, D], axis=1).ravel().tobytes()

    if mode.modulation == "16QAM" and rate == "7/8":
        # Les trois branches E3/E2/E1, entrelacées colonne par colonne,
        # restituent les octets A, F, H dans l'ordre naturel.
        A = _pack_bits(eb[:, 0:8])
        F = _pack_bits(eb[:, 8:16])
        H = _pack_bits(eb[:, 16:24])
        u1g = u1.reshape(n_groups, 16)
        u2g = u2.reshape(n_groups, 16)
        NE4 = u2g[:, 0::2]
        NE3 = u1g[:, 0::2]
        NE2 = u2g[:, 1::2]
        NE1 = u1g[:, 1::2]
        B = _pack_bits(np.stack([
            NE4[:, 0], NE3[:, 0], NE2[:, 0], NE1[:, 0],
            NE4[:, 1], NE3[:, 1], NE2[:, 1], NE1[:, 1],
        ], axis=1))
        D = _pack_bits(np.stack([
            NE4[:, 2], NE3[:, 2], NE2[:, 2], NE1[:, 2],
            NE4[:, 3], NE3[:, 3], NE2[:, 3], NE1[:, 3],
        ], axis=1))
        G = _pack_bits(np.stack([
            NE4[:, 4], NE3[:, 4], NE2[:, 4], NE1[:, 4],
            NE4[:, 5], NE3[:, 5], NE2[:, 5], NE1[:, 5],
        ], axis=1))
        L = _pack_bits(np.stack([
            NE4[:, 6], NE3[:, 6], NE2[:, 6], NE1[:, 6],
            NE4[:, 7], NE3[:, 7], NE2[:, 7], NE1[:, 7],
        ], axis=1))
        return np.stack([A, B, D, F, G, H, L], axis=1).ravel().tobytes()

    raise ValueError(f"Mode DVB-DSNG non implémenté : {mode}")


def _decode_candidate(
    symbols: np.ndarray,
    mode: _Mode,
    iq_inverted: bool,
    rotation_deg: float,
    group_offset: int,
    *,
    soft: bool,
) -> bytes:
    """Décode une hypothèse (mode, orientation, rotation, décalage) en octets."""
    aligned = np.conj(symbols) if iq_inverted else symbols
    if rotation_deg:
        aligned = aligned * np.exp(1j * np.deg2rad(rotation_deg))

    if mode.modulation == "8PSK":
        u1, u2, c1, c2 = _extract_8psk(aligned, mode, soft)
    else:
        u1, u2, c1, c2 = _extract_16qam(aligned, soft)

    if group_offset:
        u1 = u1[group_offset:]
        if u2 is not None:
            u2 = u2[group_offset:]
        c1 = c1[group_offset:]
        if c2 is not None:
            c2 = c2[group_offset:]

    gs = mode.group_symbols
    n_groups = int(c1.size) // gs
    if n_groups <= 0:
        return b""
    take = n_groups * gs
    u1 = u1[:take]
    if u2 is not None:
        u2 = u2[:take]
    c1 = c1[:take]
    if c2 is not None:
        c2 = c2[:take]

    if mode.coded_bits_per_symbol == 2:
        if c2 is None:
            return b""
        if soft:
            coded = np.empty(2 * take, dtype=np.float32)
            coded[0::2] = c1
            coded[1::2] = c2
        else:
            coded = np.empty(2 * take, dtype=np.uint8)
            coded[0::2] = (c1 < 0.0).astype(np.uint8)
            coded[1::2] = (c2 < 0.0).astype(np.uint8)
    else:
        coded = c1 if soft else (c1 < 0.0).astype(np.uint8)

    depunctured, mask = dvbs._depuncture(coded, mode.inner_rate)
    if soft:
        v_bits = dvbs.viterbi_soft(depunctured, mask)
    else:
        v_bits = dvbs.viterbi_erasure(depunctured, mask)
    e_total = n_groups * mode.e_bits_per_group
    if v_bits.size < e_total:
        return b""
    eb = v_bits[:e_total].reshape(n_groups, mode.e_bits_per_group).astype(np.uint8)
    return _build_bytes(mode, eb, u1, u2, n_groups)


# ---------------------------------------------------------------------------
# Validation complète (RS + MPEG-TS)
# ---------------------------------------------------------------------------

def _rs_decode_with_count(data: bytes) -> Tuple[bytes, int, int]:
    """Décode RS(204,188) paquet par paquet et compte les succès."""
    decoded = bytearray()
    ok_count = 0
    total = 0
    step = dvbs.RS_PACKET_SIZE
    ts_size = dvbs.TS_PACKET_SIZE
    for index in range(0, len(data) - step + 1, step):
        packet = data[index:index + step]
        total += 1
        try:
            decoded.extend(dvbs.rs_codec.decode(packet)[0])
            ok_count += 1
        except Exception:
            decoded.extend(packet[:ts_size])
    return bytes(decoded), ok_count, total


def _full_decode(
    symbols: np.ndarray,
    mode: _Mode,
    iq_inverted: bool,
    rotation_deg: float,
    group_offset: int,
) -> Optional[Dict[str, Any]]:
    """Décode toute la porteuse et valide la chaîne RS/MPEG-TS."""
    if int(symbols.size) < int(mode.group_symbols) * 20:
        return None
    buf = _decode_candidate(
        symbols, mode, iq_inverted, rotation_deg, group_offset, soft=True
    )
    if len(buf) < dvbs.RS_PACKET_SIZE * dvbs.MIN_CONSECUTIVE:
        return None
    n_sync, run, offset = dvbs._sync_pattern_score(buf, SCREEN_SYNC_PACKETS)
    if n_sync < dvbs.MIN_CONSECUTIVE:
        return None
    deint = dvbs.convolutional_deinterleave(buf[offset:], flush=True)
    rs_out, ok_count, total_rs = _rs_decode_with_count(deint)
    if ok_count < MIN_RS_PACKETS:
        return None
    start, chain, total_sync = dvbs.find_best_offset(rs_out)
    if chain < dvbs.MIN_CONSECUTIVE:
        return None
    ts_bytes = dvbs.extract_ts({
        "decoded": rs_out,
        "start": start,
        "score": chain,
    })
    if not ts_bytes:
        return None
    return {
        "ts_bytes": ts_bytes,
        "score": int(chain),
        "total_sync": int(total_sync),
        "rs_packets_ok": int(ok_count),
        "rs_packets_total": int(total_rs),
        "prefix_sync": int(n_sync),
        "prefix_run": int(run),
    }


# ---------------------------------------------------------------------------
# Recherche des hypothèses
# ---------------------------------------------------------------------------

def _screen(
    prefix: np.ndarray,
    mode: _Mode,
    iq_inverted: bool,
    rotation_deg: float,
    group_offset: int,
) -> Tuple[int, int]:
    """Préfiltrage rapide sur un préfixe de symboles (décisions dures)."""
    buf = _decode_candidate(
        prefix, mode, iq_inverted, rotation_deg, group_offset, soft=False
    )
    min_bytes = dvbs.RS_PACKET_SIZE * 4
    if len(buf) < min_bytes:
        return 0, 0
    n_sync, run, _offset = dvbs._sync_pattern_score(
        buf, SCREEN_SYNC_PACKETS
    )
    return int(run), int(n_sync)


def _candidate_hypotheses(mode: _Mode) -> List[Tuple[bool, float, int]]:
    """Liste (orientation, rotation, décalage de groupe) pour un mode."""
    if mode.modulation == "8PSK":
        rotations = [22.5 + 45.0 * k for k in range(8)]
    else:
        rotations = [90.0 * k for k in range(4)]
    return [
        (inverted, rotation, offset)
        for inverted in (False, True)
        for rotation in rotations
        for offset in range(mode.group_symbols)
    ]


def _detect_qpsk_legacy(
    symbols: np.ndarray,
    verbose: bool = False,
    screening: bool = True,
) -> DSNGHResult:
    """Délègue la détection QPSK DVB-DSNG au détecteur DVB-S."""
    legacy = dvbs.detect_symbols(
        symbols, verbose=verbose, screening=screening
    )
    if not legacy.is_dvbs:
        return DSNGHResult(False)
    return DSNGHResult(
        is_dsngh=True,
        modulation="QPSK",
        code_rate=legacy.code_rate,
        ts_bytes=legacy.ts_bytes,
        rotation_deg=(
            float(legacy.phase) if legacy.phase is not None else None
        ),
        iq_inverted=legacy.iq_inverted,
        group_offset=None,
        score=int(legacy.score),
        total_sync=int(legacy.total_sync),
        rs_packets_ok=0,
    )


def detect_symbols(
    symbols: np.ndarray,
    modulation: Optional[str] = None,
    verbose: bool = False,
    screening: bool = True,
) -> DSNGHResult:
    """Détecte et identifie un mode DVB-DSNG dans un flux de symboles IQ.

    ``modulation`` peut valoir ``QPSK``, ``8PSK`` ou ``16QAM`` pour limiter
    la recherche.  Pour ``QPSK``, le DVB-DSNG est identique au DVB-S et la
    détection est déléguée à :mod:`detecteur_dvbs`.
    """
    symbols = np.asarray(symbols, dtype=np.complex128).ravel()
    requested = None if modulation is None else str(modulation).upper().replace("-", "")

    if requested == "QPSK":
        return _detect_qpsk_legacy(symbols, verbose=verbose, screening=screening)

    modes: List[_Mode]
    if requested in ("8PSK", "16QAM"):
        modes = list(_MODES_BY_MODULATION[requested])
    elif requested is None:
        modes = list(_MODES)
    else:
        return DSNGHResult(False)

    if symbols.size < 4096:
        return DSNGHResult(False)

    def _collect_candidates(
        prefix: np.ndarray,
        hypotheses: List[Tuple[_Mode, bool, float, int]],
        report_verbose: bool,
    ) -> List[Tuple[int, int, _Mode, bool, float, int]]:
        found: List[Tuple[int, int, _Mode, bool, float, int]] = []
        for mode, inverted, rotation, offset in hypotheses:
            run, n_sync = _screen(
                prefix, mode, inverted, rotation, offset
            )
            if run > 0 or n_sync >= 2:
                found.append(
                    (run, n_sync, mode, inverted, rotation, offset)
                )
                if report_verbose and (run >= 10 or n_sync >= 15):
                    print(
                        f"  [DSNGH] {mode.modulation} {mode.code_rate} "
                        f"inv={inverted} rot={rotation:g}° "
                        f"offset={offset} : préfiltrage "
                        f"run={run}, sync={n_sync}"
                    )
        return found

    all_hypotheses = [
        (mode, inverted, rotation, offset)
        for mode in modes
        for inverted, rotation, offset in _candidate_hypotheses(mode)
    ]

    if screening:
        short_len = min(int(symbols.size), SCREEN_SHORT_SYMBOLS)
        short_prefix = symbols[:short_len]
        short_candidates = _collect_candidates(
            short_prefix, all_hypotheses, verbose
        )
        short_candidates.sort(
            key=lambda item: (item[0], item[1]), reverse=True
        )
        if not short_candidates:
            return DSNGHResult(False)
        if short_len < int(symbols.size):
            full_len = min(int(symbols.size), SCREEN_SYMBOLS)
            full_prefix = symbols[:full_len]
            top_hypotheses = [
                (mode, inverted, rotation, offset)
                for _run, _n_sync, mode, inverted, rotation, offset
                in short_candidates[:SCREEN_SHORT_TOP_K]
            ]
            candidates = _collect_candidates(
                full_prefix, top_hypotheses, verbose
            )
        else:
            candidates = short_candidates
    else:
        prefix = symbols
        candidates = _collect_candidates(prefix, all_hypotheses, verbose)

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not candidates:
        return DSNGHResult(False)

    # Essaye les meilleures hypothèses ; la première validation complète
    # (RS + chaîne TS) l'emporte.  Les alias de rotation du même mode
    # peuvent décoder des segments différents du même flux.
    for _run, _n_sync, mode, inverted, rotation, offset in candidates[:MAX_FULL_CANDIDATES]:
        decoded = _full_decode(
            symbols, mode, inverted, rotation, offset
        )
        if decoded is None:
            continue
        if verbose:
            print(
                f"  [DSNGH] {mode.modulation} {mode.code_rate} "
                f"inv={inverted} rot={rotation:g}° offset={offset} : "
                f"RS={decoded['rs_packets_ok']}/{decoded['rs_packets_total']}, "
                f"sync={decoded['score']}, TS={len(decoded['ts_bytes']) // 188} paquets"
            )
        return DSNGHResult(
            is_dsngh=True,
            modulation=mode.modulation,
            code_rate=mode.code_rate,
            ts_bytes=decoded["ts_bytes"],
            rotation_deg=float(rotation),
            iq_inverted=bool(inverted),
            group_offset=int(offset),
            score=int(decoded["score"]),
            total_sync=int(decoded["total_sync"]),
            rs_packets_ok=int(decoded["rs_packets_ok"]),
        )
    if requested is None:
        # Recherche complète : le QPSK DVB-DSNG est identique au DVB-S.
        return _detect_qpsk_legacy(symbols, verbose=verbose, screening=screening)
    return DSNGHResult(False)


def detect(
    filename: str,
    modulation: Optional[str] = None,
    verbose: bool = True,
    screening: bool = True,
) -> DSNGHResult:
    """Détection DVB-DSNG depuis un fichier de symboles IQ complex64."""
    symbols = dvbs.read_iq(filename)
    return detect_symbols(
        symbols, modulation=modulation, verbose=verbose, screening=screening
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python detecteur_dsngh.py <fichier_symboles.iq> "
            "[QPSK|8PSK|16QAM]"
        )
        raise SystemExit(1)
    mod_arg = sys.argv[2] if len(sys.argv) > 2 else None
    result = detect(sys.argv[1], modulation=mod_arg, verbose=True)
    print(
        f"DVB-DSNG : {'oui' if result.is_dsngh else 'non'} ; "
        f"modulation={result.modulation} ; rendement={result.code_rate} ; "
        f"orientation_inversee={result.iq_inverted} ; "
        f"rotation={result.rotation_deg} ; offset={result.group_offset} ; "
        f"score={result.score} ; paquets_RS={result.rs_packets_ok}"
    )
    if result.ts_bytes:
        print(f"TS décodé : {len(result.ts_bytes)} octets "
              f"({len(result.ts_bytes) // 188} paquets)")
