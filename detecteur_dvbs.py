"""
Détecteur DVB-S pour signaux IQ déjà synchronisés et filtrés SRRC.

Hypothèses d'entrée :
    - fichier de symboles IQ float32 entrelacés (I, Q) ;
    - un symbole complexe par échantillon, échantillonné à l'instant de
      décision (filtrage SRRC et synchronisation de rythme déjà réalisés) ;
    - pas de rotation de porteuse résiduelle au-delà d'un multiple de 90°.

L'orientation I/Q peut être directe ou inversée (permutation I/Q, inversion
de spectre ou convention opposée du modem) : les deux orientations sont
testées, en plus des 4 rotations de phase.

Stratégie rapide :
    1. préfiltrage : les 2 orientations I/Q x 4 phases x 8 décalages x
       5 rendements de codage sont notés sur un court préfixe (Viterbi
       seul). Les sync bytes sont en effet
       visibles tous les 204 octets dès la sortie du Viterbi : la branche 0 de
       l'entrelaceur a un délai nul et la parité RS est ajoutée après le
       message, donc le premier octet de chaque paquet RS est le sync
       (0x47/0xB8). Ni désentrelacement ni RS ne sont nécessaires à ce stade ;
    2. seules les meilleures hypothèses subissent la chaîne complète
       (Viterbi + désentrelacement + RS) ;
    3. repli automatique sur le balayage complet si le préfiltrage est
       ambigu (signal trop court ou SNR très dégradé).

Rendements DVB-S : 1/2, 2/3, 3/4, 5/6, 6/7 et 7/8. Le 6/7 est l'extension
DVB-S/DSNG définie par le motif de poinçonnage X=100101, Y=111010
(ITU-R BO.1516, tableau 7b). Le flux reçu est dépoinçonné avant le Viterbi ;
les positions supprimées à l'émission sont marquées comme effacements (le
Viterbi les ignore).

Viterbi : implémentation Numba à décision souple (soft decision) qui calcule
les métriques de branche à la volée (pas de tableau (n_symbols, 64, 2, 2)).
La version dure est conservée pour la comparaison avec `commpy`. Les deux
produisent des bits identiques à entrée dure ; la version souple exploite
l'amplitude des symboles QPSK et améliore la sensibilité.

Après décodage complet, on cherche la plus longue chaîne de sync bytes
0x47/0xB8 espacés de 188 octets. Le seuil de décision est de 5 paquets
consécutifs. L'extraction démarre sur le premier 0xB8 de la chaîne (début
d'un groupe de 8 paquets) afin d'aligner le désembrouillage PRBS.

`detect_symbols()` et `detect()` renvoient un `DetectionResult` avec :
    - `is_dvbs`   : flag de détection DVB-S ;
    - `code_rate` : rendement de codage détecté (None si non DVB-S) ;
    - `ts_bytes`  : trames MPEG-TS décodées en octets (None si non DVB-S).
"""

import sys
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
from reedsolo import RSCodec
from commpy import Trellis, viterbi_decode

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # repli : Viterbi via commpy
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(func):
            return func

        return decorator

TS_PACKET_SIZE = 188
RS_PACKET_SIZE = 204
SYNC_BYTE = 0x47
INVERTED_SYNC = 0xB8
SYNC_BYTES = (SYNC_BYTE, INVERTED_SYNC)
INTERLEAVER_DEPTH = 12
INTERLEAVER_M = 17
DEINT_DELAY = INTERLEAVER_DEPTH * (INTERLEAVER_DEPTH - 1) * INTERLEAVER_M
PRBS_INIT = 0b100101010000000
MIN_CONSECUTIVE = 5

# Rendements du code convolutif poinçonné DVB-S (EN 300 421), complétés par
# le 6/7 DVB-S/DSNG (X=100101, Y=111010 ; ITU-R BO.1516 tableau 7b).
PUNCTURE_PATTERNS = {
    "1/2": ([1], [1]),
    "2/3": ([1, 0], [1, 1]),
    "3/4": ([1, 0, 1], [1, 1, 0]),
    "5/6": ([1, 0, 1, 0, 1], [1, 1, 0, 1, 0]),
    "6/7": ([1, 0, 0, 1, 0, 1], [1, 1, 1, 0, 1, 0]),
    "7/8": ([1, 0, 0, 0, 1, 0, 1], [1, 1, 1, 1, 0, 1, 0]),
}
CODE_RATES = tuple(PUNCTURE_PATTERNS)

# Rendements QPSK de la norme DVB-S de base (EN 300 421) et rendements QPSK
# spécifiques à l'extension DVB-DSNG / DVB-S/DSNG (ici 6/7).
DVB_S_QPSK_RATES = ("1/2", "2/3", "3/4", "5/6", "7/8")
DVB_DSNG_QPSK_RATES = tuple(
    rate for rate in CODE_RATES if rate not in DVB_S_QPSK_RATES
)


def qpsk_standard_for_rate(code_rate: Optional[str]) -> str:
    """Norme DVB d'un rendement QPSK détecté.

    Les cinq rendements historiques de l'EN 300 421 restent ``DVB-S`` ; les
    rendements ajoutés par l'extension DVB-DSNG / DVB-S/DSNG (6/7) sont
    identifiés comme ``DVB-DSNG``.
    """
    if code_rate in DVB_DSNG_QPSK_RATES:
        return "DVB-DSNG"
    return "DVB-S"


# Préfiltrage : 6 paquets RS. Le préfixe est dimensionné pour le rendement
# 1/2 (le plus redondant), donc il suffit aussi aux rendements supérieurs.
PREFIX_PACKETS = 6
PREFIX_SYMBOLS = PREFIX_PACKETS * RS_PACKET_SIZE * 8 + 16
SCREEN_TOP_K = 3          # hypothèses envoyées à la chaîne complète
# Un préfiltrage n'est jugé « confiant » (et ne déclenche le balayage complet
# de sécurité) que si plusieurs sync bytes forment une chaîne consécutive.
# Avec 6 paquets et 384 hypothèses, un seuil de 3 sync isolés produit trop de
# faux positifs sur les signaux non DVB et déclenche un coûteux balayage
# complet de toute la porteuse.
SCREEN_MIN_SYNC = 4
SCREEN_MIN_RUN = 4
EARLY_EXIT_CHAIN = 12     # au-delà, inutile tester les autres candidats
# Le balayage complet de sécurité est plafonné à ce nombre de symboles par
# hypothèse ; une détection sur ce préfixe est ensuite revalidée sur la
# totalité du flux pour restituer un TS complet.
FULL_SCAN_MAX_SYMBOLS = 65536

PHASES = (0, 90, 180, 270)
# False : constellation directe ; True : symboles conjugués (I/Q permutés,
# ce qui couvre aussi une inversion de spectre ou une convention de mapping
# opposée entre le modem et le démodulateur).
ORIENTATIONS = (False, True)
ALL_HYPOTHESES = [
    (phase, shift, rate, iq_inverted)
    for iq_inverted in ORIENTATIONS
    for phase in PHASES
    for shift in range(8)
    for rate in CODE_RATES
]


class DetectionResult(NamedTuple):
    """
    Résultat global de la détection.

    Champs principaux :
        is_dvbs   : True si un flux MPEG-TS DVB-S a été détecté ;
        code_rate : rendement de codage détecté ("1/2", "2/3", "3/4", "5/6",
                    "6/7" ou "7/8") ou None ;
        ts_bytes  : trames MPEG-TS décodées (octets, paquets de 188) ou None.

    Champs de diagnostic (facultatifs) :
        phase, bit_shift, score, start, total_sync, iq_inverted.
    """
    is_dvbs: bool
    code_rate: Optional[str]
    ts_bytes: Optional[bytes]
    phase: Optional[int] = None
    bit_shift: Optional[int] = None
    score: int = 0
    start: Optional[int] = None
    total_sync: int = 0
    iq_inverted: Optional[bool] = None

trellis = Trellis(constraint_length=7, generators=(0o171, 0o133))
rs_codec = RSCodec(16, nsize=204, fcr=0, prim=0x11d, generator=2, c_exp=8)
_NEXT_STATE = np.ascontiguousarray(trellis.next_state, dtype=np.int64)
_OUTPUT_BITS = np.ascontiguousarray(trellis.output_bits, dtype=np.int64)


@njit(cache=True)
def _viterbi_hard_masked(next_state, output_bits, bits, mask):
    """
    Viterbi à décision dure avec effacements (dépoinçonnage).

    `mask[i] == 0` marque un bit non transmis (position poinçonnée) : il est
    ignoré dans la métrique de branche au lieu d'être considéré comme fiable.
    Avec un masque entièrement à 1, le résultat est bit-à-bit identique à
    `commpy.viterbi_decode(..., mode='hard', terminated=False)` : même métrique
    de Hamming, même état final (argmin sur les 64 états) et même règle
    d'égalité.
    """
    n_states = next_state.shape[0]
    n_symbols = bits.size // 2
    inf = 1.0e18

    path_metric = np.full(n_states, inf)
    path_metric[0] = 0.0
    new_metric = np.full(n_states, inf)
    predecessor = np.empty((n_symbols, n_states), np.int16)
    input_bit = np.empty((n_symbols, n_states), np.int8)

    for t in range(n_symbols):
        b0 = bits[2 * t]
        b1 = bits[2 * t + 1]
        m0 = mask[2 * t]
        m1 = mask[2 * t + 1]
        for s in range(n_states):
            new_metric[s] = inf
        for s in range(n_states):
            pm = path_metric[s]
            if pm >= inf:
                continue
            for b in range(2):
                ns = next_state[s, b]
                dist = 0
                if m0 != 0 and output_bits[s, b, 0] != b0:
                    dist += 1
                if m1 != 0 and output_bits[s, b, 1] != b1:
                    dist += 1
                cand = pm + dist
                if cand < new_metric[ns]:
                    new_metric[ns] = cand
                    predecessor[t, ns] = s
                    input_bit[t, ns] = b
        tmp = path_metric
        path_metric = new_metric
        new_metric = tmp

    state = 0
    best = path_metric[0]
    for s in range(1, n_states):
        if path_metric[s] < best:
            best = path_metric[s]
            state = s

    out = np.empty(n_symbols, np.int8)
    for t in range(n_symbols - 1, -1, -1):
        out[t] = input_bit[t, state]
        state = predecessor[t, state]
    return out


def viterbi_erasure(bits, mask):
    """Viterbi dur avec masque d'effacement (Numba si disponible)."""
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    return _viterbi_hard_masked(_NEXT_STATE, _OUTPUT_BITS, bits, mask)


def viterbi_hard(bits):
    """Viterbi dur sans effacement : Numba si disponible, sinon commpy."""
    if NUMBA_AVAILABLE:
        bits = np.ascontiguousarray(bits, dtype=np.uint8)
        return _viterbi_hard_masked(
            _NEXT_STATE, _OUTPUT_BITS, bits, np.ones_like(bits)
        )
    return viterbi_decode(trellis, bits, mode="hard", terminated=False)


@njit(cache=True)
def _viterbi_soft_numba(next_state, output_bits, soft_bits, mask):
    """
    Viterbi à décision souple (soft decision) avec effacements.

    `soft_bits` contient une valeur souple par bit : positive pour un bit 0,
    négative pour un bit 1 (avec la convention QPSK : Q -> bit 0, I -> bit 1).
    Le logarithme de vraisemblance n'est pas nécessaire : minimiser
    `-soft * symbole_attendu` équivaut à la distance euclidienne au point de
    constellation, à une constante près indépendante de la branche.

    `mask == 0` marque une position poinçonnée (effacement), ignorée dans la
    métrique.
    """
    n_states = next_state.shape[0]
    n_symbols = soft_bits.size // 2
    inf = 1.0e30

    path_metric = np.full(n_states, inf)
    path_metric[0] = 0.0
    new_metric = np.full(n_states, inf)
    predecessor = np.empty((n_symbols, n_states), np.int16)
    input_bit = np.empty((n_symbols, n_states), np.int8)

    for t in range(n_symbols):
        s0 = soft_bits[2 * t]
        s1 = soft_bits[2 * t + 1]
        m0 = mask[2 * t]
        m1 = mask[2 * t + 1]
        for s in range(n_states):
            new_metric[s] = inf
        for s in range(n_states):
            pm = path_metric[s]
            if pm >= inf:
                continue
            for b in range(2):
                ns = next_state[s, b]
                dist = 0.0
                if m0 != 0:
                    # Bit attendu 0 -> +1, bit attendu 1 -> -1.
                    dist -= s0 * (1 - 2 * output_bits[s, b, 0])
                if m1 != 0:
                    dist -= s1 * (1 - 2 * output_bits[s, b, 1])
                cand = pm + dist
                if cand < new_metric[ns]:
                    new_metric[ns] = cand
                    predecessor[t, ns] = s
                    input_bit[t, ns] = b
        tmp = path_metric
        path_metric = new_metric
        new_metric = tmp

    state = 0
    best = path_metric[0]
    for s in range(1, n_states):
        if path_metric[s] < best:
            best = path_metric[s]
            state = s

    out = np.empty(n_symbols, np.int8)
    for t in range(n_symbols - 1, -1, -1):
        out[t] = input_bit[t, state]
        state = predecessor[t, state]
    return out


def viterbi_soft(soft_bits, mask):
    """Viterbi souple avec masque d'effacement (Numba si disponible)."""
    soft_bits = np.ascontiguousarray(soft_bits, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    return _viterbi_soft_numba(_NEXT_STATE, _OUTPUT_BITS, soft_bits, mask)


def read_iq(filename):
    raw = np.fromfile(filename, dtype='<f4')
    return raw[0::2] + 1j * raw[1::2]


def qpsk_demodulate(symbols, phase_deg, iq_inverted=False):
    """Démodulation QPSK avec rotation inverse de phase_deg.

    ``iq_inverted`` conjugue les symboles avant rotation : cela permute I/Q
    et couvre une inversion de spectre ou une convention de mapping opposée.
    """
    if iq_inverted:
        symbols = np.conj(symbols)
    theta = np.deg2rad(-phase_deg)
    symbols_rot = symbols * np.exp(1j * theta)
    r = symbols_rot.real
    i = symbols_rot.imag
    bits = np.empty(2 * len(symbols_rot), dtype=np.uint8)
    # Mapping Gray DVB-S : 00->(+,+), 01->(-,+), 11->(-,-), 10->(+,-).
    # Le premier bit de la paire se déduit donc du signe de Q, le second de I.
    bits[0::2] = (i < 0).astype(np.uint8)
    bits[1::2] = (r < 0).astype(np.uint8)
    return bits


def qpsk_soft_demodulate(symbols, phase_deg, iq_inverted=False):
    """
    Démodulation QPSK souple.

    Retourne une valeur souple par bit, dans le même ordre que
    `qpsk_demodulate` : Q pour le premier bit de la paire (bit 0), I pour le
    second (bit 1). Le signe porte la décision dure (positif -> 0, négatif ->
    1) et l'amplitude la confiance.  ``iq_inverted`` conjugue les symboles
    avant rotation (permutation I/Q / inversion de spectre).
    """
    if iq_inverted:
        symbols = np.conj(symbols)
    theta = np.deg2rad(-phase_deg)
    symbols_rot = symbols * np.exp(1j * theta)
    soft = np.empty(2 * len(symbols_rot), dtype=np.float32)
    soft[0::2] = symbols_rot.imag
    soft[1::2] = symbols_rot.real
    return soft


def _depuncture(values, code_rate):
    """
    Réinsère des effacements dans un flux quelconque (bits ou valeurs
    souples) pour reconstruire le flux à rendement 1/2.

    Retourne `(valeurs_dépoinçonnées, masque)`, où `masque == 1` indique une
    position réellement reçue. La valeur placée aux positions poinçonnées est
    neutre (0) et sera ignorée grâce au masque.
    """
    if code_rate not in PUNCTURE_PATTERNS:
        raise ValueError(f"rendement inconnu : {code_rate}")

    values = np.asarray(values)
    if code_rate == "1/2":
        arr = np.ascontiguousarray(values)
        return arr, np.ones(arr.shape, dtype=np.uint8)

    x_pattern, y_pattern = PUNCTURE_PATTERNS[code_rate]
    period = len(x_pattern)

    # Positions conservées dans un bloc de `period` paires (2*period bits).
    slots = []
    for k in range(period):
        if x_pattern[k]:
            slots.append(2 * k)
        if y_pattern[k]:
            slots.append(2 * k + 1)
    slots = np.asarray(slots, dtype=np.int64)
    n_keep = len(slots)

    n_blocks = len(values) // n_keep
    if n_blocks == 0:
        empty = np.zeros(0, dtype=values.dtype)
        return empty, np.zeros(0, dtype=np.uint8)

    received = np.ascontiguousarray(values[:n_blocks * n_keep])
    n_out = n_blocks * 2 * period
    out = np.zeros(n_out, dtype=values.dtype)
    mask = np.zeros(n_out, dtype=np.uint8)
    positions = (
        np.arange(n_blocks, dtype=np.int64)[:, None] * (2 * period)
        + slots[None, :]
    ).ravel()
    out[positions] = received
    mask[positions] = 1
    return out, mask


def depuncture(bits, code_rate):
    """Version binaire de `_depuncture` (conservée pour les tests)."""
    out, mask = _depuncture(np.asarray(bits, dtype=np.uint8), code_rate)
    return out, mask


def convolutional_deinterleave(data: bytes, flush: bool = True) -> bytes:
    """
    Désentrelacement convolutif : inverse l'ordre des délais des branches.

    `flush=True` ajoute DEINT_DELAY octets nuls en entrée pour vider les FIFO
    et récupérer les derniers paquets du flux (la queue est sinon perdue).
    """
    if flush:
        data = data + bytes(DEINT_DELAY)
    num_bytes = len(data)
    output = bytearray(num_bytes)
    fifos = [bytearray() for _ in range(INTERLEAVER_DEPTH)]
    branch_delays = [(INTERLEAVER_DEPTH - 1 - j) * INTERLEAVER_M for j in range(INTERLEAVER_DEPTH)]
    for idx in range(num_bytes):
        branch = idx % INTERLEAVER_DEPTH
        fifos[branch].append(data[idx])
        if len(fifos[branch]) > branch_delays[branch]:
            output[idx] = fifos[branch].pop(0)
        else:
            output[idx] = 0
    return bytes(output)


def rs_decode(data: bytes) -> bytes:
    """Décodage RS(204,188) paquet par paquet."""
    decoded = bytearray()
    for i in range(0, len(data) - RS_PACKET_SIZE + 1, RS_PACKET_SIZE):
        packet = data[i:i+RS_PACKET_SIZE]
        try:
            decoded.extend(rs_codec.decode(packet)[0])
        except Exception:
            decoded.extend(packet[:TS_PACKET_SIZE])
    return bytes(decoded)


def _prbs_advance_byte(state: int) -> int:
    """Avance le PRBS DVB-S de 8 bits sans produire de masque.

    Utilisé pour traverser l'octet de synchronisation des paquets 2 à 8
    d'un groupe : le sync byte n'est pas brouillé, mais l'horloge PRBS
    continue de défiler (EN 300 421).
    """
    for _ in range(8):
        fb = (state ^ (state >> 1)) & 1
        state = ((state >> 1) | (fb << 14)) & 0x7FFF
    return state


def _prbs_byte(state: int) -> tuple[int, int]:
    """Génère un octet de masque PRBS DVB-S et l'état suivant.

    Polynôme 1 + X^14 + X^15 (rétroaction bits 0 et 1 dans le registre
    décalé vers la droite), initialisation 100101010000000.
    """
    mask = 0
    for bit in range(7, -1, -1):
        fb = (state ^ (state >> 1)) & 1
        state = ((state >> 1) | (fb << 14)) & 0x7FFF
        mask |= fb << bit
    return mask, state


def dvbs_descramble(data: bytes) -> bytes:
    """
    Désembrouillage DVB-S (Energy Dispersal) + restitution 0xB8 -> 0x47.

    Suppose que `data` est aligné sur le début d'un groupe de 8 paquets TS
    (premier paquet avec sync inversé 0xB8).  Le PRBS est réinitialisé au
    début de chaque groupe ; l'octet de synchronisation du premier paquet
    n'est ni brouillé ni cadencé, celui des paquets suivants n'est pas
    brouillé mais l'horloge PRBS continue de défiler.
    """
    TS = TS_PACKET_SIZE
    out = bytearray(data)
    state = PRBS_INIT
    n_packets = len(out) // TS
    for pkt_index in range(n_packets):
        pkt_start = pkt_index * TS
        if pkt_index % 8 == 0:
            state = PRBS_INIT
            if out[pkt_start] == INVERTED_SYNC:
                out[pkt_start] = SYNC_BYTE
        else:
            state = _prbs_advance_byte(state)
        for j in range(1, TS):
            idx = pkt_start + j
            if idx >= len(out):
                break
            mask, state = _prbs_byte(state)
            out[idx] ^= mask
    return bytes(out)


def find_best_offset(decoded_bytes: bytes):
    """
    Cherche la plus longue chaîne de sync bytes espacés de 188 octets.

    Retourne (start, chaîne_max, total_sync), où `start` est l'index absolu
    du premier sync de la meilleure chaîne (et non un simple offset modulo
    188), afin que l'extraction puisse démarrer exactement sur le bon paquet.
    """
    best_start = None
    best_consecutive = 0
    best_total = 0
    for offset in range(TS_PACKET_SIZE):
        consecutive = 0
        run_start = None
        total = 0
        pos = offset
        while pos + TS_PACKET_SIZE <= len(decoded_bytes):
            if decoded_bytes[pos] in SYNC_BYTES:
                if consecutive == 0:
                    run_start = pos
                total += 1
                consecutive += 1
                if (consecutive > best_consecutive
                        or (consecutive == best_consecutive and total > best_total)):
                    best_consecutive = consecutive
                    best_start = run_start
                    best_total = total
            else:
                consecutive = 0
                run_start = None
            pos += TS_PACKET_SIZE
    return best_start, best_consecutive, best_total


@njit(cache=True)
def _sync_pattern_score_numba(buf, n_packets):
    """Version Numba de ``_sync_pattern_score`` (même règle d'égalité)."""
    n = buf.size // RS_PACKET_SIZE
    if n_packets < n:
        n = n_packets
    if n <= 0:
        return 0, 0, 0

    best_n_sync = 0
    best_run = 0
    best_offset = 0
    for offset in range(RS_PACKET_SIZE):
        n_sync = 0
        for i in range(n):
            value = buf[offset + i * RS_PACKET_SIZE]
            if value == SYNC_BYTE or value == INVERTED_SYNC:
                n_sync += 1

        local_best_run = 0
        for group in range(8):
            run = 0
            for i in range(n):
                value = buf[offset + i * RS_PACKET_SIZE]
                if (i - group) % 8 == 0:
                    expected = INVERTED_SYNC
                else:
                    expected = SYNC_BYTE
                if value == expected:
                    run += 1
                    if run > local_best_run:
                        local_best_run = run
                else:
                    run = 0
        if (n_sync > best_n_sync
                or (n_sync == best_n_sync and local_best_run > best_run)):
            best_n_sync = n_sync
            best_run = local_best_run
            best_offset = offset
    return best_n_sync, best_run, best_offset


def _sync_pattern_score(buf: bytes, n_packets: int):
    """
    Cherche le meilleur alignement des sync bytes dans un flux d'octets.

    Contrairement à l'ancienne version, l'offset du premier paquet n'est pas
    supposé nul : le démodulateur peut livrer les symboles avec un décalage
    entier de symboles (donc d'octets).  On balaie les 204 offsets possibles.

    Retourne ``(n_sync, plus_longue_chaîne, offset)``.
    """
    n = min(len(buf) // RS_PACKET_SIZE, int(n_packets))
    if n <= 0:
        return 0, 0, 0

    if NUMBA_AVAILABLE:
        arr = np.frombuffer(buf, dtype=np.uint8)
        n_sync, run, offset = _sync_pattern_score_numba(arr, int(n_packets))
        return int(n_sync), int(run), int(offset)

    best = (0, 0, 0)
    for offset in range(RS_PACKET_SIZE):
        values = [
            buf[offset + i * RS_PACKET_SIZE]
            for i in range(n)
            if offset + i * RS_PACKET_SIZE < len(buf)
        ]
        if not values:
            continue
        n_sync = sum(1 for value in values if value in SYNC_BYTES)

        best_run = 0
        for group in range(8):
            run = 0
            for i, value in enumerate(values):
                expected = (
                    INVERTED_SYNC if (i - group) % 8 == 0 else SYNC_BYTE
                )
                if value == expected:
                    run += 1
                    if run > best_run:
                        best_run = run
                else:
                    run = 0
        if (n_sync, best_run) > (best[0], best[1]):
            best = (n_sync, best_run, offset)
    return best


@njit(cache=True)
def _best_output_alignment_numba(v_bits, n_packets):
    """Version Numba de ``_best_output_alignment`` (sans packbits complet)."""
    n_bits = v_bits.size
    best_n_sync = 0
    best_run = 0
    best_shift = 0
    best_offset = 0

    for out_shift in range(8):
        if n_bits <= out_shift:
            continue
        n_bytes = (n_bits - out_shift) // 8
        n = n_bytes // RS_PACKET_SIZE
        if n_packets < n:
            n = n_packets
        if n <= 0:
            continue
        values = np.empty(n, dtype=np.uint8)
        shift_best_n_sync = 0
        shift_best_run = 0
        shift_best_offset = 0
        for offset in range(RS_PACKET_SIZE):
            for i in range(n):
                pos = out_shift + (offset + i * RS_PACKET_SIZE) * 8
                value = 0
                for j in range(8):
                    if v_bits[pos + j] != 0:
                        value |= 1 << (7 - j)
                values[i] = value

            n_sync = 0
            for i in range(n):
                value = values[i]
                if value == SYNC_BYTE or value == INVERTED_SYNC:
                    n_sync += 1

            local_best_run = 0
            for group in range(8):
                run = 0
                for i in range(n):
                    if (i - group) % 8 == 0:
                        expected = INVERTED_SYNC
                    else:
                        expected = SYNC_BYTE
                    if values[i] == expected:
                        run += 1
                        if run > local_best_run:
                            local_best_run = run
                    else:
                        run = 0
            if (n_sync > shift_best_n_sync
                    or (n_sync == shift_best_n_sync
                        and local_best_run > shift_best_run)):
                shift_best_n_sync = n_sync
                shift_best_run = local_best_run
                shift_best_offset = offset
        if (shift_best_n_sync > best_n_sync
                or (shift_best_n_sync == best_n_sync
                    and shift_best_run > best_run)):
            best_n_sync = shift_best_n_sync
            best_run = shift_best_run
            best_shift = out_shift
            best_offset = shift_best_offset
    return best_n_sync, best_run, best_shift, best_offset


def _best_output_alignment(v_bits, n_packets: int = 20):
    """
    Cherche l'alignement des bits Viterbi et l'offset des sync bytes.

    Un décalage entier de symboles à l'entrée (synchronisation de rythme)
    décale le flux de bits décodé d'un nombre quelconque de bits.  On essaie
    donc les 8 phases de ``np.packbits`` avant de chercher les sync bytes.

    Retourne ``(n_sync, plus_longue_chaîne, décalage_bits, offset_octets)``.
    """
    v_bits = np.asarray(v_bits)
    if NUMBA_AVAILABLE:
        arr = np.ascontiguousarray(v_bits, dtype=np.uint8).ravel()
        n_sync, run, out_shift, offset = _best_output_alignment_numba(
            arr, int(n_packets)
        )
        return int(n_sync), int(run), int(out_shift), int(offset)

    best = (0, 0, 0, 0)
    for out_shift in range(8):
        bits = v_bits[out_shift:]
        n_bytes = len(bits) // 8
        if n_bytes <= 0:
            continue
        buf = np.packbits(bits[:n_bytes * 8]).tobytes()
        n_sync, run, offset = _sync_pattern_score(buf, n_packets)
        if (n_sync, run) > (best[0], best[1]):
            best = (n_sync, run, out_shift, offset)
    return best


def prefix_sync_scores(symbols):
    """
    Préfiltrage : note les 320 hypothèses sur un court préfixe.

    Hypothèses = 2 orientations I/Q x 4 phases x 8 décalages de bits x
    5 rendements de codage.  Retourne une liste triée décroissante de
    `(n_sync, chaîne, phase, décalage, rendement, iq_inverted)`.

    On ne désentrelace pas et on ne décode pas RS : le premier octet de
    chaque paquet RS est directement lisible dans la sortie du Viterbi.
    """
    n_symbols = min(len(symbols), PREFIX_SYMBOLS)
    # Deux paquets RS au rendement 1/2 : en dessous, balayage complet.
    if n_symbols < 2 * RS_PACKET_SIZE * 8:
        return []
    prefix = symbols[:n_symbols]

    scores = []
    for iq_inverted in ORIENTATIONS:
        for phase_deg in PHASES:
            soft_full = qpsk_soft_demodulate(
                prefix, phase_deg, iq_inverted=iq_inverted
            )
            for bit_shift in range(8):
                shifted = soft_full[bit_shift:]
                for code_rate in CODE_RATES:
                    soft, mask = _depuncture(shifted, code_rate)
                    n_bytes = len(soft) // 8
                    if n_bytes < 2 * RS_PACKET_SIZE:
                        continue
                    v_bits = viterbi_soft(
                        soft[:n_bytes * 8], mask[:n_bytes * 8]
                    )
                    n_sync, run, _out_shift, _offset = _best_output_alignment(
                        v_bits, PREFIX_PACKETS
                    )
                    scores.append(
                        (n_sync, run, phase_deg, bit_shift, code_rate,
                         iq_inverted)
                    )

    scores.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scores


def decode_chain(symbols, phase_deg, bit_shift, code_rate,
                 iq_inverted=False):
    """
    Chaîne de décodage complète pour une hypothèse
    (phase, décalage de bits, rendement de codage, orientation I/Q).

    La démodulation produit des valeurs souples ; le Viterbi en tire une
    décision dure, puis la chaîne désentrelace et décode RS.
    """
    soft_full = qpsk_soft_demodulate(
        symbols, phase_deg, iq_inverted=iq_inverted
    )
    shifted = soft_full[bit_shift:]
    soft, mask = _depuncture(shifted, code_rate)
    num_bytes = len(soft) // 8
    if num_bytes < RS_PACKET_SIZE * MIN_CONSECUTIVE:
        return None, None, 0, 0

    soft = soft[:num_bytes * 8]
    mask = mask[:num_bytes * 8]
    try:
        v_bits = viterbi_soft(soft, mask)
    except Exception:
        return None, None, 0, 0
    if v_bits is None or len(v_bits) < 100:
        return None, None, 0, 0

    # Le flux démodulé peut commencer sur un symbole quelconque : le flux de
    # bits décodé est alors décalé d'un nombre arbitraire de bits.  On
    # cherche l'alignement des bits ET l'offset des sync bytes avant de
    # désentrelacer, sinon la phase des 12 branches est fausse et le RS ne
    # peut pas décoder.
    _n_sync, _run, out_shift, offset = _best_output_alignment(
        v_bits, n_packets=20
    )
    bits = v_bits[out_shift:]
    v_bytes = np.packbits(bits[:len(bits) // 8 * 8]).tobytes()
    deint = convolutional_deinterleave(v_bytes[offset:], flush=True)
    rs_out = rs_decode(deint)
    start, chain, total = find_best_offset(rs_out)
    return rs_out, start, chain, total


def _chain_sync_balance(decoded, start, chain) -> int:
    """Différence (0x47 - 0xB8) sur les sync bytes de la chaîne TS.

    Dans un flux DVB-S energy-dispersed valide, un seul paquet sur huit a
    son sync inversé (0xB8) : la balance est donc franchement positive.
    Une rotation de 180° complémente tous les bits et transforme 7 sync
    bytes sur 8 en 0xB8 ; la balance devient négative, ce qui permet de
    distinguer les deux phases (toutes deux compatibles avec RS et avec la
    détection de sync bytes 0x47/0xB8).
    """
    if decoded is None or start is None or chain <= 0:
        return 0
    start = int(start)
    limit = min(
        int(chain), max(0, (len(decoded) - start) // TS_PACKET_SIZE)
    )
    if limit <= 0:
        return 0
    n_sync = 0
    for k in range(limit):
        if decoded[start + k * TS_PACKET_SIZE] == SYNC_BYTE:
            n_sync += 1
    return 2 * n_sync - limit


def _scan_candidates(symbols, candidates, verbose=False, max_symbols=None):
    """Décode une liste d'hypothèses et garde la meilleure."""
    best = {"score": 0, "phase": None, "bit_shift": None,
            "code_rate": None, "start": None, "total_sync": 0,
            "iq_inverted": False, "decoded": None,
            "sync_balance": 0}
    best_key = None

    scan_symbols = symbols
    capped = False
    if max_symbols is not None and len(symbols) > int(max_symbols):
        scan_symbols = symbols[:int(max_symbols)]
        capped = True

    total = len(candidates)
    for count, (
        phase_deg, bit_shift, code_rate, iq_inverted
    ) in enumerate(candidates, 1):
        rs_out, start, chain, total_sync = decode_chain(
            scan_symbols, phase_deg, bit_shift, code_rate,
            iq_inverted=iq_inverted,
        )
        if rs_out is None:
            continue
        sync_balance = _chain_sync_balance(rs_out, start, chain)
        valid_phase = sync_balance >= 0
        key = (
            1 if valid_phase else 0,
            int(chain),
            int(sync_balance),
            int(total_sync),
        )
        if (chain > 0 or total_sync > 0) and (
            best_key is None or key > best_key
        ):
            best_key = key
            best.update({
                "score": chain, "phase": phase_deg,
                "bit_shift": bit_shift, "code_rate": code_rate,
                "start": start, "total_sync": total_sync,
                "iq_inverted": bool(iq_inverted),
                "decoded": rs_out,
                "sync_balance": sync_balance,
            })
            if verbose:
                print(f"  [{count}/{total}] nouveau meilleur : "
                      f"phase={phase_deg}°, bit_shift={bit_shift}, "
                      f"rendement={code_rate}, "
                      f"iq_inverted={iq_inverted}, "
                      f"start={start}, chain={chain}, "
                      f"balance={sync_balance}")
        if valid_phase and chain >= EARLY_EXIT_CHAIN:
            break

    # Le balayage de sécurité peut être plafonné : si une hypothèse a été
    # trouvée sur le préfixe, on la rejoue sur tout le flux pour extraire la
    # totalité des paquets TS.
    if capped and best["decoded"] is not None:
        rs_out, start, chain, total_sync = decode_chain(
            symbols, best["phase"], best["bit_shift"],
            best["code_rate"], iq_inverted=best["iq_inverted"],
        )
        if rs_out is not None:
            best.update({
                "score": chain, "start": start, "total_sync": total_sync,
                "decoded": rs_out,
            })
    return best


def _detect_best(symbols, verbose=True, screening=True):
    """Détection détaillée : retourne le meilleur candidat (dict interne)."""
    if verbose:
        print(f"  {len(symbols)} symboles IQ")

    scores = prefix_sync_scores(symbols) if screening else []
    confident = (
        bool(scores)
        and scores[0][0] >= SCREEN_MIN_SYNC
        and scores[0][1] >= SCREEN_MIN_RUN
    )

    if screening and scores:
        if verbose:
            top = [(phase, shift, rate, iq_inverted, n_sync)
                   for n_sync, _run, phase, shift, rate, iq_inverted
                   in scores[:3]]
            print(f"  Préfiltrage : {len(scores)} hypothèses, top="
                  f"{top} (confiance={'oui' if confident else 'non'})")

        candidates = [(phase, shift, rate, iq_inverted)
                      for _n, _r, phase, shift, rate, iq_inverted
                      in scores[:SCREEN_TOP_K]]
        best = _scan_candidates(symbols, candidates, verbose)

        # Préfiltrage confiant mais échec : balayage complet de sécurité,
        # plafonné en nombre de symboles pour éviter les coûts démesurés.
        if confident and best["score"] < MIN_CONSECUTIVE:
            if verbose:
                print("  Préfiltrage non concluant, balayage complet...")
            best = _scan_candidates(
                symbols, ALL_HYPOTHESES, verbose,
                max_symbols=FULL_SCAN_MAX_SYMBOLS,
            )
    else:
        if verbose and screening:
            print("  Signal trop court pour le préfiltrage : balayage complet")
        best = _scan_candidates(
            symbols, ALL_HYPOTHESES, verbose,
            max_symbols=FULL_SCAN_MAX_SYMBOLS,
        )

    return best


def detect_symbols(symbols, verbose=True, screening=True) -> DetectionResult:
    """
    Fonction de détection globale sur des symboles IQ en mémoire.

    Retourne un `DetectionResult` avec :
        - `is_dvbs`   : flag DVB-S ;
        - `code_rate` : rendement de codage détecté (None si non DVB-S) ;
        - `ts_bytes`  : trames MPEG-TS décodées en octets (None si non DVB-S).

    Les champs `phase`, `bit_shift`, `score`, `start`, `total_sync` et
    `iq_inverted` restent disponibles à titre de diagnostic.
    """
    best = _detect_best(symbols, verbose=verbose, screening=screening)
    ts = None
    if best["score"] >= MIN_CONSECUTIVE:
        ts = extract_ts(best)

    is_dvbs = bool(ts)
    return DetectionResult(
        is_dvbs=is_dvbs,
        code_rate=best["code_rate"] if is_dvbs else None,
        ts_bytes=ts if is_dvbs else None,
        phase=best["phase"],
        bit_shift=best["bit_shift"],
        score=best["score"],
        start=best["start"],
        total_sync=best["total_sync"],
        iq_inverted=best.get("iq_inverted"),
    )


def detect(filename, verbose=True, screening=True) -> DetectionResult:
    """Détection globale à partir d'un fichier de symboles IQ."""
    if verbose:
        print(f"Lecture de {filename}...")
    return detect_symbols(read_iq(filename), verbose=verbose, screening=screening)


def extract_ts(best):
    """
    Extrait le flux TS désembrouillé à partir du meilleur résultat.

    On démarre sur le premier 0xB8 de la chaîne détectée, début d'un groupe
    de 8 paquets : c'est indispensable pour que la réinitialisation du PRBS
    et la restitution 0xB8 -> 0x47 soient alignées.
    """
    if best["decoded"] is None or best["start"] is None or best["score"] <= 0:
        return None

    start = best["start"]
    score = best["score"]
    group_start = None
    for k in range(score):
        pos = start + k * TS_PACKET_SIZE
        if best["decoded"][pos] == INVERTED_SYNC:
            group_start = pos
            break
    if group_start is None:
        group_start = start

    skipped = (group_start - start) // TS_PACKET_SIZE
    n_packets = score - skipped
    trimmed = best["decoded"][group_start:]
    descrambled = dvbs_descramble(trimmed)
    return descrambled[:n_packets * TS_PACKET_SIZE]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detecteur_dvbs.py <fichier_iq.bin>")
        sys.exit(1)

    filename = sys.argv[1]
    result = detect(filename, verbose=True)

    print(f"\n=== Résultat ===")
    print(f"  DVB-S : {'oui' if result.is_dvbs else 'non'}")
    print(f"  Rendement de codage : {result.code_rate or '—'}")

    if result.is_dvbs:
        print(f">>> Flux MPEG-TS DÉTECTÉ <<<")
        print(f"  Phase : {result.phase}°")
        print(f"  Décalage de bits : {result.bit_shift}")
        print(f"  Orientation I/Q : "
              f"{'inversée (conjuguée)' if result.iq_inverted else 'directe'}")
        print(f"  Position du premier paquet : {result.start} "
              f"(offset modulo 188 : {result.start % TS_PACKET_SIZE})")
        print(f"  Chaîne de synchronisation : {result.score} paquets consécutifs")

        ts = result.ts_bytes
        n_packets = len(ts) // TS_PACKET_SIZE
        print(f"  Trames MPEG-TS décodées : {n_packets} paquets "
              f"({len(ts)} octets)")

        sync_ok = all(ts[i*TS_PACKET_SIZE] == SYNC_BYTE for i in range(n_packets))
        print(f"  Vérification sync 0x47 : {'OK' if sync_ok else 'ÉCHEC'}")

        out_file = str(Path(filename).with_suffix('')) + '_extrait.ts'
        with open(out_file, 'wb') as f:
            f.write(ts)
        print(f"  Flux TS sauvegardé dans {out_file}")

        print(f"  Aperçu des 5 premiers paquets :")
        for i in range(min(5, n_packets)):
            hdr = ts[i*TS_PACKET_SIZE:i*TS_PACKET_SIZE+3]
            print(f"    Paquet {i} : {hdr.hex()}")
    else:
        print(f">>> Aucun flux MPEG-TS détecté "
              f"(score={result.score} < {MIN_CONSECUTIVE}) <<<")
