"""
Tables et primitives de référence DVB-S2 / DVB-S2X (ETSI EN 302 307-1/-2).

Sources :
  - ETSI EN 302 307-1 V1.4.1, §5.5.2 (SOF, PLS, matrices RM)
  - ETSI EN 302 307-2 V1.4.1, §5.5.2.4 (code PLS (64,8), scrambling)
  - ETSI TR 102 376-1 annexe B (construction du code PLS)
"""

import numpy as np

# ============================================================
# SOF : 26 bits, 0x18D2E82, transmis MSB d'abord
# ============================================================
SOF_HEX = 0x18D2E82
SOF_LEN = 26
SOF_BITS = np.array(
    [int(b) for b in bin(SOF_HEX)[2:].zfill(SOF_LEN)], dtype=np.uint8
)

# ============================================================
# Séquence de scrambling du PLS (64 bits), EN 302 307-1 §5.5.2.4
# 0111000110011101100000111100100101010011010000100010110111111010
# ============================================================
PLS_SCRAMBLING_HEX = 0x719D83C953422DFA
PLS_SCRAMBLING = np.array(
    [(PLS_SCRAMBLING_HEX >> (63 - i)) & 1 for i in range(64)], dtype=np.uint8
)
assert len(PLS_SCRAMBLING) == 64


def _bits_msb(value, n_bits):
    """Convertit un entier en tableau de n_bits, MSB d'abord."""
    return np.array(
        [(int(value) >> (n_bits - 1 - i)) & 1 for i in range(n_bits)],
        dtype=np.uint8,
    )


def _matrix_from_rows(rows, n_bits=32):
    return np.array([_bits_msb(row, n_bits) for row in rows], dtype=np.uint8)


# ============================================================
# Matrices génératrices officielles
#   RM(32,6) DVB-S2   : EN 302 307-1, figure 13b
#   RM(32,7) DVB-S2X  : EN 302 307-2, figure 20
# ============================================================
RM_S2_MATRIX = _matrix_from_rows([
    0x55555555, 0x33333333, 0x0F0F0F0F,
    0x00FF00FF, 0x0000FFFF, 0xFFFFFFFF,
])

RM_S2X_MATRIX = _matrix_from_rows([
    0x90AC2DDD, 0x55555555, 0x33333333, 0x0F0F0F0F,
    0x00FF00FF, 0x0000FFFF, 0xFFFFFFFF,
])

# ============================================================
# Tables MODCOD DVB-S2 (5 bits, 0..31)
# Chaque entrée : (nom canonique, bits par symbole)
#
# EN 302 307-1, table 12 : la valeur 0D est réservée à la trame
# dummy ; les MODCOD de charge utile commencent à 1D (QPSK 1/4) et
# vont jusqu'à 28D (32APSK 9/10).
# ============================================================
S2_DUMMY_MODCOD = 0
S2_MODCOD_TABLE = {
    1:  ("QPSK 1/4", 2),    2:  ("QPSK 1/3", 2),
    3:  ("QPSK 2/5", 2),    4:  ("QPSK 1/2", 2),
    5:  ("QPSK 3/5", 2),    6:  ("QPSK 2/3", 2),
    7:  ("QPSK 3/4", 2),    8:  ("QPSK 4/5", 2),
    9:  ("QPSK 5/6", 2),    10: ("QPSK 8/9", 2),
    11: ("QPSK 9/10", 2),   12: ("8PSK 3/5", 3),
    13: ("8PSK 2/3", 3),    14: ("8PSK 3/4", 3),
    15: ("8PSK 5/6", 3),    16: ("8PSK 8/9", 3),
    17: ("8PSK 9/10", 3),   18: ("16APSK 2/3", 4),
    19: ("16APSK 3/4", 4),  20: ("16APSK 4/5", 4),
    21: ("16APSK 5/6", 4),  22: ("16APSK 8/9", 4),
    23: ("16APSK 9/10", 4), 24: ("32APSK 3/4", 5),
    25: ("32APSK 4/5", 5),  26: ("32APSK 5/6", 5),
    27: ("32APSK 8/9", 5),  28: ("32APSK 9/10", 5),
}

# ============================================================
# Tables MODCOD DVB-S2X (EN 302 307-2, Table 17a)
# Clé = valeur PLS décimale (b7..b0) SANS pilotes (bit LSB = 0),
# donc paire.  Valeur = (nom canonique, bits/symbole, type FECFRAME)
# ============================================================
S2X_MODCOD_TABLE = {
    # ---- FECFRAME normal ----
    132: ("QPSK 13/45", 2, "NORMAL"),
    134: ("QPSK 9/20", 2, "NORMAL"),
    136: ("QPSK 11/20", 2, "NORMAL"),
    138: ("8APSK 5/9-L", 3, "NORMAL"),
    140: ("8APSK 26/45-L", 3, "NORMAL"),
    142: ("8PSK 23/36", 3, "NORMAL"),
    144: ("8PSK 25/36", 3, "NORMAL"),
    146: ("8PSK 13/18", 3, "NORMAL"),
    148: ("16APSK 1/2-L", 4, "NORMAL"),
    150: ("16APSK 8/15-L", 4, "NORMAL"),
    152: ("16APSK 5/9-L", 4, "NORMAL"),
    154: ("16APSK 26/45", 4, "NORMAL"),
    156: ("16APSK 3/5", 4, "NORMAL"),
    158: ("16APSK 3/5-L", 4, "NORMAL"),
    160: ("16APSK 28/45", 4, "NORMAL"),
    162: ("16APSK 23/36", 4, "NORMAL"),
    164: ("16APSK 2/3-L", 4, "NORMAL"),
    166: ("16APSK 25/36", 4, "NORMAL"),
    168: ("16APSK 13/18", 4, "NORMAL"),
    170: ("16APSK 7/9", 4, "NORMAL"),
    172: ("16APSK 77/90", 4, "NORMAL"),
    174: ("32APSK 2/3-L", 5, "NORMAL"),
    178: ("32APSK 32/45", 5, "NORMAL"),
    180: ("32APSK 11/15", 5, "NORMAL"),
    182: ("32APSK 7/9", 5, "NORMAL"),
    184: ("64APSK 32/45-L", 6, "NORMAL"),
    186: ("64APSK 11/15", 6, "NORMAL"),
    190: ("64APSK 7/9", 6, "NORMAL"),
    194: ("64APSK 4/5", 6, "NORMAL"),
    198: ("64APSK 5/6", 6, "NORMAL"),
    200: ("128APSK 3/4", 7, "NORMAL"),
    202: ("128APSK 7/9", 7, "NORMAL"),
    204: ("256APSK 29/45-L", 8, "NORMAL"),
    206: ("256APSK 2/3-L", 8, "NORMAL"),
    208: ("256APSK 31/45-L", 8, "NORMAL"),
    210: ("256APSK 32/45", 8, "NORMAL"),
    212: ("256APSK 11/15-L", 8, "NORMAL"),
    214: ("256APSK 3/4", 8, "NORMAL"),
    # ---- FECFRAME court ----
    216: ("QPSK 11/45", 2, "SHORT"),
    218: ("QPSK 4/15", 2, "SHORT"),
    220: ("QPSK 14/45", 2, "SHORT"),
    222: ("QPSK 7/15", 2, "SHORT"),
    224: ("QPSK 8/15", 2, "SHORT"),
    226: ("QPSK 32/45", 2, "SHORT"),
    228: ("8PSK 7/15", 3, "SHORT"),
    230: ("8PSK 8/15", 3, "SHORT"),
    232: ("8PSK 26/45", 3, "SHORT"),
    234: ("8PSK 32/45", 3, "SHORT"),
    236: ("16APSK 7/15", 4, "SHORT"),
    238: ("16APSK 8/15", 4, "SHORT"),
    240: ("16APSK 26/45", 4, "SHORT"),
    242: ("16APSK 3/5", 4, "SHORT"),
    244: ("16APSK 32/45", 4, "SHORT"),
    246: ("32APSK 2/3", 5, "SHORT"),
    248: ("32APSK 32/45", 5, "SHORT"),
}

# ============================================================
# Longueur FEC et en-tête
# ============================================================
FEC_LEN_NORMAL = 64800
FEC_LEN_SHORT = 16200
HEADER_LEN = 90
PLS_LEN = 64
PILOT_BLOCK = 36
SLOT_LEN = 90
# Trame dummy : PLHEADER + 36 slots de symboles non modulés.
# Réf. EN 302 307-1 §5.5.1 (37 slots au total).  Le PLS vaut 0
# (MODCOD 0D, FECFRAME normal, sans pilotes) : en DVB-S2 comme en
# DVB-S2X, MODCOD 0D désigne sans ambiguïté la trame dummy.
DUMMY_FRAME_LEN = 37 * SLOT_LEN


def frame_length(standard, modcod, pilots, fec_type="NORMAL"):
    """
    Longueur totale d'une PLFRAME en symboles, en-tête et pilotes inclus.

        S = ceil(fec_bits / (90 * bits/symbole))
        pilotes = 36 * floor((S - 1) / 16)   (si pilotes actifs)
        longueur = 90 * (S + 1) + pilotes

    Pour DVB-S2X, le type de FECFRAME est imposé par la table (Table 17a).
    MODCOD 0D (dummy) renvoie toujours DUMMY_FRAME_LEN.
    Retourne None si le MODCOD est inconnu.
    """
    if int(modcod) == 0:
        return int(DUMMY_FRAME_LEN)

    if standard.upper() in ("S2", "DVB-S2"):
        table = S2_MODCOD_TABLE
        key = modcod
    else:
        table = S2X_MODCOD_TABLE
        key = modcod

    if key not in table:
        return None

    bps = table[key][1]
    if standard.upper() in ("S2X", "DVB-S2X") and len(table[key]) > 2:
        fec_type = table[key][2]

    fec_bits = (
        FEC_LEN_SHORT if str(fec_type).upper().startswith("SHORT")
        else FEC_LEN_NORMAL
    )
    n_slots = int(np.ceil(fec_bits / (SLOT_LEN * float(bps))))
    n_pilots = PILOT_BLOCK * ((n_slots - 1) // 16) if pilots else 0
    return HEADER_LEN * (n_slots + 1) + n_pilots


# ============================================================
# Encodage du PLS
# ============================================================
def _encode_pls(info_bits, pilot_bit, generator):
    """Code (64,7) ou (64,8) : RM(32,6/7) + entrelacement + scrambling."""
    y = (np.asarray(info_bits, dtype=np.uint8) @ generator) % 2
    code = np.empty(64, dtype=np.uint8)
    code[0::2] = y
    code[1::2] = y ^ np.uint8(pilot_bit)
    return code ^ PLS_SCRAMBLING


def encode_pls_s2(modcod, short, pilots):
    """
    DVB-S2 : 7 bits = MODCOD(5) | SHORT(1) | PILOTS(1).
    Les 6 premiers bits (MODCOD + SHORT) entrent dans RM(32,6),
    le bit pilotes commande la répétition/complémentation.
    """
    info = (int(modcod) << 1) | (1 if short else 0)
    return _encode_pls(_bits_msb(info, 6), int(pilots), RM_S2_MATRIX)


def encode_pls_s2x(pls_no_pilots, pilots):
    """
    DVB-S2X : 8 bits = (b0..b6) | PILOTS(1).
    par défaut b7=0, donc l'index de table est pair.
    """
    index = int(pls_no_pilots) | (1 if pilots else 0)
    return _encode_pls(_bits_msb(index >> 1, 7), int(pilots), RM_S2X_MATRIX)


def build_codebooks():
    """
    Construit les mots de code PLS (64 bits, déjà scramblés).

    s2_codes  : {(modcod, short, pilots): ndarray(64)}
    s2x_codes : {(pls_no_pilots, pilots): ndarray(64)}
    """
    s2_codes = {}
    for modcod in sorted(S2_MODCOD_TABLE):
        for short in (0, 1):
            for pilots in (0, 1):
                s2_codes[(modcod, short, pilots)] = encode_pls_s2(
                    modcod, short, pilots
                )
    # Trame dummy DVB-S2 : MODCOD 0D, FECFRAME normal, sans pilotes.
    s2_codes[(S2_DUMMY_MODCOD, 0, 0)] = encode_pls_s2(
        S2_DUMMY_MODCOD, 0, 0
    )

    s2x_codes = {}
    for pls in sorted(S2X_MODCOD_TABLE):
        for pilots in (0, 1):
            s2x_codes[(pls, pilots)] = encode_pls_s2x(pls, pilots)

    # Trame dummy DVB-S2X : PLS = 0 (conventionnelle, sans pilotes).
    # Ce code n'est pas un MODCOD de la table 17a ; il est ajouté au
    # codebook pour pouvoir le décoder et le publier comme "DUMMY".
    s2x_codes[(0, 0)] = encode_pls_s2x(0, 0)

    return s2_codes, s2x_codes


S2_CODES, S2X_CODES = build_codebooks()


# ============================================================
# Modulation π/2-BPSK (conforme EN 302 307-2, §5.5.2)
# ============================================================
_PI2_BASE = np.array(
    [(1.0 + 1.0j), (-1.0 + 1.0j)], dtype=np.complex128
) / np.sqrt(2.0)


def pi2_bpsk_modulate(bits, phase_jump=False):
    """
    Module une séquence de bits en π/2-BPSK.

    bit 0 -> symbole de base, bit 1 -> opposé.
    phase_jump=True applique le saut de π/2 du PLS DVB-S2X (b0 = 1).
    """
    bits = np.asarray(bits, dtype=np.uint8)
    base = _PI2_BASE[np.arange(len(bits)) % 2]
    symbols = base * (1 - 2 * bits.astype(np.float64))
    if phase_jump:
        symbols = symbols * 1j
    return symbols


def pi2_bpsk_soft(symbols, rotation=0.0):
    """
    Démodule en douceur : renvoie Re(symbole * conj(base) * exp(-j*rotation)).

    La valeur vaut +1 pour le bit 0 et -1 pour le bit 1 (sans bruit).
    `rotation` permet de tester l'ambiguïté de phase k*π/2.
    """
    symbols = np.asarray(symbols, dtype=np.complex128)
    base = _PI2_BASE[np.arange(len(symbols)) % 2]
    z = symbols * np.conj(base)
    if rotation:
        z = z * np.exp(-1j * rotation)
    return np.real(z)


def modulate_plheader(standard, modcod, short, pilots):
    """
    Construit l'en-tête PL complet (SOF + PLS), 90 symboles.
    Retourne (symboles, pls_bits_scramblés).
    """
    sof = pi2_bpsk_modulate(SOF_BITS)
    if standard.upper() in ("S2", "DVB-S2"):
        pls_bits = encode_pls_s2(modcod, short, pilots)
        phase_jump = False
    else:
        pls_bits = encode_pls_s2x(modcod, pilots)
        phase_jump = True
    pls = pi2_bpsk_modulate(pls_bits, phase_jump=phase_jump)
    return np.concatenate([sof, pls]), pls_bits
