"""
Simulateur DVB-S conforme à EN 300 421 (nouvelle API CommPy >= 1.0).

Chaîne d'émission :
    TS (multi-trames de 8 paquets)
    -> Embrouillage PRBS + inversion 0x47/0xB8 au premier paquet de trame
    -> RS(204,188)
    -> Entrelacement convolutif I=12, M=17
    -> Codage convolutif K=7 (171,133), puis poinçonnage (1/2 à 7/8)
    -> Décalage aléatoire global (0..7 bits) dans le flux codé
    -> Modulation QPSK avec rotation de phase aléatoire (0/90/180/270)
    -> Bruit blanc gaussien

Les symboles produits sont ceux à l'instant de décision : le filtrage SRRC
et la synchronisation de rythme sont supposés déjà réalisés en amont.
"""

import argparse

import numpy as np
from reedsolo import RSCodec
from commpy import Trellis, ConvolutionalEncoder

TS_PACKET_SIZE = 188
RS_PACKET_SIZE = 204
SYNC_BYTE = 0x47
INVERTED_SYNC = 0xB8
INTERLEAVER_DEPTH = 12
INTERLEAVER_M = 17
DEINT_DELAY = INTERLEAVER_DEPTH * (INTERLEAVER_DEPTH - 1) * INTERLEAVER_M
PRBS_INIT = 0b100101010000000

# Rendements du code convolutif poinçonné DVB-S (EN 300 421), complétés par
# le 6/7 DVB-S/DSNG (X=100101, Y=111010 ; ITU-R BO.1516 tableau 7b).
# Chaque motif donne les bits X et Y conservés par période.
PUNCTURE_PATTERNS = {
    "1/2": ([1], [1]),
    "2/3": ([1, 0], [1, 1]),
    "3/4": ([1, 0, 1], [1, 1, 0]),
    "5/6": ([1, 0, 1, 0, 1], [1, 1, 0, 1, 0]),
    "6/7": ([1, 0, 0, 1, 0, 1], [1, 1, 1, 0, 1, 0]),
    "7/8": ([1, 0, 0, 0, 1, 0, 1], [1, 1, 1, 1, 0, 1, 0]),
}
CODE_RATES = tuple(PUNCTURE_PATTERNS)

trellis = Trellis(constraint_length=7, generators=(0o171, 0o133))
encoder = ConvolutionalEncoder(trellis)
rs_codec = RSCodec(16, nsize=204, fcr=0, prim=0x11d, generator=2, c_exp=8)


def generate_ts_packets(num_frames=10):
    """Génère num_frames × 8 paquets TS avec sync byte 0x47."""
    packets = []
    for f in range(num_frames):
        for p in range(8):
            header = bytes([SYNC_BYTE, 0x00, 0x10 + p])
            payload = np.random.bytes(TS_PACKET_SIZE - 3)
            packets.append(header + payload)
    return b''.join(packets)


def generate_ts_packets_rng(rng, num_frames=10):
    """Comme `generate_ts_packets`, mais à partir d'un ``Generator`` NumPy.

    Utilisé par le simulateur de transpondeur pour rester reproductible sans
    toucher au générateur global de NumPy.
    """
    packets = []
    for _f in range(int(num_frames)):
        for p in range(8):
            header = bytes([SYNC_BYTE, 0x00, 0x10 + p])
            payload = rng.integers(
                0, 256, size=TS_PACKET_SIZE - 3, dtype=np.uint8
            ).tobytes()
            packets.append(header + payload)
    return b''.join(packets)


def dvbs_scramble(data: bytes) -> bytes:
    """
    Embrouillage DVB-S (Energy Dispersal, EN 300 421).

    - PRBS 1 + X^14 + X^15, initialisation 100101010000000 ;
    - réinitialisation au premier paquet de chaque groupe de 8 ;
    - l'octet de synchronisation du premier paquet de chaque groupe de 8
      est inversé 0x47 -> 0xB8 et n'est ni brouillé ni cadencé ;
    - les octets de synchronisation des paquets 2 à 8 ne sont pas brouillés
      mais l'horloge PRBS continue de défiler.
    """
    TS = TS_PACKET_SIZE
    out = bytearray(data)
    state = PRBS_INIT
    n_packets = len(out) // TS
    for pkt_index in range(n_packets):
        pkt_start = pkt_index * TS
        if pkt_index % 8 == 0:
            state = PRBS_INIT
            if out[pkt_start] == SYNC_BYTE:
                out[pkt_start] = INVERTED_SYNC
        else:
            for _ in range(8):
                fb = (state ^ (state >> 1)) & 1
                state = ((state >> 1) | (fb << 14)) & 0x7FFF
        for j in range(1, TS):
            idx = pkt_start + j
            if idx >= len(out):
                break
            mask = 0
            for bit in range(7, -1, -1):
                fb = (state ^ (state >> 1)) & 1
                state = ((state >> 1) | (fb << 14)) & 0x7FFF
                mask |= fb << bit
            out[idx] ^= mask
    return bytes(out)


def rs_encode(data: bytes) -> bytes:
    """RS(204,188) paquet par paquet."""
    encoded = bytearray()
    for i in range(0, len(data) - TS_PACKET_SIZE + 1, TS_PACKET_SIZE):
        encoded.extend(rs_codec.encode(data[i:i+TS_PACKET_SIZE]))
    return bytes(encoded)


def convolutional_interleave(data: bytes, flush: bool = True,
                             fill_rng=None) -> bytes:
    """
    Entrelacement convolutif DVB-S (I=12, M=17).

    `flush=True` ajoute DEINT_DELAY octets nuls en entrée : sans cela, les
    derniers octets restent bloqués dans les FIFO et ne sont jamais émis.

    `fill_rng` (``numpy.random.Generator`` optionnel) pré-remplit les FIFO
    avec des octets aléatoires au lieu de zéros.  Le flux entrelacé démarre
    ainsi sur des données aléatoires : on supprime la longue suite de
    symboles identiques (donc la raie DC) produite par les FIFO vides, sans
    décaler le flux ni casser l'alignement RS/sync du récepteur.
    """
    if flush:
        data = data + bytes(DEINT_DELAY)
    num_bytes = len(data)
    output = bytearray(num_bytes)
    branch_delays = [j * INTERLEAVER_M for j in range(INTERLEAVER_DEPTH)]
    fifos = []
    for j in range(INTERLEAVER_DEPTH):
        fifo = bytearray()
        if fill_rng is not None and branch_delays[j] > 0:
            fifo.extend(
                fill_rng.integers(
                    0, 256, size=branch_delays[j], dtype=np.uint8
                ).tobytes()
            )
        fifos.append(fifo)
    for idx in range(num_bytes):
        branch = idx % INTERLEAVER_DEPTH
        fifos[branch].append(data[idx])
        if len(fifos[branch]) > branch_delays[branch]:
            output[idx] = fifos[branch].pop(0)
        else:
            output[idx] = 0
    return bytes(output)


def conv_encode_bits(bits):
    """Encodage convolutif de base, rendement 1/2."""
    codeword, _ = encoder.encode(bits, terminate=False)
    return codeword


def puncture(coded_bits, code_rate="1/2"):
    """Poinçonnage DVB-S du flux codé à rendement 1/2."""
    if code_rate not in PUNCTURE_PATTERNS:
        raise ValueError(f"rendement inconnu : {code_rate}")
    x_pattern, y_pattern = PUNCTURE_PATTERNS[code_rate]
    period = len(x_pattern)
    n_pairs = len(coded_bits) // 2

    pairs = np.empty((n_pairs, 2), dtype=np.uint8)
    pairs[:, 0] = coded_bits[0:2 * n_pairs:2]
    pairs[:, 1] = coded_bits[1:2 * n_pairs:2]

    indices = np.arange(n_pairs) % period
    keep = np.empty((n_pairs, 2), dtype=bool)
    keep[:, 0] = np.asarray(x_pattern, dtype=bool)[indices]
    keep[:, 1] = np.asarray(y_pattern, dtype=bool)[indices]
    return pairs[keep]


def qpsk_modulate(bits, phase_deg=0.0):
    """Modulation QPSK avec rotation de phase appliquée."""
    symbols = []
    rot = np.exp(1j * np.deg2rad(phase_deg))
    for i in range(0, len(bits) - 1, 2):
        b0, b1 = bits[i], bits[i+1]
        if b0 == 0 and b1 == 0: s = 1+1j
        elif b0 == 0 and b1 == 1: s = -1+1j
        elif b0 == 1 and b1 == 1: s = -1-1j
        else: s = 1-1j
        symbols.append(s * rot)
    return np.array(symbols)


def add_noise(symbols, snr_db):
    sig_power = np.mean(np.abs(symbols)**2)
    noise_power = sig_power / (10**(snr_db / 10))
    noise = np.sqrt(noise_power/2) * (np.random.randn(len(symbols)) + 1j*np.random.randn(len(symbols)))
    return symbols + noise


def save_iq(filename, symbols):
    interleaved = np.empty(2 * len(symbols), dtype=np.float32)
    interleaved[0::2] = symbols.real
    interleaved[1::2] = symbols.imag
    interleaved.tofile(filename)


def build_dvbs_symbols(ts_bytes, bit_shift, code_rate="1/2",
                       rng=None, phase_deg=0.0, prime_bytes=0,
                       fill_rng=None):
    """
    Construit les symboles QPSK DVB-S **sans bruit**.

    Le décalage `bit_shift` (0..7) est appliqué APRÈS le codage convolutif et
    le poinçonnage : il modélise un flux codé reçu sans alignement connu, ce
    que le récepteur doit retrouver par recherche. `code_rate` sélectionne le
    rendement DVB-S (1/2, 2/3, 3/4, 5/6, 6/7 ou 7/8).

    `prime_bytes` jette les premiers octets du flux entrelacé avant le codage
    convolutif.  L'entrelaceur DVB-S démarre avec des FIFO vides : sans cela,
    les premiers octets nuls produisent une longue suite de symboles
    identiques, donc une composante continue au centre de la porteuse.  La
    valeur doit être un multiple de ``INTERLEAVER_DEPTH`` pour conserver la
    phase des branches de l'entrelaceur ; un multiple de
    ``RS_PACKET_SIZE`` préserve aussi l'alignement RS.

    `rng` est un ``numpy.random.Generator`` optionnel ; s'il est absent, le
    générateur global de NumPy est utilisé (compatibilité avec l'ancienne
    API).
    """
    if code_rate not in PUNCTURE_PATTERNS:
        raise ValueError(f"rendement inconnu : {code_rate}")
    prime_bytes = int(prime_bytes)
    if prime_bytes < 0 or prime_bytes % INTERLEAVER_DEPTH != 0:
        raise ValueError(
            "prime_bytes doit être un multiple positif de "
            f"{INTERLEAVER_DEPTH}."
        )

    scrambled = dvbs_scramble(ts_bytes)
    rs_data = rs_encode(scrambled)
    interleaved = convolutional_interleave(
        rs_data, flush=True, fill_rng=fill_rng
    )
    if prime_bytes:
        if prime_bytes >= len(interleaved):
            raise ValueError(
                "prime_bytes dépasse la longueur du flux entrelacé ; "
                "augmentez le nombre de paquets TS."
            )
        interleaved = interleaved[prime_bytes:]
    bits = np.unpackbits(np.frombuffer(interleaved, dtype=np.uint8))

    coded_bits = puncture(conv_encode_bits(bits), code_rate)

    if bit_shift > 0:
        if rng is None:
            prefix = np.random.randint(0, 2, bit_shift).astype(np.uint8)
        else:
            prefix = rng.integers(0, 2, size=bit_shift).astype(np.uint8)
        coded_bits = np.concatenate([prefix, coded_bits])

    return qpsk_modulate(coded_bits, phase_deg=phase_deg)


def full_tx_chain(ts_bytes, phase_deg, bit_shift, snr_db, seed, code_rate="1/2"):
    """
    Chaîne d'émission complète (avec bruit).

    Voir `build_dvbs_symbols` pour la partie déterministe.
    """
    np.random.seed(seed)
    symbols = build_dvbs_symbols(
        ts_bytes, bit_shift, code_rate=code_rate, phase_deg=phase_deg
    )
    return add_noise(symbols, snr_db)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Génère les signaux IQ DVB-S de test."
    )
    parser.add_argument(
        "--snr", type=float, default=8.0,
        help="SNR de test en dB (défaut : 8,0)",
    )
    args = parser.parse_args()

    np.random.seed(42)

    # === Cas valide ===
    ts_data = generate_ts_packets(num_frames=10)  # 80 paquets
    print(f"TS brut : {len(ts_data)} octets ({len(ts_data)//188} paquets)")

    phase = int(np.random.choice([0, 90, 180, 270]))
    bit_shift = int(np.random.randint(0, 8))
    code_rate = "1/2"
    print(f"Paramètres aléatoires : phase={phase}°, bit_shift={bit_shift}, "
          f"rendement={code_rate}, SNR={args.snr:.1f} dB")

    noisy = full_tx_chain(ts_data, phase, bit_shift, snr_db=args.snr, seed=1,
                          code_rate=code_rate)
    save_iq("signal_dvbs_valide.bin", noisy)
    print(f"Fichier signal_dvbs_valide.bin généré ({len(noisy)} symboles)")

    # === Cas invalide (données aléatoires, pas de TS) ===
    random_bytes = np.random.bytes(len(ts_data))
    phase2 = int(np.random.choice([0, 90, 180, 270]))
    bit_shift2 = int(np.random.randint(0, 8))
    noisy_rand = full_tx_chain(random_bytes, phase2, bit_shift2,
                               snr_db=args.snr, seed=2)
    save_iq("signal_dvbs_invalide.bin", noisy_rand)
    print("Fichier signal_dvbs_invalide.bin généré")
