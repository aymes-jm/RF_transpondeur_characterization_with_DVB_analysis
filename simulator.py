"""
Simulateur de flux DVB-S2 / DVB-S2X.

Produit directement des symboles synchronisés à un échantillon par symbole,
déjà filtrés en émission et en réception (Tx/Rx). Aucun sur-échantillonnage
ni filtrage SRRC n'est appliqué : le flux est fourni à l'instant de décision,
tel que l'attend le détecteur.

La représentativité est limitée au SOF, au PLS, à la modulation de payload
et à la longueur de trame.  Les pilotes DVB-S2/S2X subissant le scrambling
de la séquence, leurs symboles sont remplacés par des symboles aléatoires
de la même constellation que le payload.
"""

import numpy as np

from dvb_tables import (
    FEC_LEN_NORMAL, FEC_LEN_SHORT, SLOT_LEN, PILOT_BLOCK,
    S2_MODCOD_TABLE, S2X_MODCOD_TABLE,
    frame_length, modulate_plheader,
)

class DVB_Simulator:
    def __init__(self, snr_db=5.0, seed=None):
        """
        snr_db : SNR par symbole
        seed   : graine du générateur aléatoire
        """
        self.snr_db = float(snr_db)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # Paramètres de trame
    # ------------------------------------------------------------
    def _fec_type(self, standard, modcod, frame_type):
        if standard.upper() in ("S2X", "DVB-S2X"):
            return S2X_MODCOD_TABLE[modcod][2]
        return "SHORT" if str(frame_type).upper().startswith("SHORT") else "NORMAL"

    def _bits_per_symbol(self, standard, modcod):
        table = (
            S2_MODCOD_TABLE if standard.upper() in ("S2", "DVB-S2")
            else S2X_MODCOD_TABLE
        )
        if modcod not in table:
            raise ValueError(f"MODCOD inconnu : {standard} {modcod}")
        return table[modcod][1]

    # ------------------------------------------------------------
    # Payload
    # ------------------------------------------------------------
    def _random_symbols(self, n_symbols, bits_per_symbol,
                        constellation=None):
        """
        Symboles de payload à puissance unitaire.

        Le payload n'est pas analysé par le détecteur (seul l'en-tête
        porte l'information). On utilise par défaut une constellation PSK
        du bon ordre pour respecter le nombre de bits par symbole et la
        puissance.  ``constellation`` permet au simulateur de transpondeur
        d'imposer la constellation exacte du MODCOD (16APSK, 32APSK...).
        """
        if constellation is not None:
            points = np.asarray(constellation, dtype=np.complex128)
            idx = self.rng.integers(0, points.size, size=n_symbols)
            return points[idx]

        order = 1 << int(bits_per_symbol)
        idx = self.rng.integers(0, order, size=n_symbols)
        return np.exp(1j * 2.0 * np.pi * idx / order)

    def _build_payload(self, n_slots, bits_per_symbol, pilots,
                       constellation=None):
        """Construit les slots de données et insère les blocs de pilotes.

        La représentativité du simulateur est volontairement limitée au SOF,
        au PLS, à la modulation de payload et à la longueur de trame.  En
        DVB-S2(X), les pilotes subissent le scrambling de la séquence : leurs
        symboles ne sont donc pas modélisés par une constante.  On les
        remplace par des symboles aléatoires de la même constellation que le
        payload, ce qui conserve la longueur de trame et le flag pilotes du
        PLS sans créer de raie artificielle.
        """
        parts = []
        for slot in range(n_slots):
            parts.append(self._random_symbols(
                SLOT_LEN, bits_per_symbol, constellation=constellation
            ))
            # Pilote après chaque groupe de 16 slots, sauf s'il coïncide
            # avec le SOF suivant (fin de trame).
            if pilots and (slot + 1) % 16 == 0 and (slot + 1) < n_slots:
                parts.append(self._random_symbols(
                    PILOT_BLOCK, bits_per_symbol, constellation=constellation
                ))
        return np.concatenate(parts)

    # ------------------------------------------------------------
    # Génération d'une trame
    # ------------------------------------------------------------
    def build_frame(self, standard='S2', modcod=1, pilots=0,
                    frame_type='NORMAL', payload_constellation=None):
        """Construit une PLFRAME complète **sans bruit** (1 sym./symbole).

        Séparer la construction de trame de l'ajout de bruit permet de
        réutiliser les symboles DVB dans le simulateur de transpondeur,
        qui applique lui-même le niveau de bruit de chaque porteuse.
        ``payload_constellation`` impose la constellation du payload ;
        par défaut, une PSK du bon ordre est utilisée.
        """
        standard = standard.upper()
        fec_type = self._fec_type(standard, modcod, frame_type)
        fec_bits = (
            FEC_LEN_SHORT if fec_type.startswith("SHORT") else FEC_LEN_NORMAL
        )
        bps = self._bits_per_symbol(standard, modcod)

        n_slots = int(np.ceil(fec_bits / (SLOT_LEN * float(bps))))
        short = 1 if fec_type.startswith("SHORT") else 0

        header, _ = modulate_plheader(
            standard, modcod, short=short, pilots=pilots
        )
        payload = self._build_payload(
            n_slots, bps, pilots, constellation=payload_constellation
        )
        frame = np.concatenate([header, payload])

        expected = frame_length(standard, modcod, pilots, fec_type)
        assert len(frame) == expected, (
            f"longueur de trame incohérente : {len(frame)} != {expected}"
        )
        return frame

    def generate_frame(self, standard='S2', modcod=1, pilots=0,
                       frame_type='NORMAL'):
        """
        Génère une PLFRAME complète (en-tête + payload + pilotes),
        bruitée, à un échantillon par symbole.
        """
        frame = self.build_frame(standard, modcod, pilots, frame_type)
        return self._add_noise(frame)

    # ------------------------------------------------------------
    # Bruit
    # ------------------------------------------------------------
    def _add_noise(self, symbols):
        sig_power = float(np.mean(np.abs(symbols) ** 2))
        noise_power = sig_power / (10.0 ** (self.snr_db / 10.0))
        noise = np.sqrt(noise_power / 2.0) * (
            self.rng.standard_normal(len(symbols))
            + 1j * self.rng.standard_normal(len(symbols))
        )
        return symbols + noise

    # ------------------------------------------------------------
    # Flux
    # ------------------------------------------------------------
    def generate_stream(self, n_frames=3, standard='S2', modcod=1,
                        pilots=0, frame_type='NORMAL'):
        """Génère un flux de n_frames trames consécutives."""
        frames = [
            self.generate_frame(standard, modcod, pilots, frame_type)
            for _ in range(n_frames)
        ]
        return np.concatenate(frames)

    def to_binary(self, symbols):
        """Convertit en float32 entrelacé little-endian (I,Q,I,Q,...)."""
        interleaved = np.empty(2 * len(symbols), dtype="<f4")
        interleaved[0::2] = np.real(symbols)
        interleaved[1::2] = np.imag(symbols)
        return interleaved.tobytes()
