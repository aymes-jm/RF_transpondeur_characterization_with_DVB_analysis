"""
Détecteur DVB-S2 / DVB-S2X sur flux IQ complexe.

Entrée : bytes float32 entrelacé little-endian, OU tableau complexe.
Les symboles sont supposés à l'instant de décision (1 échantillon/symbole).
Le flux peut commencer n'importe où (pas nécessairement sur un SOF) et
présenter une ambiguïté de phase globale. L'en-tête PL est une modulation
π/2-BPSK, dont l'ambiguïté propre est k*π/2 ; la phase absolue est estimée
sur le pic de corrélation SOF puis quantifiée sur une grille k*π/4. Cette
grille plus fine couvre le résidu de phase laissé par le démodulateur en
amont pour les modulations d'ordre >= 8PSK. Le PLS est ensuite dé-roté ;
c'est indispensable car les codes PLS sont invariants par complémentation
(une rotation de π renvoie un mot de code valide sur un autre, seul le SOF
lève l'ambiguïté).
"""

from typing import Any

import numpy as np
from scipy import signal

from dvb_tables import (
    SOF_LEN, SOF_BITS, HEADER_LEN,
    DUMMY_FRAME_LEN, S2_DUMMY_MODCOD,
    S2_CODES, S2X_CODES,
    S2_MODCOD_TABLE, S2X_MODCOD_TABLE,
    frame_length, pi2_bpsk_modulate, pi2_bpsk_soft,
)

#: Corrélation minimale avec le mot PLS dummy (PLS=0) pour classer une
#: trame comme dummy.  Les trames normales restent sous ~0,25 ; les
#: trames dummy valent ~1,0.  Le seuil est donc très discriminant.
DUMMY_PLS_METRIC_MIN = 0.80

#: Pénalité de score pour qu'une trame normale soit choisie comme
#: représentative d'un flux mixte (normale + dummy).
DUMMY_SCORE_PENALTY = 0.05


class DVB_Detector:
    def __init__(self, pfa=1e-6, rm_metric_ratio=0.55,
                 coherence_tol=2, max_candidates=256):
        """
        pfa              : probabilité de fausse alarme par fenêtre SOF
                           (sert à qualifier la confiance du pic SOF)
        rm_metric_ratio  : corrélation normalisée minimale du PLS
        coherence_tol    : tolérance (symboles) pour le SOF suivant
        max_candidates   : nombre de pics SOF examinés
        """
        if not 0.0 < pfa < 1.0:
            raise ValueError("pfa doit être dans ]0, 1[")
        self.pfa = float(pfa)
        self.rm_metric_ratio = float(rm_metric_ratio)
        self.coherence_tol = int(coherence_tol)
        self.max_candidates = int(max_candidates)

        # Référence SOF modulée π/2-BPSK (mapping officiel).
        self.sof_ref = pi2_bpsk_modulate(SOF_BITS)

        # Codebooks PLS en ±1, sous forme de matrices (n_codes, 64).
        self.s2_keys, self.s2_matrix = self._prepare_codebook(S2_CODES)
        self.s2x_keys, self.s2x_matrix = self._prepare_codebook(S2X_CODES)
        # Mot PLS dummy (PLS=0), identique en DVB-S2 et DVB-S2X.
        self.s2_dummy_index = self.s2_keys.index(
            (S2_DUMMY_MODCOD, 0, 0)
        )
        self.s2_dummy_word = self.s2_matrix[self.s2_dummy_index]

    @staticmethod
    def _prepare_codebook(codes):
        keys = list(codes.keys())
        matrix = np.array(
            [1.0 - 2.0 * codes[k].astype(np.float64) for k in keys]
        )
        return keys, matrix

    # ------------------------------------------------------------
    # Estimation de puissance et seuil
    # ------------------------------------------------------------
    def _estimate_noise_power(self, iq, exclude_center,
                              exclude_halfwidth=10):
        """
        Puissance moyenne hors en-tête.

        Sous l'hypothèse nulle (pas de SOF), le flux reste un signal
        modulé de puissance ~1 ; cette puissance sert à normaliser le
        seuil de corrélation.
        """
        n = len(iq)
        mask = np.ones(n, dtype=bool)
        lo = max(0, exclude_center - exclude_halfwidth)
        hi = min(n, exclude_center + HEADER_LEN + exclude_halfwidth)
        mask[lo:hi] = False
        if mask.sum() < 100:
            mask[:] = True
        return float(np.mean(np.abs(iq[mask]) ** 2)) + 1e-12

    def _threshold(self, n_symbols, pn):
        """Seuil de |corrélation| pour une Pfa donnée (hypothèse de Rayleigh)."""
        return float(np.sqrt(n_symbols * pn * np.log(1.0 / self.pfa)))

    # ------------------------------------------------------------
    # Corrélation SOF
    # ------------------------------------------------------------
    def _find_sof_candidates(self, iq):
        """
        Corrélation glissante avec la référence SOF.

        scipy.signal.correlate(x, h) calcule déjà sum(x * conj(h)) :
        il faut donc passer self.sof_ref (surtout pas son conjugué).

        Retourne une liste de (index, corrélation complexe). L'argument
        complexe de la corrélation donne la phase absolue du signal, que
        l'on réutilise pour dé-rotationner le PLS.
        """
        corr = signal.correlate(iq, self.sof_ref, mode="valid")
        mag = np.abs(corr).astype(np.float64, copy=True)
        candidates = []

        for _ in range(self.max_candidates):
            if mag.size == 0:
                break
            idx = int(np.argmax(mag))
            peak = float(mag[idx])
            if peak <= 0.0:
                break
            candidates.append((idx, corr[idx]))
            # Masque le voisinage pour éviter les doublons du même pic.
            lo = max(0, idx - SOF_LEN // 2)
            hi = min(mag.size, idx + SOF_LEN // 2 + 1)
            mag[lo:hi] = 0.0

        return candidates

    # ------------------------------------------------------------
    # Décodage du PLS
    # ------------------------------------------------------------
    def _decode_pls(self, pls_symbols, sof_corr):
        """
        Décode le PLS à partir de sa phase absolue.

        La phase du pic SOF est quantifiée sur une grille **k*π/8** (16
        hypothèses).  L'en-tête PL est une modulation π/2-BPSK, dont
        l'ambiguïté propre est k*π/2, mais le démodulateur en amont peut
        laisser une ambiguïté plus fine pour les modulations d'ordre >= 8PSK
        (k*π/4 pour la 8PSK, k*π/8 pour la 64APSK 16+16+16+16).  Le
        raffinement k*π/8 couvre ce résidu sans changer la recherche de mot
        de code PLS.

        On en déduit les deux hypothèses de norme :
          - DVB-S2  : PLS en phase avec le SOF            (rotation = φ)
          - DVB-S2X : PLS tourné de +π/2 par rapport au SOF (rotation = φ+π/2)

        Retourne (metric, margin, standard, key, rotation_idx) où `margin`
        est l'écart entre le meilleur et le deuxième meilleur mot de code.
        """
        # Phase absolue, quantifiée sur les 16 hypothèses k*π/8 pour
        # couvrir les résidus de phase des constellations DVB-S2X
        # d'ordre élevé (64APSK 16+16+16+16 : ambiguïté π/8).
        phase = float(np.angle(sof_corr))
        rotation_idx = int(np.round(phase / (np.pi / 8.0))) % 16
        base_rotation = rotation_idx * np.pi / 8.0

        scored = []  # (metric, standard, key)
        for standard, keys, matrix, extra in (
            ("S2", self.s2_keys, self.s2_matrix, 0.0),
            ("S2X", self.s2x_keys, self.s2x_matrix, np.pi / 2.0),
        ):
            soft = pi2_bpsk_soft(pls_symbols, base_rotation + extra)
            norm = float(np.linalg.norm(soft))
            if norm < 1e-12:
                continue
            # Les mots de code valent ±1 : leur norme vaut sqrt(64) = 8.
            scores = (matrix @ soft) / (8.0 * norm)
            order = np.argsort(scores)[::-1]
            for j in order[:2]:
                scored.append(
                    (float(scores[j]), standard, keys[int(j)])
                )

        if not scored:
            return -np.inf, 0.0, None, None, rotation_idx

        scored.sort(key=lambda item: item[0], reverse=True)
        best_metric, best_standard, best_key = scored[0]
        second_metric = scored[1][0] if len(scored) > 1 else -1.0
        margin = best_metric - second_metric
        return (
            best_metric, margin, best_standard, best_key, rotation_idx
        )

    def _decode_dummy_pls(self, pls_symbols):
        """Décode le PLS dummy (PLS=0) sur les 8 rotations possibles.

        Le mot PLS dummy est identique en DVB-S2 et DVB-S2X.  Sur les
        trames dummy, la phase absolue du PLS peut être décalée de π/2
        ou de π par rapport au pic SOF (la charge utile non modulée ne
        fournit aucune référence de phase).  On balaie donc les huit
        rotations et on retient la meilleure corrélation avec le mot
        dummy ; la marge est calculée contre les autres mots de code à
        cette même rotation.

        Retourne un dict ``metric``, ``rotation`` et ``margin``.
        """
        best_metric = -np.inf
        best_rotation = 0
        for r in range(16):
            soft = pi2_bpsk_soft(pls_symbols, r * np.pi / 8.0)
            norm = float(np.linalg.norm(soft))
            if norm < 1e-12:
                continue
            value = float(np.dot(self.s2_dummy_word, soft) / (8.0 * norm))
            if value > best_metric:
                best_metric = value
                best_rotation = r

        if not np.isfinite(best_metric):
            return {
                "metric": -np.inf,
                "rotation": 0,
                "margin": 0.0,
            }

        soft = pi2_bpsk_soft(pls_symbols, best_rotation * np.pi / 8.0)
        norm = float(np.linalg.norm(soft))
        scores = (self.s2_matrix @ soft) / (8.0 * max(norm, 1e-12))
        others = np.delete(scores, self.s2_dummy_index)
        second = float(np.max(others)) if others.size else -1.0
        return {
            "metric": float(best_metric),
            "rotation": int(best_rotation),
            "margin": float(best_metric - second),
        }

    # ------------------------------------------------------------
    # Vérification du SOF suivant
    # ------------------------------------------------------------
    def _payload_flatness(self, iq, start):
        """Dispersion complexe du payload d'une trame dummy S2.

        Les 36 slots d'une dummy sont non modulés : le symbole est
        constant.  Une charge utile QPSK normale a une dispersion
        complexe de l'ordre de l'amplitude du signal.  Ce critère sert
        de repli lorsque la dummy est la dernière trame du fichier et
        qu'aucun SOF suivant ne permet de vérifier la longueur 3330.
        """
        lo = int(start) + HEADER_LEN
        hi = min(int(iq.size), int(start) + int(DUMMY_FRAME_LEN))
        if hi - lo < 100:
            return float("nan")
        payload = iq[lo:hi]
        mean_abs = float(np.mean(np.abs(payload)))
        if mean_abs <= 1e-12:
            return float("inf")
        return float(np.std(payload) / mean_abs)

    def _verify_next_sof(self, iq, start, expected_length, pn):
        """Cherche un SOF à start + expected_length (± tolérance)."""
        if expected_length is None:
            return False
        target = start + expected_length
        if target + SOF_LEN >= len(iq):
            return False

        lo = max(0, target - self.coherence_tol)
        hi = min(len(iq) - SOF_LEN, target + self.coherence_tol)
        if hi <= lo:
            return False

        window = iq[lo:hi + SOF_LEN]
        corr = signal.correlate(window, self.sof_ref, mode="valid")
        if corr.size == 0:
            return False

        threshold = 0.5 * SOF_LEN * np.sqrt(pn)
        return bool(np.max(np.abs(corr)) > threshold)

    # ------------------------------------------------------------
    # Détection principale
    # ------------------------------------------------------------
    def detect(self, iq_float32_bytes=None, iq_complex=None):
        """
        Entrée : bytes (float32 entrelacé) OU ndarray complexe.

        Sortie : (standard, modcod_info, pilots_flag, debug_dict)
            standard    : 'DVB-S2', 'DVB-S2X' ou 'AUTRE'
            modcod_info : nom du MODCOD ou None
            pilots_flag : True si des pilotes sont présents, False sinon,
                          None si aucun en-tête DVB valide n'a été trouvé
            debug       : dict avec métriques et candidats
        """
        if iq_complex is None:
            if iq_float32_bytes is None:
                raise ValueError("fournir iq_float32_bytes ou iq_complex")
            raw = bytes(iq_float32_bytes)
            # Un tampon de taille non multiple de 4 octets doit être tronqué
            # avant l'interprétation en float32 (sinon numpy lève ValueError).
            n_bytes = len(raw) - (len(raw) % 4)
            floats = np.frombuffer(raw[:n_bytes], dtype="<f4")
            if floats.size % 2:
                floats = floats[:-1]
            iq = (
                floats[0::2].astype(np.float64)
                + 1j * floats[1::2].astype(np.float64)
            )
        else:
            iq = np.asarray(iq_complex, dtype=np.complex128).ravel()

        debug = {
            "reason": None,
            "n_candidates": 0,
            "best": None,
            "candidates": [],
        }

        if len(iq) < HEADER_LEN:
            debug["reason"] = "flux trop court"
            return "AUTRE", None, None, debug

        candidates = self._find_sof_candidates(iq)
        debug["n_candidates"] = len(candidates)
        if not candidates:
            debug["reason"] = "aucun pic de corrélation SOF"
            return "AUTRE", None, None, debug

        best = None  # (score, standard, key, metric, start, peak, next_ok)

        for start, sof_corr in candidates:
            if start + HEADER_LEN > len(iq):
                continue

            peak = float(np.abs(sof_corr))
            pn = self._estimate_noise_power(iq, start)
            threshold_sof = self._threshold(SOF_LEN, pn)

            pls_symbols = iq[start + SOF_LEN:start + HEADER_LEN]
            (metric, margin, std_key, key,
             rotation) = self._decode_pls(pls_symbols, sof_corr)
            dummy_info = self._decode_dummy_pls(pls_symbols)
            dummy_pls = bool(
                dummy_info["metric"] >= DUMMY_PLS_METRIC_MIN
            )

            # Exigence adaptative : un pic SOF faible doit être compensé
            # par un PLS plus net. Le PLS reste le juge final.  Pour une
            # trame dummy, la métrique de référence est celle du mot PLS
            # dummy, qui peut être plus fiable que le décodage standard
            # lorsque la rotation absolue est décalée.
            required = self.rm_metric_ratio
            if peak < threshold_sof:
                required = min(0.90, self.rm_metric_ratio + 0.10)
            effective_metric = (
                dummy_info["metric"] if dummy_pls else metric
            )
            if effective_metric < required:
                debug["candidates"].append({
                    "start": start, "peak": peak,
                    "threshold_sof": threshold_sof,
                    "metric": metric, "margin": margin,
                    "dummy_metric": dummy_info["metric"],
                    "dummy_pls": dummy_pls,
                    "standard": std_key,
                    "key": key, "rotation": rotation,
                    "accepted": False,
                })
                continue

            if dummy_pls:
                # PLS=0 : trame dummy, identique en DVB-S2 et DVB-S2X.
                # On conserve la norme déjà décodée (le saut de phase
                # PLS distingue S2X) et on force la clé dummy ; on adopte
                # la métrique de la meilleure rotation.
                if std_key == "S2X":
                    key = (0, 0)
                else:
                    std_key = "S2"
                    key = (S2_DUMMY_MODCOD, 0, 0)
                rotation = int(dummy_info["rotation"])
                margin = float(dummy_info["margin"])
                metric = float(dummy_info["metric"])

            standard, modcod_key, pilots, fec_type = self._describe(
                std_key, key
            )
            expected_len = frame_length(
                std_key, modcod_key, pilots, fec_type
            )
            # Trame dummy DVB-S2 : MODCOD 0D (PLS 0), FECFRAME normal,
            # sans pilotes.  EN 302 307-1 Table 12 réserve explicitement
            # MODCOD 0D à la dummy : aucune ambiguïté avec QPSK 1/4 (1D).
            dummy = False
            frame_type = "normal"
            payload_flatness = float("nan")
            if std_key == "S2" and key == (S2_DUMMY_MODCOD, 0, 0):
                payload_flatness = self._payload_flatness(iq, start)
                dummy = True
                frame_type = "dummy"
                expected_len = int(DUMMY_FRAME_LEN)
            elif std_key == "S2X" and key == (0, 0):
                # En DVB-S2X, PLS 0 est aussi le code dédié des trames
                # dummy conventionnelles.
                payload_flatness = self._payload_flatness(iq, start)
                dummy = True
                frame_type = "dummy"
                expected_len = int(DUMMY_FRAME_LEN)
            next_ok = self._verify_next_sof(iq, start, expected_len, pn)

            # Une trame normale doit rester représentative d'un flux
            # mixte : on pénalise légèrement les dummies à métrique
            # presque égale.
            score = (
                metric
                + (0.01 if next_ok else 0.0)
                - (DUMMY_SCORE_PENALTY if dummy else 0.0)
            )
            candidate_name = (
                "DUMMY" if dummy
                else self._modcod_name(standard, modcod_key)
            )
            debug["candidates"].append({
                "start": start, "peak": peak,
                "threshold_sof": threshold_sof,
                "metric": metric, "margin": margin,
                "dummy_metric": float(dummy_info["metric"]),
                "dummy_pls": bool(dummy_pls),
                "standard": std_key,
                "standard_name": standard,
                "key": key, "rotation": rotation,
                "dummy": bool(dummy), "frame_type": frame_type,
                "fec_type": ("DUMMY" if dummy else fec_type),
                "pilots": bool(pilots),
                "payload_flatness": float(payload_flatness),
                "name": candidate_name,
                "expected_frame_len": expected_len,
                "next_sof": next_ok, "accepted": True,
            })

            if best is None or score > best[0]:
                best = (
                    score, standard, modcod_key, pilots, fec_type,
                    expected_len, metric, start, peak, rotation, next_ok,
                    dummy, frame_type,
                )

        # Inventaire des MODCOD réellement décodés dans le flux : VCM/ACM
        # (plusieurs MODCOD) et trames dummy (nom "DUMMY").  Les doublons
        # sont comptés pour distinguer un MODCOD majoritaire d'un candidat
        # isolé, mais tous les noms acceptés restent publiés.
        accepted = [
            c for c in debug["candidates"] if c.get("accepted")
        ]
        counts: dict[str, int] = {}
        for candidate in accepted:
            name = str(candidate.get("name") or "?")
            counts[name] = counts.get(name, 0) + 1
        ordered_counts = sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
        debug["modcod_list"] = [name for name, _ in ordered_counts]
        debug["modcod_counts"] = {
            name: int(count) for name, count in ordered_counts
        }
        debug["n_pls_accepted"] = int(len(accepted))

        # Liste des trames individuelles : un enregistrement par SOF
        # accepté, trié par position dans le flux.  C'est la source du
        # fichier JSON par porteuse (index SOF, longueur totale, MODCOD,
        # type de trame, pilotes).
        frames = []
        seen_starts = set()
        for candidate in sorted(
            accepted, key=lambda item: int(item.get("start", 0))
        ):
            start = int(candidate.get("start", 0))
            if start in seen_starts:
                continue
            seen_starts.add(start)
            frame_len = candidate.get("expected_frame_len")
            frames.append({
                "sof_symbol_index": start,
                "frame_len_symbols": (
                    int(frame_len) if frame_len is not None else None
                ),
                "modcod": str(candidate.get("name") or "?"),
                "frame_type": str(
                    candidate.get("frame_type") or "normal"
                ),
                "fec_type": candidate.get("fec_type"),
                "pilots": bool(candidate.get("pilots")),
                "dummy": bool(candidate.get("dummy")),
                "standard": (
                    candidate.get("standard_name")
                    or candidate.get("standard")
                ),
            })
        debug["frames"] = frames
        n_dummy_frames = sum(
            1 for frame in frames if frame.get("dummy")
        )
        debug["n_frames"] = int(len(frames))
        debug["n_dummy_frames"] = int(n_dummy_frames)
        debug["dummy_frame_ratio"] = (
            float(n_dummy_frames) / float(len(frames)) if frames else None
        )

        # PLS majoritaire : on ignore les trames dummy, qui ne portent pas
        # de MODCOD de charge utile.  Si le flux n'est composé que de
        # dummy, le majoritaire est "DUMMY".
        non_dummy = [c for c in accepted if not c.get("dummy")]
        non_dummy_counts: dict[str, int] = {}
        first_start: dict[str, int] = {}
        for candidate in non_dummy:
            name = str(candidate.get("name") or "?")
            non_dummy_counts[name] = non_dummy_counts.get(name, 0) + 1
            first_start.setdefault(
                name, int(candidate.get("start", 0))
            )
        # À nombre de trames égal, le premier MODCOD rencontré dans le flux
        # est retenu comme majoritaire (plutôt qu'un ordre alphabétique).
        ordered_non_dummy = sorted(
            non_dummy_counts.items(),
            key=lambda item: (
                -item[1], first_start.get(item[0], 0), item[0]
            ),
        )
        if ordered_non_dummy:
            majority_name = ordered_non_dummy[0][0]
            majority_frames = [
                c for c in non_dummy
                if str(c.get("name") or "?") == majority_name
            ]
        elif accepted:
            majority_name = "DUMMY"
            majority_frames = [
                c for c in accepted if c.get("dummy")
            ]
        else:
            majority_name = None
            majority_frames = []

        def _most_common(values):
            """Valeur la plus fréquente, None si la liste est vide."""
            if not values:
                return None
            counts_local: dict[Any, int] = {}
            for value in values:
                counts_local[value] = counts_local.get(value, 0) + 1
            return sorted(
                counts_local.items(), key=lambda item: (-item[1], str(item[0]))
            )[0][0]

        majority_frame_type = _most_common([
            str(c.get("frame_type") or "normal") for c in majority_frames
        ])
        majority_fec_type = _most_common([
            c.get("fec_type") for c in majority_frames
        ])
        majority_pilots = _most_common([
            bool(c.get("pilots")) for c in majority_frames
        ])
        majority_standard = _most_common([
            c.get("standard_name") for c in majority_frames
        ])
        # Le PLS dummy (PLS=0) est commun aux deux normes : on aligne
        # l'étiquette de norme des trames dummy sur celle du flux.
        if majority_standard:
            for frame in debug["frames"]:
                if frame.get("dummy"):
                    frame["standard"] = majority_standard
        debug["majority_pls"] = {
            "modcod": majority_name,
            "count": int(
                non_dummy_counts.get(majority_name, 0)
                if majority_name is not None else 0
            ) or int(len(majority_frames)),
            "standard": majority_standard,
            "frame_type": majority_frame_type,
            "fec_type": majority_fec_type,
            "pilots": majority_pilots,
        }
        debug["dummy_present"] = bool(any(
            c.get("dummy") for c in accepted
        ))
        # MULTI ne compte que les PLS de charge utile : une trame dummy
        # en plus d'un PLS unique ne rend pas le flux multi-PLS.
        debug["multi_pls"] = bool(len(ordered_non_dummy) > 1)

        if best is None:
            debug["reason"] = "aucun PLS valide"
            return "AUTRE", None, None, debug

        (_score, standard, modcod_key, pilots, fec_type,
         expected_frame_len, metric, start, peak, rotation,
         next_ok, dummy, frame_type) = best
        name = (
            "DUMMY" if dummy
            else self._modcod_name(standard, modcod_key)
        )
        debug["best"] = {
            "standard": standard,
            "modcod": modcod_key,
            "name": name,
            "pilots": pilots,
            "fec_type": fec_type,
            "dummy": bool(dummy),
            "frame_type": frame_type,
            "expected_frame_len": expected_frame_len,
            "metric": metric,
            "start": start,
            "peak": peak,
            "rotation": rotation,
            "next_sof": next_ok,
        }
        return standard, name, bool(pilots), debug

    @staticmethod
    def _describe(std_key, key):
        """Décompose la clé de codebook en paramètres exploitables."""
        if std_key == "S2":
            modcod, short, pilots = key
            fec_type = "SHORT" if short else "NORMAL"
            if int(modcod) == S2_DUMMY_MODCOD:
                fec_type = "DUMMY"
            return "DVB-S2", modcod, pilots, fec_type
        pls_no_pilots, pilots = key
        if int(pls_no_pilots) == 0:
            return "DVB-S2X", 0, pilots, "DUMMY"
        fec_type = S2X_MODCOD_TABLE.get(
            pls_no_pilots, (None, None, "NORMAL")
        )[2]
        return "DVB-S2X", pls_no_pilots, pilots, fec_type

    @staticmethod
    def _modcod_name(standard, modcod_key):
        if standard == "DVB-S2":
            if int(modcod_key) == S2_DUMMY_MODCOD:
                return "DUMMY"
            return S2_MODCOD_TABLE.get(
                modcod_key, (f"MODCOD {modcod_key}", 0)
            )[0]
        if int(modcod_key) == 0:
            return "DUMMY"
        return S2X_MODCOD_TABLE.get(
            modcod_key, (f"PLS {modcod_key}", 0, "NORMAL")
        )[0]
