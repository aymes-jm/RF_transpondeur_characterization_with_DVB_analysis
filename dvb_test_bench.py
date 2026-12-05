"""
Banc de test du détecteur DVB-S2 / DVB-S2X.

Matrice de confusion complète : une classe par codeur
  - un MODCOD DVB-S2 (28 classes),
  - une valeur PLS DVB-S2X (55 classes, normale ou courte),
  - la classe AUTRE (bruit, QPSK aléatoire, trames corrompues).

Trois tests par classe.
"""

import csv
import sys
import time

import numpy as np

from simulator import DVB_Simulator
from detector import DVB_Detector
from dvb_tables import S2_MODCOD_TABLE, S2X_MODCOD_TABLE


N_TESTS_PER_CLASS = 3

# SNR de test (dB) pour chacun des trois profils.
# Variable globale isolée : modifier ce tuple suffit à changer les
# conditions de bruit de l'ensemble du banc de test.
TEST_SNR_DB = (10.0, 2.0, -2.0)
assert len(TEST_SNR_DB) == N_TESTS_PER_CLASS

# Profils : (snr_db, pilots, frame_type, start_offset)
# La rotation k*pi/2 est affectée cycliquement par classe pour couvrir les
# quatre hypothèses sur l'ensemble du banc.
TEST_PROFILES = [
    (TEST_SNR_DB[0], 0, 'NORMAL',   0),
    (TEST_SNR_DB[1], 1, 'SHORT',   37),
    (TEST_SNR_DB[2], 0, 'NORMAL', 101),
]
assert len(TEST_PROFILES) == N_TESTS_PER_CLASS

AUTRE_CLASS = ('AUTRE', None)

# Une classe = (norme, valeur) ; valeur = MODCOD S2 ou PLS S2X.
S2_CLASSES = [('DVB-S2', m) for m in sorted(S2_MODCOD_TABLE)]
S2X_CLASSES = [('DVB-S2X', p) for p in sorted(S2X_MODCOD_TABLE)]
ALL_CLASSES = S2_CLASSES + S2X_CLASSES + [AUTRE_CLASS]


# ============================================================
# Identifiants et libellés des classes
# ============================================================

def class_id(cls):
    std, val = cls
    if std == 'AUTRE':
        return 'AUTRE'
    if std == 'DVB-S2':
        return f'S2-{val:02d}'
    return f'X-{val:03d}'


def class_name(cls):
    std, val = cls
    if std == 'AUTRE':
        return 'AUTRE'
    if std == 'DVB-S2':
        return f'DVB-S2 {val:02d} {S2_MODCOD_TABLE[val][0]}'
    name, _, ftype = S2X_MODCOD_TABLE[val]
    return f'DVB-S2X {val} {name} [{ftype}]'


# ============================================================
# Jeu de test
# ============================================================

def build_test_cases():
    """
    Retourne la liste des cas de test.
    Chaque cas = { 'label', 'kind', 'params', 'class', 'profile_idx' }.
    """
    cases = []

    for cls_index, cls in enumerate(ALL_CLASSES):
        std, val = cls

        if cls == AUTRE_CLASS:
            # Trois tests AUTRE : bruit, QPSK aléatoire, trames corrompues.
            specs = [
                {'kind': 'noise'},
                {'kind': 'random_qpsk'},
                {
                    'kind': 'broken',
                    'mode': 'all_broken',
                    'standard': 'S2',
                    'modcod': 3,
                    'pilots': 1,
                },
            ]
            for p_idx, spec in enumerate(specs):
                snr, _, _, off = TEST_PROFILES[p_idx]
                params = {
                    'snr_db': snr,
                    'rotation_steps': (cls_index + p_idx) % 4,
                    'start_offset': off,
                }
                params.update(spec)
                cases.append({
                    'label': 'AUTRE',
                    'kind': spec['kind'],
                    'params': params,
                    'class': AUTRE_CLASS,
                    'profile_idx': p_idx,
                })
            continue

        for p_idx in range(N_TESTS_PER_CLASS):
            snr, pilots, ftype, off = TEST_PROFILES[p_idx]
            params = {
                'standard': 'S2' if std == 'DVB-S2' else 'S2X',
                'modcod': val,
                'pilots': pilots,
                'frame_type': ftype,
                'snr_db': snr,
                'rotation_steps': (cls_index + p_idx) % 4,
                'start_offset': off,
            }
            cases.append({
                'label': std,
                'kind': 's2' if std == 'DVB-S2' else 's2x',
                'params': params,
                'class': cls,
                'profile_idx': p_idx,
            })

    return cases


# ============================================================
# Génération des signaux
# ============================================================

def _random_qpsk(rng, n):
    bits = rng.integers(0, 2, 2 * n)
    return (
        (1 - 2 * bits[0::2]) + 1j * (1 - 2 * bits[1::2])
    ) / np.sqrt(2)


def _noise(rng, n):
    return np.sqrt(0.5) * (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    )


def generate_signal(case, seed):
    kind = case['kind']
    params = case['params']
    rng = np.random.default_rng(seed)
    rotation = np.exp(
        1j * params.get('rotation_steps', 0) * np.pi / 2.0
    )
    offset = int(params.get('start_offset', 0))

    if kind == 'noise':
        core = _noise(rng, 2000)

    elif kind == 'random_qpsk':
        core = _random_qpsk(rng, 2000)

    elif kind in ('s2', 's2x'):
        standard = params['standard']
        frame_type = params['frame_type']
        # Pour DVB-S2X, le type de FECFRAME est imposé par la Table 17a.
        if standard == 'S2X':
            frame_type = S2X_MODCOD_TABLE[params['modcod']][2]
        sim = DVB_Simulator(snr_db=params['snr_db'], seed=seed)
        core = sim.generate_stream(
            n_frames=3,
            standard=standard,
            modcod=params['modcod'],
            pilots=params['pilots'],
            frame_type=frame_type,
        )

    elif kind == 'broken':
        sim = DVB_Simulator(snr_db=params['snr_db'], seed=seed)
        frames = [
            sim.generate_frame(
                standard=params['standard'],
                modcod=params['modcod'],
                pilots=params['pilots'],
                frame_type='NORMAL',
            )
            for _ in range(3)
        ]
        mode = params['mode']
        if mode == 'all_broken':
            # Une corruption différente par trame : PLS bruité, SOF bruité,
            # puis en-tête tronqué. Le flux complet doit rester non-DVB.
            frames[0][26:90] = _noise(rng, 64)
            frames[1][0:26] = _noise(rng, 26)
            core = np.concatenate([frames[0], frames[1], frames[2][:50]])
        elif mode == 'pls_garbage':
            for frame in frames:
                frame[26:90] = _noise(rng, 64)
            core = np.concatenate(frames)
        elif mode == 'sof_garbage':
            for frame in frames:
                frame[0:26] = _noise(rng, 26)
            core = np.concatenate(frames)
        elif mode == 'truncated_header':
            core = frames[0][:50]
        else:
            raise ValueError(f"mode de corruption inconnu : {mode}")

    else:
        raise ValueError(f"kind inconnu : {kind}")

    # Préfixe arbitraire : le fichier ne démarre pas forcément sur un SOF.
    if offset > 0:
        core = np.concatenate([_random_qpsk(rng, offset), core])

    return rotation * core


# ============================================================
# Classe prédite
# ============================================================

def predicted_class(pred, debug):
    """Convertit la sortie du détecteur en classe (norme, valeur)."""
    if pred == 'AUTRE' or not debug.get('best'):
        return AUTRE_CLASS

    best = debug['best']
    val = best.get('modcod')
    if isinstance(val, tuple):
        val = val[0]
    if pred == 'DVB-S2':
        return ('DVB-S2', int(val))
    if pred == 'DVB-S2X':
        return ('DVB-S2X', int(val))
    return AUTRE_CLASS


# ============================================================
# Matrice de confusion et métriques
# ============================================================

def compute_confusion(results):
    cm = {c: {d: 0 for d in ALL_CLASSES} for c in ALL_CLASSES}
    for r in results:
        true_cls = r['true_class']
        pred_cls = r['pred_class']
        if pred_cls not in cm:
            pred_cls = AUTRE_CLASS
        cm[true_cls][pred_cls] += 1
    return cm


def standard_confusion(results):
    groups = ['DVB-S2', 'DVB-S2X', 'AUTRE']
    cm = {g: {h: 0 for h in groups} for g in groups}
    for r in results:
        cm[r['true_class'][0]][r['pred_class'][0]] += 1
    return groups, cm


# ============================================================
# Affichage
# ============================================================

def print_full_matrix(classes, cm):
    n = len(classes)
    print(f"\n=== Matrice de confusion complète ({n} classes) ===")
    print("Lignes = vérité, colonnes = détecté. '.' signifie 0.")
    print("\nIndex  Classe")
    for i, cls in enumerate(classes):
        print(f"{i:5d}  {class_name(cls)}")

    print("\n" + " " * 18 + f"Colonnes 0..{n - 1}")
    print(" " * 18 + "".join(str((i // 10) % 10) for i in range(n)))
    print(" " * 18 + "".join(str(i % 10) for i in range(n)))
    for true_cls in classes:
        cells = "".join(
            "." if cm[true_cls][pred_cls] == 0
            else str(cm[true_cls][pred_cls])
            for pred_cls in classes
        )
        print(f"{class_id(true_cls):<18}{cells}")


def print_standard_summary(results):
    groups, cm = standard_confusion(results)
    print("\n=== Matrice de confusion par norme ===")
    header = f"{'':15}" + "".join(f"{g:>12}" for g in groups) + f"{'Total':>10}"
    print(header)
    print("-" * len(header))
    for g in groups:
        row = f"{g:15}" + "".join(f"{cm[g][h]:>12}" for h in groups)
        row += f"{sum(cm[g].values()):>10}"
        print(row)
    print("-" * len(header))
    footer = f"{'Total':15}"
    for h in groups:
        footer += f"{sum(cm[g][h] for g in groups):>12}"
    footer += f"{sum(sum(cm[g].values()) for g in groups):>10}"
    print(footer)

    print("\n=== Métriques par norme ===")
    print(f"{'Classe':15}{'Précision':>12}{'Rappel':>12}{'F1':>12}{'Support':>10}")
    print("-" * 61)
    for g in groups:
        tp = cm[g][g]
        fp = sum(cm[h][g] for h in groups if h != g)
        fn = sum(cm[g][h] for h in groups if h != g)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        print(f"{g:15}{precision:>12.3f}{recall:>12.3f}"
              f"{f1:>12.3f}{tp + fn:>10}")


def print_offdiagonal(classes, cm):
    errors = [
        (true_cls, pred_cls, cm[true_cls][pred_cls])
        for true_cls in classes
        for pred_cls in classes
        if true_cls != pred_cls and cm[true_cls][pred_cls]
    ]
    print("\n=== Confusions hors diagonale ===")
    if not errors:
        print("Aucune.")
    else:
        for true_cls, pred_cls, count in errors:
            print(f"{class_name(true_cls)} -> {class_name(pred_cls)} : {count}")


def print_class_summary(classes, cm):
    bad = []
    for cls in classes:
        total = sum(cm[cls].values())
        correct = cm[cls][cls]
        if correct != total:
            bad.append((cls, correct, total))
    print("\n=== Bilan par classe ===")
    if not bad:
        print(f"Toutes les classes sont parfaitement identifiées "
              f"({len(classes)}/{len(classes)}).")
    else:
        for cls, correct, total in bad:
            print(f"{class_name(cls):55} {correct}/{total}")


def print_pilots_summary(results):
    total = 0
    ok = 0
    for r in results:
        if r['kind'] not in ('s2', 's2x') or r['pred'] == 'AUTRE':
            continue
        total += 1
        if r['pilots_flag'] == bool(r['params']['pilots']):
            ok += 1
    if total:
        print(f"\n=== Flag pilotes ===\n"
              f"Corrects : {ok}/{total} ({100.0 * ok / total:.1f} %)")


# ============================================================
# Programme principal
# ============================================================

def run_tests(save_csv=None, verbose=True):
    cases = build_test_cases()
    detector = DVB_Detector(pfa=1e-6)

    results = []
    t0 = time.time()

    for idx, case in enumerate(cases):
        iq = generate_signal(case, seed=10000 + idx)
        pred, modcod_info, pilots_flag, debug = detector.detect(
            iq_complex=iq
        )
        pred_cls = predicted_class(pred, debug)

        results.append({
            'idx': idx,
            'kind': case['kind'],
            'params': case['params'],
            'true_class': case['class'],
            'pred_class': pred_cls,
            'pred': pred,
            'modcod': modcod_info,
            'pilots_flag': pilots_flag,
        })

        if verbose:
            status = "OK " if pred_cls == case['class'] else "KO "
            p = case['params']
            print(f"[{idx:03d}] {status} "
                  f"attendu={class_id(case['class']):7s} "
                  f"détecté={class_id(pred_cls):7s} "
                  f"modcod={str(modcod_info):14s} "
                  f"pilotes={str(pilots_flag):5s} "
                  f"rot={p.get('rotation_steps')} "
                  f"offset={p.get('start_offset')} "
                  f"snr={p.get('snr_db')}")

    elapsed = time.time() - t0
    cm = compute_confusion(results)

    print_full_matrix(ALL_CLASSES, cm)
    print_standard_summary(results)
    print_offdiagonal(ALL_CLASSES, cm)
    print_class_summary(ALL_CLASSES, cm)
    print_pilots_summary(results)

    correct = sum(
        1 for r in results if r['true_class'] == r['pred_class']
    )
    print(f"\nAccuracy globale : {correct}/{len(results)} "
          f"= {correct / len(results):.3f}")
    print(f"Durée totale : {elapsed:.2f} s pour {len(cases)} cas "
          f"({1000 * elapsed / len(cases):.1f} ms/cas)")

    if save_csv:
        save_results_csv(save_csv, ALL_CLASSES, cm, results)
        print(f"\nRésultats exportés : {save_csv}")

    return results, ALL_CLASSES, cm


def save_results_csv(path, classes, cm, results):
    groups = ['DVB-S2', 'DVB-S2X', 'AUTRE']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)

        w.writerow(['# Matrice de confusion complète'])
        w.writerow(['vrai\\detecte'] + [class_id(c) for c in classes])
        for true_cls in classes:
            w.writerow(
                [class_id(true_cls)]
                + [cm[true_cls][pred_cls] for pred_cls in classes]
            )

        w.writerow([])
        w.writerow(['# Légende'])
        w.writerow(['id', 'classe'])
        for cls in classes:
            w.writerow([class_id(cls), class_name(cls)])

        w.writerow([])
        w.writerow(['# Bilan par norme'])
        w.writerow(['vrai\\detecte'] + groups)
        for g in groups:
            w.writerow(
                [g]
                + [
                    sum(
                        cm[true_cls][pred_cls]
                        for true_cls in classes if true_cls[0] == g
                        for pred_cls in classes if pred_cls[0] == h
                    )
                    for h in groups
                ]
            )

        w.writerow([])
        w.writerow(['# Détails par cas'])
        w.writerow([
            'idx', 'vrai_id', 'vrai_classe', 'detecte_id',
            'detecte_classe', 'modcod_detecte', 'pilotes',
            'pilotes_attendus', 'kind', 'snr_db', 'frame_type',
            'modcod_val', 'rotation', 'start_offset',
        ])
        for r in results:
            true_cls = r['true_class']
            pred_cls = r['pred_class']
            p = r['params']
            w.writerow([
                r['idx'], class_id(true_cls), class_name(true_cls),
                class_id(pred_cls), class_name(pred_cls),
                r['modcod'], r['pilots_flag'],
                bool(p.get('pilots', False)), r['kind'],
                p.get('snr_db', ''), p.get('frame_type', ''),
                p.get('modcod', ''), p.get('rotation_steps', ''),
                p.get('start_offset', ''),
            ])


if __name__ == "__main__":
    csv_out = sys.argv[1] if len(sys.argv) > 1 else None
    run_tests(save_csv=csv_out, verbose=True)
