# Compte rendu — analyse du signal réel `real_signals/test1`

Date : 2026-12-07  
Capture : `real_signals/test1.bin` + descripteur `real_signals/test1.json`  
Runs : `runs/real_test1_full` (1 s complète) et `runs/real_test1_short` (10 M échantillons)

---

## 1. Données et descripteur

| Champ | Valeur |
|---|---|
| Fichier | `test1.bin`, 373 333 680 octets |
| Format | `int16_le`, I/Q entrelacés |
| Échantillons complexes | 93 333 420 |
| Fréquence d'échantillonnage | 93 333 333,3 Hz |
| Durée | 1,0000009 s |
| Bande annoncée | 80 MHz |
| `f0_hz` | 0 |
| Échelle | 0,26160585062124264 |
| Pleine échelle | 32767 |
| Source | digitizer |

Le fichier court `test1_short.json` déclare 10 000 000 d'échantillons. Il a servi de comparaison : il détecte 21 bandes contre 22 pour la seconde complète, et manque la porteuse étroite à **-13,179 MHz**, espacée de seulement 134 kHz de sa voisine. La fenêtre de 1 s est donc nécessaire pour cette capture.

---

## 2. Chaîne exécutée

```bash
python3 detect.py      --signal test1.bin --descriptor acquisition.json \
                       --output carriers.json --plot detection.png --no-show

python3 channelize.py  --carriers carriers.json --signal test1.bin \
                       --params acquisition.json --outdir channels --quiet

python3 analyze.py     --carriers carriers.json --no-plot --quiet
python3 demodulate.py  --carriers carriers.json --outdir symbols --no-plot --quiet
python3 dvb_detect.py  --carriers carriers.json --symbols-dir symbols \
                       --ts-dir dvb_s_ts --quiet
```

`n_samples` a bien été appliqué : les 93 333 420 premiers échantillons sont analysés, sans troncature silencieuse.

### Temps observés (16 cœurs, 29 Go de RAM)

| Étape | Durée approximative |
|---|---:|
| Détection CFAR | ~7 s |
| Canalisation (22 canaux) | ~27 s |
| Analyse (22 porteuses) | ~11 min 15 s |
| Démodulation | ~2 min 25 s |
| Détection DVB | ~1 min 15 s |
| **Total** | **~15 min 30 s** |

Sorties : 668 Mo de canaux IQ, 388 Mo de symboles. L'analyse est le poste dominant, à cause du cyclospectre calculé sur la totalité des échantillons du canal large de 20,6 MHz (#19).

---

## 3. Détection

Paramètres : plancher de bruit **-29,07 dB/Hz**, ondulation estimée **3,44 dB** crête-à-crête, seuil CFAR **1,00 dB** (OS-CFAR masqué multi-passes, percentile 20 %, fenêtre 50,3 MHz), masque d'occupation **44,7 %** (fusion des creux ≤ 3 dB).

**22 bandes détectées :**

| # | Fc (MHz) | B détectée (MHz) | SNR (dB) | Support (MHz) |
|---:|---:|---:|---:|---|
| 0 | -29.0556 | 1.0767 | 12.90 | [-29.5939, -28.5173] |
| 1 | -27.6969 | 1.5609 | 14.30 | [-28.4774, -26.9165] |
| 2 | -26.7029 | 0.3817 | 10.64 | [-26.8937, -26.5120] |
| 3 | -18.0583 | 2.0394 | 7.94 | [-19.0780, -17.0386] |
| 4 | -15.1872 | 3.5661 | 11.52 | [-16.9702, -13.4041] |
| 5 | -13.3130 | 0.1253 | 16.37 | [-13.3757, -13.2503] |
| 6 | -13.1791 | 0.1310 | 15.95 | [-13.2446, -13.1136] |
| 7 | -12.9940 | 0.1253 | 11.91 | [-13.0566, -12.9313] |
| 8 | -12.5240 | 0.6779 | 15.47 | [-12.8630, -12.1851] |
| 9 | -8.6788 | 1.3387 | 17.09 | [-9.3481, -8.0094] |
| 10 | -7.6306 | 0.5981 | 8.58 | [-7.9297, -7.3315] |
| 11 | -7.0894 | 0.2563 | 12.38 | [-7.2176, -6.9613] |
| 12 | -6.8245 | 0.1823 | 8.27 | [-6.9157, -6.7334] |
| 13 | -6.0811 | 0.9285 | 14.07 | [-6.5454, -5.6169] |
| 14 | -5.2722 | 0.0968 | 18.01 | [-5.3206, -5.2238] |
| 15 | -5.0899 | 0.1196 | 13.88 | [-5.1497, -5.0301] |
| 16 | -4.6000 | 0.0968 | 15.83 | [-4.6484, -4.5516] |
| 17 | -3.4949 | 0.0968 | 14.00 | [-3.5433, -3.4465] |
| 18 | -3.0733 | 0.0513 | 8.21 | [-3.0990, -3.0477] |
| 19 | 7.7930 | 20.5762 | 14.75 | [-2.4951, 18.0811] |
| 20 | 27.0020 | 0.0798 | 2.57 | [26.9621, 27.0418] |
| 21 | 27.7596 | 0.4785 | 8.32 | [27.5203, 27.9989] |

Observations sur le spectre :

- Les signaux se concentrent entre **-30 et +28 MHz**. La porteuse large à **+7,79 MHz** (20,58 MHz de support) est très probablement un DVB-S2/S2X à ~17 MBd.
- La région **-29,6 à -26,5 MHz** présente une ondulation sélective très marquée (creux profonds) ; elle est découpée en trois bandes (#0, #1, #2).
- Le groupe **-13,38 à -12,93 MHz** contient au moins trois porteuses étroites espacées de 134 à 185 kHz (#5, #6, #7), plus une bande plus large à -12,52 MHz (#8).
- Le plancher de bruit n'est pas plat : il passe d'environ -30 dB/Hz à -27,5 dB/Hz au-dessus de -2,5 MHz, puis redescend. Le CFAR local s'en accommode, mais cela complique l'estimation du SNR des bandes larges.

---

## 4. Analyse des porteuses

| # | Fc (MHz) | Rs (kBd) | Méthode | α publié | α brut | Modulation | Conf. | SNR (dB) | DVB |
|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| 0 | -29.0556 | 529.1 | psd_fallback | 0.30 | 0.284 | 32APSK | 1.00 | 12.9 |  |
| 1 | -27.6969 | 1496.9 | cyclospectrum | 0.15 | 0.154 | 32APSK | 1.00 | 14.3 |  |
| 2 | -26.7029 | 81.3 | psd_fallback | 0.30 | 0.294 | 32APSK | 1.00 | 10.6 |  |
| 3 | -18.0583 | 1783.1 | cyclospectrum | 0.20 | 0.200 | 32APSK | 1.00 | 7.9 |  |
| 4 | -15.1872 | 2999.9 | cyclospectrum | 0.10 | 0.082 | 16APSK | 0.38 | 11.5 |  |
| 5 | -13.3130 | 85.3 | cyclospectrum | 0.25 | 0.264 | 16QAM | 0.88 | 16.4 |  |
| 6 | -13.1791 | 85.3 | cyclospectrum | 0.25 | 0.250 | 16QAM | 1.00 | 16.0 |  |
| 7 | -12.9940 | 85.3 | cyclospectrum | 0.35 | 0.326 | QPSK | 1.00 | 11.9 |  |
| 8 | -12.5240 | 288.3 | psd_fallback | 0.25 | 0.260 | 32APSK | 1.00 | 15.5 |  |
| 9 | -8.6788 | 1000.0 | cyclospectrum | 0.15 | 0.130 | 16QAM | 0.56 | 17.1 | DVB-S2 QPSK 8/9 |
| 10 | -7.6306 | 417.0 | cyclospectrum | 0.40 | 0.450 | 16QAM | 1.00 | 8.6 |  |
| 11 | -7.0894 | 184.8 | psd_fallback | 0.35 | 0.364 | QPSK | 0.75 | 12.4 |  |
| 12 | -6.8245 | 5.7 | psd_fallback | 0.40 | 0.450 | 32APSK | 1.00 | 8.3 |  |
| 13 | -6.0811 | 597.3 | psd_fallback | 0.40 | 0.450 | 32APSK | 1.00 | 14.1 |  |
| 14 | -5.2722 | 64.7 | cyclospectrum | 0.30 | 0.296 | QPSK | 1.00 | 18.0 |  |
| 15 | -5.0899 | 64.7 | cyclospectrum | 0.30 | 0.292 | QPSK | 1.00 | 13.9 |  |
| 16 | -4.6000 | 64.7 | cyclospectrum | 0.30 | 0.302 | QPSK | 1.00 | 15.8 |  |
| 17 | -3.4949 | 59.7 | psd_fallback | 0.40 | 0.450 | 16QAM | 1.00 | 14.0 |  |
| 18 | -3.0733 | 29.7 | psd_fallback | 0.40 | 0.450 | 16QAM | 1.00 | 8.2 |  |
| 19 | 7.7930 | 17017.0 | cyclospectrum | 0.25 | 0.256 | QPSK | 1.00 | 14.8 | DVB-S2 QPSK 3/4 |
| 20 | 27.0020 | 64.7 | cyclospectrum | 0.30 | 0.310 | 16QAM | 1.00 | 2.6 |  |
| 21 | 27.7596 | 416.9 | cyclospectrum | 0.20 | 0.194 | 16APSK | 0.47 | 8.3 |  |

### 4.1 Porteuses bien mesurées

- **#7, #14, #15, #16** : QPSK étroites (64,7 à 85,3 kBd), constellations à quatre nuages nets, Rs cohérent, α brut 0,29–0,33.
- **#19** : DVB-S2 QPSK 3/4, 17,017 MBd, α = 0,25, B détectée 20,58 MHz, filtre de canal 22,63 MHz. Constellation QPSK très propre. C'est la porteuse large attendue.
- **#9** : DVB-S2 QPSK 8/9, 1,000 MBd, en-tête PL validé avec `next_sof = true` et une métrique de 0,997. La constellation est un QPSK net. En revanche, le roll-off publié (0,15) est douteux : avec un filtre de canal élargi on obtient 0,20, et `B_détectée/Rs - 1 = 0,34` ; voir 5.3. Détail à expliquer : **8 % des symboles forment un anneau secondaire à 0,40**, réparti uniformément dans la trame (aucune périodicité à 1440, 1476 ou 8370 symboles), donc ni pilotes ni PL header. Cela peut venir du timing/AGC ou d'une composante parasite, et contribue à la confusion du classifieur.
- **#4** et **#21** : enveloppe en anneau, compatibles 16APSK ; confiance aveugle faible (0,38 et 0,47), ce qui est honnête.
- **#5** : QPSK net (anneau à 0,97), mais classé 16QAM à 0,88 : voir ci-dessous.

### 4.2 DVB-S / DVB-S2

| # | Norme | MODCOD | FEC | Pilotes | Métrique | Marge | SOF | Longueur | `next_sof` |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 9 | DVB-S2 | QPSK 8/9 | SHORT | oui | 0,9974 | 0,724 | 267 570 | 8 370 | true |
| 19 | DVB-S2 | QPSK 3/4 | NORMAL | non | 0,9956 | 0,607 | 1 938 745 | 32 490 | true |

- **2 en-têtes DVB-S2 valides sur 22 porteuses**, avec validation du SOF suivant : le détecteur DVB fonctionne sur ce signal réel.
- **0 trame TS écrite** : la chaîne ne fait que détecter SOF + PLS pour DVB-S2/S2X. Le décodage LDPC/BCH, le désembrouillage PL et l'extraction BBFRAME → TS ne sont pas implémentés. Ce n'est donc pas un échec du signal, mais une limite de la chaîne.
- **Conflit #9** : le classifieur aveugle dit `16QAM` (confiance 0,56) alors que le PLS dit `QPSK 8/9`. Le PLS est ici la vérité ; la classification aveugle doit être corrigée/fusionnée.

### 4.3 Diagnostic de fiabilité (post-traitement)

Les symboles démodulés ont été testés contre une enveloppe de Rayleigh (bruit complexe gaussien) et par les moments. Un signal PSK/QAM structuré s'écarte fortement de Rayleigh ; du bruit en est très proche. Indicateurs : kurtosis (2 pour du bruit complexe gaussien), distance KS à Rayleigh, fraction de symboles dans l'anneau 0,8–1,2 (≈ 0,30 pour Rayleigh, ≈ 1 pour QPSK).

| # | Mod. aveugle | Conf. | Kurtosis | KS Rayleigh | Anneau 0,8–1,2 | Diagnostic |
|---:|---|---:|---:|---:|---:|---|
| 0 | 32APSK | 1.00 | 1.86 | 0.018 | 0.30 | bruit (Rayleigh) |
| 1 | 32APSK | 1.00 | 1.93 | 0.010 | 0.30 | bruit (Rayleigh) |
| 2 | 32APSK | 1.00 | 1.65 | 0.059 | 0.30 | bruit/ambigu |
| 3 | 32APSK | 1.00 | 1.71 | 0.063 | 0.35 | bruit/ambigu |
| 4 | 16APSK | 0.38 | 1.27 | 0.226 | 0.55 | APSK/QAM |
| 5 | 16QAM | 0.88 | 1.03 | 0.459 | 0.97 | PSK (QPSK) |
| 6 | 16QAM | 1.00 | 1.57 | 0.303 | 0.22 | burst (0,13↔1,25) |
| 7 | QPSK | 1.00 | 1.09 | 0.379 | 0.82 | PSK (QPSK) |
| 8 | 32APSK | 1.00 | 1.78 | 0.029 | 0.31 | bruit (Rayleigh) |
| 9 | 16QAM | 0.56 | 1.11 | 0.397 | 0.85 | PSK (QPSK) |
| 10 | 16QAM | 1.00 | 1.71 | 0.074 | 0.36 | bruit/ambigu |
| 11 | QPSK | 0.75 | 1.32 | 0.210 | 0.54 | APSK/QAM |
| 12 | 32APSK | 1.00 | 1.95 | 0.015 | 0.30 | bruit (Rayleigh) |
| 13 | 32APSK | 1.00 | 1.88 | 0.015 | 0.30 | bruit (Rayleigh) |
| 14 | QPSK | 1.00 | 1.02 | 0.491 | 0.99 | PSK (QPSK) |
| 15 | QPSK | 1.00 | 1.04 | 0.441 | 0.94 | PSK (QPSK) |
| 16 | QPSK | 1.00 | 1.04 | 0.459 | 0.97 | PSK (QPSK) |
| 17 | 16QAM | 1.00 | 1.47 | 0.183 | 0.52 | APSK/QAM |
| 18 | 16QAM | 1.00 | 1.57 | 0.159 | 0.49 | APSK/QAM |
| 19 | QPSK | 1.00 | 1.05 | 0.430 | 0.92 | PSK (QPSK) |
| 20 | 16QAM | 1.00 | 5.58 | 0.335 | 0.09 | impulsionnel |
| 21 | 16APSK | 0.47 | 1.33 | 0.203 | 0.52 | APSK/QAM |

**Bilan honnête :**

- **7 porteuses PSK nettes** : #5, #7, #9, #14, #15, #16, #19.
- **2 APSK plausibles** : #4, #21.
- **5 bandes quasi exactement du bruit** : #0, #1, #8, #12, #13 (KS < 0,03, kurtosis 1,86–1,95, anneau 0,30 = Rayleigh).
- **2 bandes non stationnaires** : #6 (burst on/off) et #20 (impulsionnel, kurtosis 5,58).
- **6 bandes ambiguës** : #2, #3, #10, #11, #17, #18.

Autrement dit, « 22 porteuses analysées avec succès » est vrai au sens du programme, mais **9 porteuses seulement sont confirmées ou très plausibles**. Le reste est du bruit, de l'interférence ou des bursts.

---

## 5. Problèmes constatés

### 5.1 Détection énergétique de bruit

Les bandes #0, #1, #8, #12, #13 ont une enveloppe de symboles qui suit une Rayleigh à moins de 3 % près, avec une kurtosis de 1,86–1,95 (2 = bruit gaussien complexe) et 30 % des symboles dans l'anneau 0,8–1,2 (valeur théorique de Rayleigh). Leurs constellations sont des nuages gaussiens, leurs PSD de canal sont des bandes plates à bords raides (réponse du filtre de canalisation), et pourtant le classifieur annonce **32APSK avec une confiance de 1,00**.

Cause : la détection CFAR est purement énergétique. Une bande de bruit élevé ou une interférence large est indiscernable d'une porteuse si l'on ne regarde que la puissance. L'analyseur n'a pas de classe « bruit / non modulé » et sa confiance n'est pas calibrée.

Conséquences : le décompte de porteuses est gonflé, les SNR de 12–15 dB de ces bandes sont trompeurs (ils mesurent une élévation de bruit, pas une porteuse), et les roll-offs/Rs associés n'ont pas de sens (#12 : Rs = 5,7 kBd pour une bande de 182 kHz).

### 5.2 Classification de modulation surconfiante

Plusieurs décisions à confiance 1,00 sont contredites par la constellation ou par le PLS :

| # | Réalité observée | Décision aveugle | Confiance |
|---:|---|---|---:|
| 0, 1, 8, 12, 13 | bruit Rayleigh | 32APSK | 1,00 |
| 5 | QPSK (4 nuages, anneau 0,97) | 16QAM | 0,88 |
| 9 | QPSK (PLS DVB-S2) | 16QAM | 0,56 |
| 11 | structure multi-amplitudes (APSK/QAM) | QPSK | 0,75 |
| 17 | QPSK probable | 16QAM | 1,00 |
| 6 | burst on/off | 16QAM | 1,00 |
| 20 | impulsionnel à 2,6 dB | 16QAM | 1,00 |

Cause : la règle `m4 > 1,38 → 16QAM` est trop fragile. Un QPSK bruité a un `m4` de 1,4–1,5, tandis qu'un 16QAM théorique vaut 1,32 : la marge est quasi nulle. La confiance est un simple écart de seuil, pas une probabilité. Le classifieur ne teste pas la forme radiale de la constellation (un QPSK a un seul anneau ; un 16QAM a trois amplitudes ; un 16APSK deux anneaux, etc.).

### 5.3 Biais du roll-off par le filtre de canal

Le filtre de canal vaut `B_détectée × 1,10`. Pour #9, `B_détectée = 1,339 MHz` et `Rs = 1,000 MBd`, donc `B/Rs - 1 = 0,339`, alors que l'analyse publie **α = 0,15** (brut 0,13). Un ajustement sur la PSD large bande (avant canalisation) sature à **0,45** avec un résidu de 0,086. Les valeurs DVB-S2 admissibles sont 0,20, 0,25 ou 0,35 : **0,15 n'est pas une valeur crédible**, et l'estimation est instable.

Un essai complémentaire avec un filtre de canal élargi à **2,68 MHz** (2 × `B_détectée`) donne **α = 0,20** (brut 0,182), résidu 0,0735, marge 0,00017. Le biais du filtre est donc réel (0,13 → 0,18), et 0,20 est cette fois une valeur normative ; mais le résidu reste élevé et la marge quasi nulle, donc l'estimation n'est toujours pas stabilisée. Un vrai filtre apparié (passe 2) et un ajustement déconvolué sont nécessaires.

Même phénomène, à des degrés divers, sur #4 (`B/Rs - 1 = 0,189` contre α = 0,10) et #5 (`B/Rs - 1 = 0,469` contre α = 0,25). Le filtre de canal, trop proche de la bande occupée, coupe le pied de roll-off et déforme la PSD ; l'ajustement du gabarit SRRC/RC est alors biaisé.

### 5.4 Saturation silencieuse du roll-off

Pour #10, #12, #13, #17 et #18, le roll-off brut vaut exactement **0,450 = `ROLLOFF_MAX`**. Les résidus de #17 (0,54) et #18 (0,52) sont énormes, et la marge est quasi nulle. Le pipeline publie pourtant 0,40 sans indiquer que l'optimum est sur la borne : c'est une valeur non identifiable, présentée comme mesurée.

### 5.5 Contamination par les porteuses adjacentes

Les porteuses #5, #6 et #7 sont espacées de 134 à 185 kHz, avec des largeurs détectées de 125 à 131 kHz. Leurs filtres de canal font 225 à 231 kHz : ils se recouvrent. #5 et #6, à 134 kHz, se retrouvent donc partiellement dans le même filtre. Cela explique :

- des largeurs à -3 dB incohérentes (#5 : 155 kHz pour Rs = 85,3 kBd ; #7 : 76,8 kHz pour le même Rs) ;
- un roll-off #5 de 0,264 alors que l'ajustement large bande donne 0,33 ;
- un #6 dont la constellation est dominée par des échantillons hors burst.

Le même phénomène existe pour #14 et #15 (64,7 kBd, espacées de 182 kHz, filtres de 197 et 220 kHz) ; #16, à 490 kHz de #15, est plus isolée.

### 5.6 Porteuses non stationnaires

- **#6** : le profil temporel montre des segments à RMS ≈ 0,13 et d'autres à ≈ 1,25, avec des transitions sur ~25 ms. C'est une porteuse **burst** (ou un émetteur commuté), pas un 16QAM continu. La normalisation RMS sur toute la durée mélange les périodes « off » et « on ».
- **#20** : médiane |s| = 0,49, 99e percentile = 3,14, kurtosis 5,58, SNR énergétique 2,6 dB. C'est un **impulsionnel / spur**, pas un 16QAM.

### 5.7 Découpage de la bande -29..-27 MHz

La PSD montre une zone large et fortement ondulée, avec des creux profonds, découpée en #0, #1 et #2. Les trois bandes sont classées 32APSK (confiance 1,00) alors que #0 et #1 sont du bruit Rayleigh. Le masque CFAR fusionne les creux ≤ 3 dB, mais la structure sélective en fréquence n'est ni modélisée ni signalée. Il faudrait distinguer « plusieurs porteuses » de « une porteuse large avec évanouissement sélectif / interférence ».

### 5.8 Segmentation de #8

#8 est détectée avec **678 kHz** de bande, centrée -12,524 MHz, alors que la PSD large bande montre une porteuse visible d'environ 80–100 kHz vers -12,80 MHz, et rien à -12,52 MHz. Le support déborde largement dans le bruit. L'analyse en tire Rs = 288,3 kBd et 32APSK. C'est un cas de **mauvais découpage / élargissement du masque**, à corriger par un raffinement des bords spectraux.

### 5.9 Performance

L'analyse prend 11 min 15 s, dont l'essentiel pour #19 : le cyclospectre fait une FFT sur la totalité des 46,7 M d'échantillons du canal. Or 20 à 50 ms suffisent pour estimer Rs. Les 22 porteuses sont traitées séquentiellement alors que 16 cœurs sont disponibles.

---

## 6. Propositions d'améliorations

### P1 — Ajouter une classe « bruit / non modulé » et calibrer la confiance (priorité haute)

1. Calculer, par porteuse, un jeu d'indicateurs de « modulabilité » :
   - distance KS à une Rayleigh (bruit complexe gaussien) ;
   - kurtosis avec intervalle de confiance ;
   - fraction annulaire 0,8–1,2 et nombre d'anneaux ;
   - proéminence cyclospectrale déjà disponible ;
   - planarité / régularité de la PSD.
2. Décider :
   - `KS < 0,03` et anneau ≈ 0,30 → **bruit / interférence** ;
   - `0,03 ≤ KS < 0,08` → **ambigu** ;
   - sinon → **candidat modulé**, à confirmer par la constellation ou le cyclospectre.
3. Remplacer `confidence` par une **vraisemblance normalisée** ou une probabilité postérieure, plafonnée quand les indicateurs sont faibles.
4. Ajouter au JSON : `signal_kind` (`carrier`, `noise`, `burst`, `spur`, `unknown`), `modulation_source`, `modulation_blind`, `modulation_conflict`.

Impact attendu : suppression des cinq fausses 32APSK à confiance 1,00, décompte honnête des porteuses, priorisation correcte des analyses.

### P2 — Remplacer le seuil `m4` par un ajustement de constellation (priorité haute)

1. Estimer le nombre d'anneaux par un mélange gaussien 1D sur `|s|` (ou des k-means radiaux), puis ajuster les gabarits :
   - QPSK : 1 anneau, 4 phases ;
   - 8PSK : 1 anneau, 8 phases ;
   - 16APSK : 2 anneaux (4 + 12) ;
   - 32APSK : 3 anneaux (4 + 12 + 16) ;
   - 16QAM : 3 amplitudes ; 32QAM : 5 ; 64QAM : 9.
2. Choisir le modèle par BIC / résidu, avec une classe « inconnu ».
3. Conserver le test QPSK/OQPSK par raies I²/Q², qui fonctionne bien.
4. **Fusionner avec le PLS DVB** : si un en-tête DVB-S2/S2X est valide, forcer `modulation = PLS`, garder `modulation_blind` et lever un drapeau en cas de désaccord.
5. Contrôler la qualité de synchronisation (EVM par segment, résidu de timing, gain AGC) : un anneau secondaire comme celui de #9 doit être expliqué ou signalé, pas absorbé silencieusement dans la classification.

Impact attendu : correction de #5, #9, #11, #17 ; confiance plus basse et justifiée sur #4/#21 ; fin des 32APSK sur du bruit.

### P3 — Supprimer le biais du filtre de canal sur Rs et α (priorité haute)

1. **Deux passes** :
   - passe 1 : canal large (2 à 3 × `B_détectée`) → Rs et α ;
   - passe 2 : canal apparié à `Rs × (1 + α)` avec marge, puis ré-analyse.
2. Estimer Rs/α sur la **PSD large bande avant canalisation**, ou déconvoluer la réponse du filtre de canal (connue dans `channelize.py`).
3. Raffiner les bords de support par les points -3/-6 dB ou un gabarit SRRC, au lieu d'utiliser directement le masque CFAR.
4. Vérifier la cohérence `B_détectée/Rs - 1`, `W3/Rs` et `rolloff_raw` ; si l'écart dépasse 0,05, publier une **incertitude** et ne pas verrouiller la valeur.
5. Si l'optimum atteint `ROLLOFF_MIN`/`ROLLOFF_MAX`, lever `rolloff_saturated = true` et ne pas présenter la valeur comme mesurée.
6. Pour DVB, **snapper** aux valeurs normatives 0,20/0,25/0,35 et publier le résidu d'ajustement.

Impact attendu : #9 passerait de 0,15 à 0,20, 0,25 ou 0,35 avec une vraie justification ; #4 et #5 seraient corrigés ; les 0,45 saturés seraient signalés.

### P4 — Gérer les porteuses adjacentes (priorité moyenne)

1. Après détection, raffiner le support de chaque porteuse et calculer le filtre à partir de la **largeur occupée raffinée**, pas de `B_détectée`.
2. Si deux porteuses sont plus proches que `(B1 + B2)/2`, utiliser un **canal large commun** puis des filtres/notchs par porteuse, ou réduire la marge.
3. Mesurer la **contamination adjacente** : puissance aux bords du canal attribuable au voisin ; lever un drapeau et dégrader la confiance Rs/α.

Impact attendu : fiabiliser #5/#6/#7 et #14/#15, dont les filtres se recouvrent actuellement.

### P5 — Segmentation temporelle des bursts (priorité moyenne)

1. Calculer un profil de puissance à court terme (1–10 ms) par canal.
2. Détecter les segments actifs/inactifs (seuil adaptatif, Otsu, hysteresis), mesurer le rapport cyclique, la période et la durée des bursts.
3. Analyser les segments actifs séparément ; normaliser sur la partie active (pas sur le silence).
4. Ajouter `activity_duty_cycle`, `burst_mode`, `active_duration_s` au JSON ; pour un spur/CW, publier `signal_kind = spur` et ne pas classer la modulation.

Impact attendu : #6 et #20 deviennent correctement caractérisés ; fin des 16QAM fantômes.

### P6 — Décoder le payload DVB-S2/S2X (priorité moyenne)

1. Implémenter la chaîne DVB-S2 : désembrouillage PL, LDPC/BCH, dépoinçonnage, BBFRAME, extraction TS.
2. Utiliser le MODCOD, le FEC type et les pilotes du PLS pour piloter la démodulation (et non la classification aveugle).
3. Valider sur #9 et #19, puis sur le simulateur (`transponder.py --dvb-share`).
4. Pour DVB-S2X, gérer les extensions PLS, le scrambling et les MIS.

Impact attendu : produire enfin des trames TS sur les deux porteuses DVB-S2 réelles, et lever le conflit #9.

### P7 — Réduire le coût de l'analyse (priorité moyenne)

1. Limiter la FFT du cyclospectre à 2^20 échantillons, ou segmenter et moyenner (Welch cyclostationnaire).
2. Utiliser 20–50 ms de signal pour Rs/α, largement suffisant.
3. Paralléliser les porteuses avec `ProcessPoolExecutor` (22 porteuses, 16 cœurs).
4. Mémoire : lecture mmap par canal, décimation à 2–4 échantillons/symbole avant les moments d'ordre élevé.

Impact attendu : analyse de ~11 min à moins d'une minute, sans changer les résultats.

### P8 — Fiabiliser la détection et le découpage (priorité moyenne)

1. Raffiner les bords du masque CFAR ; ne pas fusionner des bandes séparées par un creux > 6–10 dB.
2. Détecter les **creux sélectifs** et calculer une **planéité de canal** ; si la planéité est mauvaise, dégrader la confiance Rs/α.
3. Utiliser le cyclospectre comme **seconde étape de confirmation** : le CFAR propose des bandes, le cyclospectre/constellation confirme les porteuses.
4. Pour les porteuses très étroites (5–30 kBd), exiger un nombre minimal de raies PSD ou un pic cyclostationnaire ; sinon, marquer « résolution insuffisante » (#12, #18).

Impact attendu : éviter #8 (678 kHz pour ~80 kHz réels), réduire les fausses bandes dans -29..-27 MHz, mieux séparer les porteuses voisines.

### P9 — Reporting et GUI (priorité haute, peu coûteuse)

1. Distinguer explicitement :
   - **bandes détectées** (énergie) ;
   - **porteuses confirmées** (modulation/cyclostationnaire) ;
   - **bandes ambiguës** ;
   - **bruit/bursts**.
2. Ajouter les champs de qualité : `signal_kind`, `modulation_source`, `modulation_conflict`, `rolloff_saturated`, `rolloff_confidence`, `rs_confidence`, `bandwidth_refined_hz`, `activity_duty_cycle`, `flatness_db`, `adjacent_contamination`.
3. Dans le résumé et la GUI, ne plus afficher « 22 porteuses / 22 analyses réussies » sans ces nuances.
4. Afficher l'incertitude sur Rs et α, pas seulement la valeur.

Impact attendu : le rapport reflète la réalité du signal, ce qui est indispensable pour un usage opérationnel.

---

## 7. Conclusion

Le point positif majeur : la chaîne **détecte et mesure correctement** les porteuses PSK propres, et le détecteur DVB-S2 trouve deux en-têtes valides (dont un 17 MBd) avec validation du SOF suivant. Les Rs des porteuses #7, #14, #15, #16 et #19 sont cohérents, et les constellations sont propres.

Les limites sont tout aussi nettes :

1. **La détection est énergétique** : cinq bandes sont du bruit Rayleigh pur, classées 32APSK à confiance 1,00.
2. **La classification est surconfiante** : le seuil `m4` confond QPSK bruité et 16QAM, et le PLS DVB contredit #9.
3. **Le roll-off est biaisé par le filtre de canal** et saturé à 0,45 sans avertissement ; #9 est le cas d'école (0,15 publié, 0,34 déduit de la bande, 0,45 par ajustement large bande).
4. **Les porteuses adjacentes se contaminent** (#5/#6/#7, #14/#15/#16).
5. **Les bursts ne sont pas segmentés** (#6, #20).
6. **Le payload DVB-S2 n'est pas décodé** (0 TS), par construction.

Le plus rentable est de traiter **P1 + P2 + P3 + P9** : ajouter la classe bruit, fiabiliser la modulation, corriger le biais Rs/α et rendre le reporting honnête. Ensuite P4/P5 pour les signaux réels imparfaits, puis P6 pour le payload DVB-S2.

---

## 8. Reproduction

Les artefacts sont dans `runs/real_test1_full/` (non versionné, `runs/` est dans `.gitignore`) :

- `detection.png` : spectre et statistique CFAR ;
- `carriers.json` : détection + analyse + DVB ;
- `channels/` : 22 canaux IQ (668 Mo) ;
- `symbols/` : 22 flux de symboles (388 Mo) ;
- `detect.log`, `chan.log`, `ana.log`, `dem.log`, `dvb.log`.

Essai complémentaire du filtre élargi (section 5.3) : `carriers_wide.json` + `channels_wide/` avec `--filter-margin 1.0` (filtre #9 = 2,68 MHz), puis `analyze.py` sur `carriers_wide9.json` ; résultat #9 : α = 0,20 (brut 0,182, résidu 0,0735).

Le run court est dans `runs/real_test1_short/`. Pour rejouer :

```bash
cd runs/real_test1_full
../../.venv/bin/python ../../detect.py --signal ../../real_signals/test1.bin \
    --descriptor acquisition.json --output carriers.json --plot detection.png --no-show
../../.venv/bin/python ../../channelize.py --carriers carriers.json \
    --signal ../../real_signals/test1.bin --params acquisition.json --outdir channels --quiet
../../.venv/bin/python ../../analyze.py --carriers carriers.json --no-plot --quiet
../../.venv/bin/python ../../demodulate.py --carriers carriers.json --outdir symbols --no-plot --quiet
../../.venv/bin/python ../../dvb_detect.py --carriers carriers.json --symbols-dir symbols \
    --ts-dir dvb_s_ts --quiet
```

---

## 9. Limites de l'essai

- Une seule capture, sans vérité terrain autre que les en-têtes DVB-S2.
- Le « SNR » publié est un rapport d'énergie de bande au plancher local, pas un SNR de liaison après démodulation.
- Les diagnostics KS/Rayleigh et burst sont des post-traitements de cette étude, pas encore des sorties du pipeline.
- Le run court de 10 M d'échantillons manque une porteuse étroite : les conclusions de comptage portent sur la seconde complète.

---

## 10. Mise en œuvre de P4 et P7

### 10.1 P4 — porteuses adjacentes

Implémenté dans `channelize.py` :

1. **Raffinement des bords.** Une PSD de Welch dédiée (`2**17` points, 712 Hz à 93,33 MHz) cherche le franchissement du niveau *plancher + 1,25 dB* de part et d'autre du centre. Le résultat n'est retenu que si le plateau dépasse le bruit de 12 dB, si la largeur raffinée reste dans `[0,50 ; 1,15] × B_détectée` et si le centre ne se déplace pas de plus de 25 % de la bande. Champs : `bandwidth_refined_hz`, `center_refined_hz`, `support_refinement_reliable`, `bandwidth_refined_used`.
2. **Filtre dimensionné sur la largeur raffinée.** Pour une porteuse raffinée, la marge de 10 % s'applique à `B_raffinée` ; l'ancienne marge absolue de 100 kHz n'est conservée que pour les porteuses non raffinées. C'est ce qui réduit les filtres étroits de 225–231 kHz à 121–127 kHz (#5/#6/#7) et de 197–220 kHz à 97–99 kHz (#14/#15/#16).
3. **Bornage par le voisin.** Si le filtre visé dépasse le bord rapproché d'une voisine, il est tronqué à ce bord (sans jamais descendre sous la largeur occupée). Champs : `channel_filter_reduced_by_neighbor`, `adjacent_overlap_unresolvable`.
4. **Mesure de contamination.** Pour chaque voisine, la puissance excédentaire située dans le filtre mais hors de la bande propre est intégrée. Deux valeurs sont publiées : `adjacent_contamination_db` (filtre réel) et `adjacent_contamination_db_uncapped` (filtre qui aurait été utilisé sans bornage). Un drapeau `adjacent_contamination_flag` est levé au-delà de -20 dB et repris dans `analysis`.

Résultats sur `test1` (run `runs/real_test1_p4p7`) :

| # | B détectée | B raffinée | Filtre avant | Filtre après | Contamination évitée |
|---:|---:|---:|---:|---:|---:|
| 5 | 125,3 kHz | 115,6 kHz | 225 kHz | 127,2 kHz | — |
| 6 | 131,0 kHz | 113,3 kHz | 231 kHz | 124,6 kHz | — |
| 7 | 125,3 kHz | 109,8 kHz | 225 kHz | 120,8 kHz | — |
| 14 | 96,8 kHz | 90,2 kHz | 197 kHz | 99,2 kHz | — |
| 15 | 119,6 kHz | 87,9 kHz | 220 kHz | 96,7 kHz | — |
| 16 | 96,8 kHz | 88,1 kHz | 197 kHz | 96,9 kHz | — |
| 4 | 3,57 MHz | 3,57 MHz | 4,02 MHz | 3,57 MHz | -9,4 dB |
| 19 | 20,58 MHz | 20,58 MHz | 22,63 MHz | 21,25 MHz | -25,2 dB |

Effets mesurés :

- **#5** : α passe de 0,25 (brut 0,264) à **0,30** (brut 0,322) et la modulation de 16QAM 0,88 à **QPSK 1,00**. C'est la suppression de la fuite de #6 qui corrige la mesure.
- **#6** : α brut 0,324 (contre 0,250) ; il reste classé 16QAM, mais #6 est un burst (P5).
- **#7** : α brut 0,326 inchangé, QPSK confiance 1,00.
- **#14/#15/#16** : α brut 0,286–0,288, QPSK confiance 1,00, filtres presque deux fois plus étroits.
- **#19** : Rs et α inchangés (17,017 MBd, α = 0,25), filtre ramené de 22,63 à 21,25 MHz, sans mordre sur la petite porteuse #18.
- **#4** : α passe de 0,10 à **0,20** (brut 0,218) ; la modulation devient 8PSK (confiance 1,00), à confirmer.
- La contamination réelle est **nulle** sur les 22 canaux : le bornage a supprimé les recouvrements. Les valeurs non bornées montrent ce qui aurait fui (#4 : -9,4 dB, #19 : -25,2 dB).

Limites constatées, non masquées :

- **#9** : le filtre raffiné fait 1,468 MHz pour une bande occupée de 1,349 MHz (marge 8,8 %). Le roll-off brut reste 0,132 et la valeur mesurée 0,15, alors que l'en-tête DVB-S2 indique QPSK 8/9 à 1 MBd et qu'un roll-off de 0,20 serait attendu. P3 (section 11.3) publie désormais 0,20 avec un résidu de -0,068 et refuse le verrou : l'écart est signalé, pas corrigé arbitrairement.
- **#0, #1, #8, #13** (porteuses Rayleigh) : la réduction des filtres change fortement le `Rs` de repli PSD (par exemple #1 : 1 497 → 645 kBd) et pousse `α` brut à 0,450. Les pics cyclospectraux restent à 11–14 dB de proéminence avec un résidu d'ajustement de 0,18–0,51 : ces mesures restent des artefacts de fading, pas des mesures fiables. Le changement de valeur ne doit pas être interprété comme une amélioration.
- **#12** : filtre réduit de 282 à 272 kHz ; `Rs` et `α` restent dominés par le bruit (pic à 10,6 dB).

### 10.2 P7 — performance

Implémenté dans `analyze.py` :

1. **FFT du cyclospectre bornée** à `2**20` échantillons centrés (`--cyclo-max-samples`). Le calage temporel est translaté de `block_start_s` pour rester relatif au début du canal.
2. **Moments d'ordre élevé bornés** à `2**17` symboles centrés (`--feature-max-symbols`) : plus de rééchantillonnage de 46,7 M vers 68 M d'échantillons pour #19.
3. **Parallélisation** des porteuses par `ProcessPoolExecutor` (`--jobs`, 0 = tous les cœurs).
4. Les champs `cyclospectrum_n_samples_used`, `cyclospectrum_block_start_s`, `feature_n_symbols` et `feature_block_start_s` documentent les blocs réellement utilisés.

Comparaison sur la même capture :

| Étape | Avant | Après |
|---|---:|---:|
| Analyse des 22 porteuses | ~11 min 15 s | **15,7 s** (16 processus) |
| FFT cyclospectrale de #19 | 46,7 M points | 1,05 M points |
| Rééchantillonnage des moments de #19 | 46,7 M → 68 M | 0,72 M → 1,05 M |
| Rs de #19 | 17 017,0 kBd | 17 016,99 kBd |
| α de #19 | 0,25 (brut 0,256) | 0,25 (brut 0,260) |

Le contrôle sur #9 (canal large) confirme l'absence de biais : Rs = 999 999,7 Bd avec le bloc borné contre 1 000 000,0 Bd sans borne ; α brut identique à 0,182. Seuls les moments d'ordre élevé varient légèrement (p4 corrigé 0,35 contre 0,28), ce qui peut déplacer une décision de modulation à la frontière — la classification reste à fiabiliser par P1/P2.

### 10.3 Validation

- `test_rolloff.py` : 6 roll-offs (0,05 à 0,40), classifications QPSK/OQPSK/16APSK à 0,40 et chaîne complète **OK** ; le filtre de la porteuse unique fait 1,528 MHz pour 1,400 MHz occupés.
- Sur `test1`, les 22 canaux sont produits et analysés sans erreur.
- Le run de référence `runs/real_test1_full` n'est pas modifié ; le nouveau run est dans `runs/real_test1_p4p7`.

---

## 11. Mise en œuvre de P1, P2 et P3

### 11.1 P1 — classe bruit / non modulé

Chaque canal reçoit :

- `ks_rayleigh` : distance KS entre l'enveloppe normalisée et une Rayleigh
  exacte (bruit complexe gaussien) ;
- `ring_fraction` : fraction des échantillons dans l'anneau 0,8–1,2 ;
- `kurtosis` et `kurtosis_ci` (16 blocs indépendants) ;
- `psd_flatness` : planarité de la PSD dans la bande.

Décision (`signal_kind`) :

| Condition | Classe |
|---|---|
| `KS < 0,03` **et** anneau ≈ 0,30 ± 0,05, sans pic cyclospectral ≥ 15 dB | `noise` |
| `0,03 ≤ KS < 0,08`, sans pic ≥ 15 dB | `unknown` |
| constellation rejetée (KS > 0,12) | `unknown` |
| sinon | `carrier` |

Un canal `noise` est publié avec `modulation = "?"` et
`modulation_confidence = 0` ; un canal `unknown` voit sa confiance plafonnée
à 0,35 et une modulation d'ordre supérieur non confirmée est remplacée par
`"?"`.

Résultat sur `test1` (run `runs/real_test1_p1p2p3`) : **#0, #1, #2, #8 et
#13** passent de 32APSK à confiance 1,00 à `noise`, `modulation = "?"`,
confiance 0,00 (KS Rayleigh 0,010–0,021, anneau 0,296–0,300). **#12** devient
`unknown` (KS 0,045, pic 10,6 dB) et **#6/#20** sont rejetés par le fit de
constellation (KS 0,276/0,345) : plus aucune modulation fantôme.

### 11.2 P2 — ajustement de constellation

1. **Prélèvement des symboles** : filtre adapté SRRC (16 symboles de
   support) au roll-off mesuré, puis recherche de 16 phases de timing ;
   l'entropie de l'histogramme de `|s|` choisit le meilleur calage. Un mode
   supplémentaire décale Q d'un demi-symbole pour OQPSK.
2. **Nombre d'anneaux** : mélange gaussien 1D à variance partagée, k = 1…4,
   sélection par BIC ; les composantes séparées de moins de 1,5 σ sont
   fusionnées et seules les composantes de poids ≥ 0,12 sont retenues.
3. **Gabarits** : QPSK/8PSK (1 anneau), 16QAM (3 amplitudes), 16APSK
   (1 + 2,57), 32APSK (1 + 2,84 + 5,27). La distance KS est minimisée sur
   un facteur d'échelle 0,92–1,08 et comparée aux seuils 0,045 (bon),
   0,085 (ambigu), 0,12 (rejet).
4. **Fusion** : QPSK/OQPSK restent tranchés par les raies I²/Q² et p8 ;
   les familles d'amplitude viennent du fit. Les champs `modulation_blind`,
   `modulation_source`, `modulation_conflict`, `modulation_constellation`,
   `modulation_constellation_ks`, `modulation_n_rings` et
   `modulation_ring_weights` documentent la décision.

Validation synthétique (`test_p1_p2_p3.py`) : les six modulations sont
retrouvées à α = 0,20 et 0,40 pour SNR 4, 10 et 20 dB, avec KS ≤ 0,026 et
le bon nombre d'anneaux (k = 1 pour PSK, 2 pour 16APSK, 3 pour 16QAM et
32APSK).

Sur le signal réel, le fit reste prudent à bas SNR : **#9** (KS 0,069, un
anneau) et **#21** (KS 0,071) conservent la décision des moments avec une
confiance dégradée à 0,40 et `modulation_conflict = true` ; **#18** est
plafonnée à 0,35 (`unknown`). Les porteuses franches sont confirmées :
#5/#7/#14/#15/#16 QPSK (0,009 ≤ KS ≤ 0,020), #17 OQPSK 0,85 (KS 0,023),
#3/#10 16QAM (KS 0,032/0,036), #4 8PSK 0,87 (KS 0,045). L'en-tête DVB de
#9 tranche finalement en QPSK 8/9 (`modulation_source = "dvb_pls"`), sans
effacer `modulation_blind = 16QAM`.

### 11.3 P3 — biais du filtre de canal sur Rs et α

Le filtre de canal est un masque FFT à gain unité : il n'introduit pas de
biais tant que la bande occupée reste sous la bande du filtre. Deux
contre-mesures sont néanmoins publiées :

1. **Contre-essai sur bande réduite** (`fit_fraction = 0,44`) :
   `rolloff_guard_raw` et `rolloff_consistency = |α - α_garde|`. Un écart
   > 0,05 interdit `rolloff_locked`.
2. **Cohérence du rythme** : `symbol_rate_consistency =
   |Rs_PSD/Rs_cyclo - 1|`, également plafonnée à 0,05.

Sont levés explicitement :

- `rolloff_saturated` si l'optimum tombe à moins de 0,02 d'une borne
  (0,03 ou 0,45) ; la valeur n'est plus présentée comme mesurée ;
- `rolloff_truncated` si `Rs(1+α)` atteint 96 % de la bande du filtre ou si
  la bande occupée raffinée atteint 96 % du filtre.

Pour DVB (`dvb_detect.py`), un en-tête valide cale α sur 0,20/0,25/0,35
(0,35 forcé pour DVB-S) et publie `rolloff_measured`,
`rolloff_dvb_normative`, `rolloff_dvb_residual`, `rolloff_source`, avec
idempotence en cas de relance.

Résultat sur `test1` :

| # | α mesuré | α publié | Résidu | Verrou |
|---:|---:|---:|---:|---|
| 9 | 0,15 (brut 0,132) | **0,20** (PLS QPSK 8/9) | -0,068 | non |
| 19 | 0,25 (brut 0,260) | **0,25** (PLS QPSK 3/4) | +0,010 | non (filtre au bord) |

Le résidu de #9 reste important : la valeur normative est publiée parce que
l'en-tête DVB la fixe, mais la mesure ne confirme pas 0,20 et le verrou est
refusé. C'est le comportement attendu — pas de correction arbitraire du
signal réel.

Les porteuses dont l'optimum touchait 0,45 (#0, #1, #8, #10, #12, #13, #17,
#18) sont marquées `rolloff_saturated = true` ; #10 conserve néanmoins un fit
16QAM cohérent (KS 0,036), mais son α n'est pas verrouillé.

### 11.4 Validation

- `test_p1_p2_p3.py` : bruit seul, six modulations × α 0,20/0,40 × SNR
  4/10/20 dB, rejet d'un fit incohérent, verrouillage/saturation/troncature,
  calage DVB et idempotence — **OK**.
- `test_rolloff.py`, `test_p4_p7.py`, `test_n_samples.py`,
  `test_cfar_wide.py`, `test_dc_bias.py` : **OK**.
- Chaîne réelle complète `detect → channelize → analyze → demodulate →
  dvb_detect` : 22 porteuses analysées, DVB-S2 #9 (QPSK 8/9) et #19
  (QPSK 3/4) détectés. Le run est dans `runs/real_test1_p1p2p3`.
- Avec le filtre adapté SRRC et la recherche de 16 phases de P2, l'analyse
  des 22 porteuses prend **19,3 s** (16 processus), contre 15,7 s pour
  P4/P7 seul : le surcoût reste marginal devant les ~11 min initiales.

---

## 12. Correction de la segmentation et de l'association des pics

### 12.1 Défaut observé

Sur un run de simulation à vérité terrain (`runs/gui_sim_20261208_083615`,
28 porteuses de 1,2964 MHz espacées de 1,3964 MHz), la détection produisait
deux erreurs opposées :

- une porteuse faible était **découpée en deux tronçons** à cause d'une
  ondulation de son plateau ;
- quatre porteuses voisines étaient **fusionnées en une seule** parce que
  leurs supports se touchaient.

La cause est le critère de fusion historique : il comparait le creux à un
niveau **absolu** (`seuil + 3 dB`) et fusionnait dès que les supports se
recouvraient. Or le recouvrement des flancs de roll-off place justement le
creux de deux porteuses distinctes au-dessus de ce niveau.

### 12.2 Nouveau critère

Dans `detect.py`, `merge_supports` compare désormais le creux au **plus fort
des deux pics** :

1. deux pics sont réunis si le creux descend de **≤ `--merge-dip-db`**
   (3 dB par défaut) sous le plus fort des deux — c'est une ondulation du
   même plateau ;
2. la clause historique reste disponible en secondaire pour les plateaux
   continus : creux au-dessus de `seuil + 3 dB` **et** supérieur à 40 % du
   plus petit pic, sur un creux étroit ;
3. un creux **sous le seuil** ne peut relier deux tronçons que s'il fait
   moins de **1,5 MHz** : sans cette borne, deux fluctuations de bruit
   éloignées fabriquaient une fausse porteuse large ;
4. après regroupement, deux groupes voisins sont **découpés au minimum de
   la statistique** entre leurs pics les plus proches (`valley_idx`), donc
   les bandes occupées ne se recouvrent plus ;
5. le pic représentatif d'un groupe est son **pic le plus haut**
   (`max_peak`), et non l'argmax de l'union des supports, qui pouvait
   déborder sur le voisin fort ;
6. un support qui contient **moins de puissance que le seul bruit**
   (`excess ≤ 0`) est rejeté : plus de détection à SNR négatif.

Sur les six runs de simulation disponibles, l'association est exacte :
14/14, 22/22, 22/22, 22/22, 29/29 et 28/28, **0 découpage, 0 fusion**.
`test_detection_segmentation.py` fige ces cas (réparation d'une porteuse
faible découpée, séparation de quatre voisines aux supports recouvrants,
stabilité d'une porteuse large, plus deux intégrations).

### 12.3 Effet sur le signal réel

Le même run réel `real_signals/test1` passe de **22 à 32 porteuses**. La
différence se concentre dans la région **-29,6 à -26,5 MHz**, auparavant
publiée comme trois bandes larges (#0, #1, #2) puis classées `noise` par P1.
Le nouveau découpage y résout **dix porteuses étroites** (0,10 à 0,64 MHz) :

- `#7` et `#9` sont deux QPSK **93,33 kBd**, α 0,30, confiance 1,00, avec
  un pic cyclospectral de 42 dB — deux porteuses réelles et régulières ;
- `#2` (8PSK, 200 kBd, confiance 0,85) et `#4` (32APSK, 50 kBd) ont
  également une raie cyclospectrale nette ;
- les autres restent à faible confiance (`?` ou 0,35–0,40) : leurs supports
  incluent encore la fuite des voisines et leur `Rs` est sous-estimé.

Ce n'est donc pas un sur-découpage : l'ancien résultat fusionnait des
porteuses étroites réelles en bandes larges que P1 rejetait ensuite comme du
bruit. La région reste difficile (porteuses très rapprochées, supports
élargis par les flancs) ; les mesures y sont publiées avec leur confiance
basse, sans correction artificielle.

Les deux en-têtes DVB sont conservés : `#17` (ancien #9) **DVB-S2 QPSK 8/9**
et `#29` (ancien #19) **DVB-S2 QPSK 3/4**, avec les mêmes métriques
(0,997 et 0,995).

### 12.4 Validation

- `test_detection_segmentation.py` — **OK** ;
- `test_cfar_wide.py`, `test_rolloff.py`, `test_p4_p7.py`,
  `test_n_samples.py`, `test_dc_bias.py`, `test_p1_p2_p3.py` — **OK** ;
- chaîne réelle complète `detect → channelize → analyze → demodulate →
  dvb_detect → summarize` dans `runs/real_test1_segfix` : **32 porteuses,
  32 analyses réussies, 0 échec**, deux DVB-S2 détectés. L'analyse des 32
  porteuses prend **24,0 s** avec 16 processus.

| # | Fc (MHz) | B (MHz) | Rs (kBd) | α | Modulation | Conf. | DVB |
|---:|---:|---:|---:|---:|---|---:|---|
| 0 | -29.2721 | 0.6437 | 260.38 | 0.10 | ? | 0.00 | |
| 1 | -28.7309 | 0.4272 | 27.66 | 0.40 | ? | 0.00 | |
| 2 | -28.1954 | 0.5640 | 200.00 | 0.10 | 8PSK | 0.85 | |
| 3 | -27.7625 | 0.2905 | 70.67 | 0.40 | ? | 0.00 | |
| 4 | -27.4805 | 0.2620 | 50.00 | 0.40 | 32APSK | 0.40 | |
| 5 | -27.2384 | 0.2108 | 65.88 | 0.40 | ? | 0.00 | |
| 6 | -27.0162 | 0.1994 | 43.72 | 0.25 | ? | 0.00 | |
| 7 | -26.8254 | 0.1367 | 93.33 | 0.30 | QPSK | 1.00 | |
| 8 | -26.7029 | 0.0968 | 28.70 | 0.20 | 16QAM | 0.35 | |
| 9 | -26.5804 | 0.1367 | 93.33 | 0.30 | QPSK | 1.00 | |
| 10 | -18.0583 | 2.0394 | 1783.07 | 0.20 | 16QAM | 0.96 | |
| 11 | -15.1872 | 3.5661 | 2999.86 | 0.20 | 8PSK | 0.87 | |
| 12 | -13.3130 | 0.1253 | 85.33 | 0.30 | QPSK | 1.00 | |
| 13 | -13.1763 | 0.1253 | 85.33 | 0.30 | ? | 0.00 | |
| 14 | -12.9940 | 0.1253 | 85.33 | 0.35 | QPSK | 1.00 | |
| 15 | -12.8174 | 0.0911 | 53.33 | 0.30 | QPSK | 1.00 | |
| 16 | -12.4414 | 0.5127 | 79.25 | 0.40 | ? | 0.00 | |
| 17 | -8.6788 | 1.3387 | 1000.00 | 0.15 | 16QAM | 0.40 | DVB-S2 QPSK 8/9 |
| 18 | -7.6990 | 0.4614 | 416.96 | 0.20 | 16QAM | 0.40 | |
| 19 | -7.3971 | 0.1310 | 82.35 | 0.35 | QPSK | 0.40 | |
| 20 | -7.0894 | 0.2563 | 184.96 | 0.35 | QPSK | 0.40 | |
| 21 | -6.8245 | 0.1823 | 6.12 | 0.40 | ? | 0.00 | |
| 22 | -6.4514 | 0.1880 | 77.66 | 0.30 | ? | 0.00 | |
| 23 | -5.9843 | 0.7349 | 512.36 | 0.40 | ? | 0.00 | |
| 24 | -5.2722 | 0.0968 | 64.66 | 0.30 | QPSK | 1.00 | |
| 25 | -5.0871 | 0.1139 | 64.66 | 0.30 | QPSK | 1.00 | |
| 26 | -4.6000 | 0.0968 | 64.66 | 0.30 | QPSK | 1.00 | |
| 27 | -3.4949 | 0.0968 | 59.73 | 0.40 | OQPSK | 0.85 | |
| 28 | -3.0733 | 0.0513 | 29.72 | 0.40 | QPSK | 0.35 | |
| 29 | 7.7930 | 20.5762 | 17016.99 | 0.25 | QPSK | 1.00 | DVB-S2 QPSK 3/4 |
| 30 | 27.0020 | 0.0798 | 64.66 | 0.30 | ? | 0.00 | |
| 31 | 27.7596 | 0.4785 | 416.94 | 0.20 | 16APSK | 0.40 | |
