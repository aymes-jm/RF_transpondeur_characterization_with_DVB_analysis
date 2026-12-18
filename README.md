# RF Transpondeur Characterization with DVB Analysis

<p align="center">
  <img src="docs/summary_example.png"
       alt="Exemple de synthèse summary.png : spectre et vignettes des porteuses"
       width="100%">
</p>

<p align="center">
  <em>Exemple de sortie <code>summary.png</code> : spectre du transpondeur,
  plancher de bruit estimé et vignettes de caractérisation par porteuse,
  avec identification DVB-S, DVB-DSNG, DVB-S2 et DVB-S2X.</em>
</p>

Simulation et caractérisation automatique d'un **transpondeur satellite
multi-porteuses**, avec identification **DVB-S / DVB-DSNG / DVB-S2 / DVB-S2X** des
porteuses.

Le projet reprend la chaîne de traitement de
`detect_and_analyze_carriers` (simulation, détection CFAR, canalisation,
analyse, démodulation, synthèse) et y ajoute :

- le détecteur d'en-tête PL du projet `détecteur_DVB_S2X`, pour DVB-S2 et
  DVB-S2X ;
- le détecteur de flux MPEG-TS du projet `détecteur_DVB-S`, utilisé en
  **second recours sur les porteuses QPSK** lorsque la détection DVB-S2/S2X
  échoue ;
- le détecteur **DVB-DSNG** (ETSI EN 301 210) pour les modes **8PSK** et
  **16QAM**, et en repli pour le **QPSK** après échec du DVB-S.

Après la démodulation/synchronisation des symboles de chaque porteuse, une
étape dédiée lance le détecteur DVB. Lorsqu'une structure valide est trouvée,
la caractérisation de la porteuse est enrichie avec :

- la norme : **DVB-S**, **DVB-DSNG**, **DVB-S2** ou **DVB-S2X** ;
- le **MODCOD** DVB-S2/S2X (ex. `QPSK 11/20`, `16APSK 3/5`) ; pour DVB-S et
  DVB-DSNG, le couple modulation/rendement (ex. `QPSK 2/3`, `8PSK 8/9`,
  `16QAM 7/8`) ;
- la **présence de pilotes** (DVB-S2/S2X) ; DVB-S et DVB-DSNG n'utilisent pas
  de pilotes ;
- le rendement de codage (`dvb_code_rate`) ;
- des indicateurs de confiance (métrique PLS, position du SOF, type de
  FECFRAME, longueur de trame attendue, score DVB-S ou DVB-DSNG).

Pour les porteuses DVB-S et DVB-DSNG, les trames MPEG-TS décodées sont
enregistrées dans le répertoire de run, sous
`dvb_s_ts/carrier_XX/carrier_XX.ts`. Le nombre de paquets décodés
(`dvb_n_ts_packets`), le nombre de null packets de PID `0x1FFF`
(`dvb_n_null_packets`) et leur ratio (`dvb_null_packet_ratio`, compris
entre 0 et 1) sont publiés dans `carriers.json`. Le bloc `dvb` expose les
mêmes informations sous `n_ts_packets`, `n_null_packets` et
`null_packet_ratio`.

Une porteuse qui n'est pas DVB est conservée telle quelle : `is_dvb` vaut
`false`, et les champs `dvb_standard`, `dvb_modcod`, `dvb_modulation`,
`dvb_code_rate`, `dvb_pilots` valent `null`.

---

## Sommaire

- [Chaîne de traitement](#chaîne-de-traitement)
- [Descripteur d'acquisition](#descripteur-dacquisition)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Démarrage rapide](#démarrage-rapide)
- [Interface graphique](#interface-graphique)
- [Détection DVB-S / DVB-DSNG / DVB-S2 / DVB-S2X](#détection-dvb-s--dvb-dsng--dvb-s2--dvb-s2x)
- [Utilisation détaillée](#utilisation-détaillée)
- [Fichiers et formats](#fichiers-et-formats)
- [Modulations et démodulation](#modulations-et-démodulation)
- [Banc de test DVB](#banc-de-test-dvb)
- [Reproductibilité](#reproductibilité)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites](#limites)

---

## Chaîne de traitement

| Étape | Script | Rôle | Sorties principales |
|:---:|---|---|---|
| 1 | `transponder.py` | Simule un transpondeur de 40 MHz avec 10 à 30 porteuses par défaut (1 à 30 possible), éventuellement DVB-S/S2/S2X | `signal.bin`, `acquisition.json`, `signal_params.json`, `spectrum.png` |
| 2 | `detect.py` | Détecte les supports fréquentiels par PSD de Welch + **CFAR** (OS-CFAR), ou par **U-Net 1D** en option | `carriers.json`, `detection.png` |
| 3 | `channelize.py` | Filtre passe-bande chaque porteuse, la ramène en bande de base et la décime | `channels/carrier_XX.bin`, `channels.png` |
| 4 | `analyze.py` | Mesure le rythme symbole, le roll-off et la modulation | `analysis.png`, `cyclospectrum.png` |
| 5 | `demodulate.py` | Corrige fréquence/phase, échantillonne les symboles et produit les bits | `symbols/carrier_XX.{iq,bits.txt,bitstream.txt}`, `constellations.png` |
| 6 | `dvb_detect.py` | Détecte DVB-S2/S2X (SOF+PLS) puis DVB-S en second recours QPSK | champs DVB dans `carriers.json`, trames DVB-S dans `dvb_s_ts/` |
| 7 | `summarize.py` | Figure de synthèse : spectre coloré par porteuse + vignettes | `summary.png` |
| — | `orchestrator.py` | Enchaîne les sept étapes avec une graine et un manifeste rejouable | `orchestrator.log`, `orchestrator_run.json` |
| — | `characterization_gui.py` | Interface Tkinter : chargement/simulation, enchaînement asynchrone, spectre et tableau temps réel, paramètres | `runs/gui_*/` |

```
transponder.py → detect.py → channelize.py → analyze.py → demodulate.py
                                                     ↓
                                              dvb_detect.py → summarize.py
```

---

## Descripteur d'acquisition

Chaque enregistrement I/Q est accompagné d'un fichier `acquisition.json`
qui décrit les conditions d'acquisition, indépendamment du simulateur :

```json
{
  "descriptor": "acquisition",
  "version": "1.0",
  "f0_hz": 0.0,
  "sample_rate_hz": 40000000.0,
  "format": "int16_le",
  "bandwidth_hz": 40000000.0,
  "source": "simulation",
  "signal_file": "signal.bin",
  "n_samples": 4000000,
  "scale": 0.635,
  "full_scale": 32767.0
}
```

- `f0_hz` : fréquence centrale RF de l'acquisition ; `0` pour le
  simulateur (signal en bande de base) ;
- `sample_rate_hz` : fréquence d'échantillonnage `Fs` ; `40 Msps` par
  défaut pour le simulateur ;
- `signal_file` : nom du fichier I/Q à lire ;
- `format` : format des I/Q, **`int16_le`** (entiers signés 16 bits) ou
  **`float32_le`** (flottants 32 bits), toujours entrelacés `I0, Q0, I1,
  Q1, …` et little-endian ;
- `scale` / `full_scale` : facteur de normalisation. Pour `int16_le`,
  `scale` convertit les codes en unités flottantes (`x = iq / scale`) ;
  pour `float32_le`, `scale` vaut `1.0` et `full_scale` vaut `1.0`.

**`n_samples` fait foi pour l'analyse.** C'est le nombre d'échantillons
complexes réellement acquis, et non la taille brute du fichier : si le
fichier contient davantage d'échantillons (padding, en-tête, captures
concaténées, fichier non tronqué), seuls les `n_samples` premiers sont
analysés, et `detect.py`, `channelize.py` et `summarize.py` affichent un
avertissement. Si le fichier en contient moins, l'étape s'arrête sur une
erreur explicite : elle refuserait sinon d'analyser silencieusement moins de
données que déclaré. `carriers.json` expose les deux valeurs :
`source.n_samples` (déclaré) et `source.n_samples_analyzed` (fenêtre
réellement utilisée) ; `channelization.declared_n_samples` et
`channelization.input_n_samples` jouent le même rôle après canalisation.

Les étapes `detect.py`, `channelize.py`, `analyze.py`, `demodulate.py` et
`summarize.py` lisent ce descripteur en priorité ; l'ancien
`signal_params.json` reste accepté pour la compatibilité. La détection
utilise `Fs` pour la PSD, le format et l'échelle pour lire les I/Q, et `F0`
pour exprimer les fréquences en RF absolu (`center_freq_rf_hz`, axes des
figures, vignettes). Pour un signal réel, il suffit donc de fournir le
fichier I/Q et `acquisition.json`.

Pour un numériseur RF, les champs `f0_hz` et `sample_rate_hz` peuvent aussi
être nommés `center_frequency_hz` et `fs_hz`, et le format
`complex64`/`float32` est accepté comme alias de `float32_le`.
`bandwidth_hz` est optionnel et vaut `Fs` par défaut.

Pour le simulateur en `int16_le`, le pic du signal est placé à **50 % de la
pleine échelle** (6 dB de recul, option `--peak-fraction`), ce qui évite
toute saturation pendant le filtrage et la démodulation. En `float32_le`,
le signal est normalisé au même niveau (`0.5`), sans contrainte de
quantification.

---

## Prérequis

- **Python 3.9+**
- **NumPy**, **SciPy**, **Matplotlib**
- **Tkinter** (`python3-tk` sur certaines distributions) pour
  `characterization_gui.py`
- **CommPy**, **reedsolo** pour la chaîne DVB-S ; `commpy[fast]` installe
  aussi **Numba** (Viterbi accéléré, repli Python pur sans Numba)
- **PyTorch** (optionnel, uniquement pour `--detector unet`) ; voir
  `requirements-unet.txt` (générique) ou `requirements-unet-cu132.txt`
  (GPU CUDA 13.2)

Le projet a été testé avec Python 3.10/3.14, NumPy 2.x, SciPy 1.16 et
Matplotlib 3.10. Aucun matériel radio n'est nécessaire pour les runs de
démonstration : tout le signal est simulé. Le pipeline accepte aussi un
enregistrement réel (`signal.bin` + `acquisition.json`) issu d'un
numériseur RF de type USRP.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# optionnel : détection par U-Net 1D (générique)
pip install -r requirements-unet.txt
# optionnel : U-Net sur GPU CUDA 13.2
pip install -r requirements-unet-cu132.txt
```

En environnement sans écran, les scripts basculent automatiquement sur le
backend Matplotlib `Agg`, ou acceptent `--no-show` / `--no-plot`.

---

## Démarrage rapide

Lancer le pipeline complet avec une graine aléatoire :

```bash
python3 orchestrator.py
```

Chaque exécution crée un répertoire isolé :

```
runs/run_<date>_seed<graine>/
```

Rejouer exactement une simulation :

```bash
python3 orchestrator.py --seed 123456789
```

Simuler 12 porteuses QPSK avec la répartition demandée (1/2 DVB-S,
1/4 DVB-S2/S2X, 1/4 QPSK non structuré) :

```bash
python3 orchestrator.py --carriers 12 --modulations QPSK --qpsk-mode auto --seed 42
```

Forcer toutes les porteuses QPSK en DVB-S (utile pour tester le second
recours) :

```bash
python3 orchestrator.py --carriers 10 --modulations QPSK --qpsk-mode dvbs
```

Désactiver la simulation DVB-S et les replis DVB-S / DVB-DSNG :

```bash
python3 orchestrator.py --qpsk-mode plain --dvb-share 0
python3 dvb_detect.py --no-dvbs --no-dsngh
```

À la fin du run, ouvrir `summary.png` : chaque vignette indique, le cas
échéant et sur une seule ligne, la norme DVB, le MODCOD ou le rendement
DVB-S, et la présence de pilotes.

---

## Interface graphique

Lancer l'interface Tkinter :

```bash
python3 characterization_gui.py
```

L'onglet **Processing** propose deux modes de démarrage :

- **Read signal** : choisir un descripteur `acquisition.json` (ou un ancien
  `signal_params.json`) ; le fichier I/Q associé est lu via son
  descripteur, puis la chaîne est enchaînée automatiquement ;
- **Simulate** : générer un signal avec les paramètres de l'onglet
  **Parameters**, puis enchaîner immédiatement les traitements.

Le spectre se met à jour au fil des étapes : PSD seule au chargement, puis
supports colorés et plancher de bruit après la détection. La vue finale
reprend le panneau spectre de `summary.png`, sans les vignettes. Le tableau
sous le spectre liste les porteuses et s'enrichit progressivement : `Fc`,
bande, SNR, modulation, `Rs`, roll-off, EVM, type de trame DVB, norme DVB,
MODCOD ou rendement DVB-S, pilotes et état de traitement.

La sélection est croisée : cliquer une ligne du tableau encadre la bande
correspondante sur le spectre ; inversement, cliquer une bande du spectre
sélectionne et fait défiler la ligne correspondante dans le tableau.
Cliquer hors des bandes désélectionne la porteuse.

L'onglet **IQ Constellation** affiche une **grille défilable de toutes les
constellations** après synchronisation, à partir des fichiers
`symbols/carrier_XX.iq` produits par `demodulate.py`. Chaque constellation
est rendue dans une **vignette image** indépendante (figure matplotlib hors
écran), puis placée dans un tableau Tkinter **6 × N** : six vignettes par
ligne, autant de lignes que nécessaire, une par porteuse. Cette approche
évite la mise à l'échelle du canevas matplotlib qui rognait les dernières
colonnes sur les écrans HiDPI. Des **ascenseurs vertical et horizontal**
permettent de parcourir l'ensemble des constellations ; la molette fait
défiler la grille. La porteuse sélectionnée dans le tableau ou le spectre
est encadrée en orange et la grille défile automatiquement jusqu'à elle.
Inversement, cliquer une vignette sélectionne la ligne du tableau et la
bande du spectre. Le fichier `constellations.png` produit par
`demodulate.py` utilise la même grille 6 × N.

Chaque run lancé depuis la GUI écrit aussi un journal
`runs/<run>/run.log`, qui reprend l'intégralité de l'onglet **Journal**
(commandes exécutées, sorties des scripts et message d'erreur éventuel).
Cela permet d'inspecter après coup un run en échec.

L'onglet **Parameters** regroupe tous les réglages : simulation (durée,
`F0`, `Fs`, bande, débits symboles min/max en kBd, nombre de porteuses
min/max ou exact, SNR min/max, modulations, graine, DVB (part, normes,
pilotes `auto`/`0`/`1`), format I/Q, headroom), détection CFAR (mode
`auto`, `radiometer` ou `fixed`, seuils de fusion, seuil et SNR minimal du
radiomètre), canalisation
(suréchantillonnage, marge de filtre), analyse, démodulation, détection DVB
et espace de travail. Les runs sont créés sous `runs/gui_*/`. Les champs
**Modulations** et **Normes DVB-S2/S2X** sont validés avant le lancement :
une saisie invalide produit une boîte de dialogue explicite au lieu d'un
run vide.

### Captures d'écran

Les trois onglets, sur la configuration du run de référence
`runs/gui_sim_20261206_184811` (40 MHz, 20 porteuses, SNR 2–15 dB) :

**Processing** — spectre, porteuses détectées et journal du run :

![Onglet Processing](docs/gui_processing.png)

**IQ Constellation** — grille 6 × N des constellations après synchronisation :

![Onglet IQ Constellation](docs/gui_constellation.png)

**Parameters** — configuration de simulation, détection, analyse,
démodulation, DVB et espace de travail :

![Onglet Parameters](docs/gui_parameters.png)

Le traitement s'exécute dans un thread séparé ; l'interface reste réactive
et le bouton **Arrêter** interrompt le sous-processus en cours.

---

## Détection DVB-S / DVB-DSNG / DVB-S2 / DVB-S2X

### Principe

Le détecteur lit uniquement l'en-tête PL de **90 symboles** :

1. **SOF** : corrélation glissante avec la séquence officielle
   `0x18D2E82` (26 symboles π/2-BPSK). Le flux peut commencer n'importe où.
2. **PLS** : décodage souple des 64 symboles suivants par corrélation avec
   les mots de code Reed-Muller `RM(32,6)` (DVB-S2) et `RM(32,7)`
   (DVB-S2X), après dé-scrambling.
3. **Ambiguïté de phase** : la phase absolue du pic SOF est quantifiée sur
   une grille `k·π/4` (8 hypothèses) puis utilisée pour dé-rotationner le
   PLS. L'en-tête π/2-BPSK a une ambiguïté propre `k·π/2`, mais la grille
   `k·π/4` couvre le résidu plus fin laissé par le démodulateur pour les
   modulations ≥ 8PSK. C'est indispensable car les codes PLS sont invariants
   par complémentation.
4. **Saut de phase S2X** : pour les MODCOD S2X (`b0 = 1`), le PLS est tourné
   de `π/2` par rapport au SOF, conformément à la norme.
5. **Validation** : un seuil de fausse alarme qualifie le pic SOF et une
   métrique de corrélation normalisée valide le PLS. Le détecteur vérifie
   aussi la présence du SOF suivant à la longueur de trame attendue.

Le détecteur DVB-S2/S2X ne démodule pas la charge utile : il identifie la
norme, le MODCOD et les pilotes.

### Second recours DVB-S sur les QPSK

Si aucune en-tête DVB-S2/S2X n'est trouvé sur une porteuse dont la modulation
mesurée est **QPSK**, `dvb_detect.py` lance le détecteur DVB-S du projet
`détecteur_DVB-S` :

1. démodulation QPSK souple avec recherche de phase (0/90/180/270°), de
   décalage de bits (0 à 7) et des **deux orientations I/Q** (symboles
   directs ou conjugués, ce qui couvre une inversion de spectre ou une
   convention I/Q opposée du modem) ;
2. dépoinçonnage et Viterbi souple avec effacements ;
3. désentrelacement convolutif, décodage Reed-Solomon RS(204,188) ;
4. recherche d'une chaîne de sync bytes MPEG-TS `0x47`/`0xB8` espacés de
   188 octets, puis désembrouillage.

DVB-S n'ayant ni MODCOD ni pilotes, le résultat renseigne `dvb_code_rate`
et `dvb_modcod="QPSK <rendement>"` à titre de libellé. Les cinq rendements
de la norme DVB-S de base (1/2, 2/3, 3/4, 5/6, 7/8) sont publiés avec
`dvb_standard="DVB-S"`. Le rendement **6/7**, spécifique à l'extension
DVB-DSNG / DVB-S/DSNG, est identifié avec `dvb_standard="DVB-DSNG"`.
L'orientation retenue est publiée dans `dvb_iq_inverted` (et
`dvb.iq_inverted`) : `true` pour des symboles conjugués, `false` pour
l'orientation directe. Le second recours peut être désactivé par
`--no-dvbs` et n'est tenté que si le flux contient au moins
`--dvbs-min-symbols` symboles (8 000 par défaut).

Lorsqu'une porteuse DVB-S est détectée, les trames MPEG-TS décodées sont
écrites dans le répertoire de run :

```
dvb_s_ts/
└── carrier_05/
    └── carrier_05.ts
```

Le sous-répertoire `carrier_XX` identifie la porteuse ; le chemin relatif est
reporté dans `dvb.ts_file`. Le répertoire est configurable avec `--ts-dir`.

### Repli DVB-DSNG (EN 301 210)

Le **DVB-DSNG** étend le DVB-S à la 8PSK et à la 16QAM avec un codage
« pragmatic trellis » : le code convolutif K=7 (171,133) du DVB-S est appliqué
à une partie des bits (branche E), l'autre partie étant transmise sans codage
(branche NE).  Les tables 3 et 4 de l'EN 301 210 définissent la conversion
parallèle/parallèle et le séquenceur de symboles ; les figures 7, 10 et 13
donnent les constellations.

L'ordre de détection est le suivant :

1. **DVB-S2 / DVB-S2X** sur toutes les porteuses ;
2. en cas d'échec :
   - sur une porteuse **QPSK** : DVB-S d'abord ; le DVB-DSNG QPSK n'est tenté
     qu'après échec du DVB-S (le QPSK DVB-DSNG est identique au DVB-S) ;
   - sur une porteuse **8PSK** ou **16QAM** : DVB-DSNG directement.

Modes DVB-DSNG reconnus par `dvb_detect.py` (via `detecteur_dsngh.py`) :

- **8PSK** : 2/3, 5/6, 8/9 ;
- **16QAM** : 3/4, 7/8 ;
- **QPSK** : les rendements DVB-S 1/2, 2/3, 3/4, 5/6 et 7/8 restent
  identifiés comme `DVB-S` (détecteur DVB-S prioritaire) ; le rendement
  spécifique **6/7** est identifié comme `DVB-DSNG`
  (`dvb_modcod="QPSK 6/7"`), y compris lorsqu'il est décodé par la chaîne
  QPSK partagée.

Pour le DVB-S, l'energy dispersal (PRBS 1 + X^14 + X^15, initialisation
100101010000000) suit l'EN 300 421 : le sync byte du premier paquet de chaque
groupe de 8 est inversé et non cadencé, ceux des paquets suivants ne sont pas
brouillés mais l'horloge PRBS continue de défiler. Le détecteur distingue
aussi une rotation de 180° — qui complémente le flux TS tout en restant
compatible avec RS et avec les sync bytes 0x47/0xB8 — en vérifiant que les
sync bytes de la chaîne sont majoritairement 0x47.

Le détecteur teste les deux orientations I/Q (directe ou conjuguée), les
rotations de constellation (8PSK : 8 rotations de 45° ; 16QAM : 4 rotations
de 90°) et les décalages de groupe du séquenceur.  La validation finale est
la même que pour le DVB-S : désentrelacement convolutif, Reed-Solomon
RS(204,188), chaîne de sync bytes MPEG-TS et extraction du flux TS.

Le résultat renseigne `dvb_standard="DVB-DSNG"`, `dvb_modulation` (`8PSK`,
`16QAM` ou `QPSK`), `dvb_code_rate`, `dvb_modcod="<modulation> <rendement>"`
et `dvb_iq_inverted`.  Le bloc `dvb` expose aussi la rotation
(`rotation`), le décalage de groupe (`dsngh_group_offset`), le nombre de
paquets RS corrigés (`rs_packets_ok`), le score de synchronisation et
`ts_file`.  Le repli DVB-DSNG peut être désactivé par `--no-dsngh` ; dans la
GUI, la case « Activer le repli DVB-DSNG » pilote la même option.
`test_dvb_dsngh.py` valide les cinq modes 8PSK/16QAM sur des flux MPEG-TS
synthétiques.

### Champs ajoutés à `carriers.json`

```json
{
  "id": 2,
  "is_dvb": true,
  "dvb_standard": "DVB-S2X",
  "dvb_modcod": "QPSK 11/20",
  "dvb_modulation": "QPSK",
  "dvb_pilots": true,
  "dvb_fec_type": "NORMAL",
  "dvb_frame_len": 64890,
  "dvb_n_frames": 83,
  "dvb_n_dummy_frames": 8,
  "dvb_dummy_frame_ratio": 0.0963855421686747,
  "dvb": {
    "detected": true,
    "standard": "DVB-S2X",
    "n_frames": 83,
    "n_dummy_frames": 8,
    "dummy_frame_ratio": 0.0963855421686747,
    "n_null_packets": null,
    "null_packet_ratio": null,
    "modcod": "QPSK 11/20",
    "modcod_key": 136,
    "modulation": "QPSK",
    "pilots": true,
    "fec_type": "NORMAL",
    "metric": 0.974,
    "margin": 0.31,
    "start_symbol": 166410,
    "peak": 27.03,
    "rotation": 0,
    "expected_frame_len": 64890,
    "next_sof": true,
    "n_candidates": 12,
    "reason": null,
    "symbols_file": "symbols/carrier_02.iq",
    "n_symbols_analyzed": 250000,
    "ts_file": null,
    "n_ts_bytes": null
  }
}
```

Exemple de résultat DVB-S :

```json
{
  "id": 5,
  "is_dvb": true,
  "dvb_standard": "DVB-S",
  "dvb_modcod": "QPSK 2/3",
  "dvb_modulation": "QPSK",
  "dvb_code_rate": "2/3",
  "dvb_pilots": null,
  "dvb_n_ts_packets": 86,
  "dvb_n_null_packets": 4,
  "dvb_null_packet_ratio": 0.046511627906976744,
  "dvb": {
    "detected": true,
    "standard": "DVB-S",
    "n_dummy_frames": null,
    "dummy_frame_ratio": null,
    "n_null_packets": 4,
    "null_packet_ratio": 0.046511627906976744,
    "modcod": "QPSK 2/3",
    "modulation": "QPSK",
    "code_rate": "2/3",
    "pilots": null,
    "score": 86,
    "bit_shift": 5,
    "total_sync": 92,
    "n_ts_packets": 86,
    "ts_file": "dvb_s_ts/carrier_05/carrier_05.ts",
    "n_ts_bytes": 16168,
    "reason": null,
    "detector": "DVB-S"
  }
}
```

Les champs `dvb_standard`, `dvb_modcod` et `dvb_pilots` sont les trois
informations demandées ; `dvb_modulation` donne l'ordre de modulation déduit
du MODCOD, et `dvb_code_rate` le rendement DVB-S. Le bloc `dvb` contient les
diagnostics utiles pour comprendre une détection ou une non-détection.
Pour DVB-S/DVB-DSNG, `null_packet_ratio` (ou `dvb_null_packet_ratio`) est le
ratio des paquets TS de PID `0x1FFF` sur l'ensemble des paquets décodés ;
pour DVB-S2/S2X, `dummy_frame_ratio` (ou `dvb_dummy_frame_ratio`) est le
ratio des trames dummy sur le nombre total de trames reçues.

### Entrée attendue

`dvb_detect.py` lit les fichiers `symbols/carrier_XX.iq` produits par
`demodulate.py` : **complex64 little-endian, sans en-tête, 8 octets par
symbole**, un échantillon par symbole. C'est exactement le format attendu par
le détecteur DVB d'origine.

Lorsque l'analyse aveugle ne parvient pas à classer la modulation
(`measured_modulation = "?"`) — typiquement un flux DVB-S2/S2X mêlant des
trames dummy ou plusieurs MODCOD (VCM/ACM) —, `demodulate.py` utilise une
modulation de repli pour extraire quand même les symboles synchronisés : la
constellation candidate de l'analyse, un candidat publié, à défaut QPSK.
Les champs `demodulation.modulation_fallback` et
`demodulation.modulation_fallback_source` documentent ce repli. `dvb_detect.py`
recherche ensuite les motifs SOF+PLS sur ces symboles et remplace la
modulation publiée par celle du PLS majoritaire (`modulation_source =
"dvb_pls"`), tout en conservant `modulation_blind` et l'inventaire
`dvb_modcod_list` / `dvb_modcod_counts`.

---

## Utilisation détaillée

Les scripts s'exécutent depuis le répertoire contenant les données. Chaque
étape lit les sorties de la précédente et enrichit `carriers.json`.

### 1. Simulation — `transponder.py`

```bash
python3 transponder.py --duration 0.1 --seed 1973
python3 transponder.py --carriers 12 --modulations QPSK --qpsk-mode auto --no-show
python3 transponder.py --modulations QPSK --qpsk-mode dvbs
python3 transponder.py --dvb-share 1.0 --dvb-standards S2,S2X
```

| Option | Défaut | Description |
|---|---|---|
| `--duration` | `0.1` | Durée du signal (s) |
| `--f0` | `0` | Fréquence centrale RF de l'acquisition (Hz) |
| `--fs` | `40e6` | Fréquence d'échantillonnage (Hz), soit 40 Msps |
| `--bandwidth` | `40e6` | Bande du transpondeur (Hz) |
| `--min-symbol-rate-kbaud` | `71.4` | Débit symbole minimal des porteuses (kBd) |
| `--max-symbol-rate-kbaud` | `4761.9` | Débit symbole maximal des porteuses (kBd) |
| `--format` | `int16_le` | Format I/Q : `int16_le` ou `float32_le` |
| `--peak-fraction` | `0.5` | Pic visé en fraction de la pleine échelle (6 dB de recul) |
| `--descriptor` | `acquisition.json` | Descripteur d'acquisition (F0, Fs, fichier, format) |
| `--carriers` | aléatoire | Nombre exact de porteuses (1 à 30) |
| `--carriers-min` | `10` | Nombre minimal tiré si `--carriers` est absent |
| `--carriers-max` | `30` | Nombre maximal tiré si `--carriers` est absent |
| `--snr-min-db` | `2` | Borne inférieure globale de SNR (dB) |
| `--snr-max-db` | `20` | Borne supérieure globale de SNR (dB) |
| `--modulations` | toutes | Liste séparée par des virgules |
| `--seed` | `1973` | Graine du générateur aléatoire |
| `--dvb-share` | `0.5` | Fraction DVB-S2/S2X des porteuses **non QPSK** |
| `--dvb-standards` | `S2,S2X` | Normes DVB-S2/S2X simulées |
| `--dvb-pilots` | `auto` | Pilotes DVB-S2/S2X : `auto` (tirage), `0` (aucun) ou `1` (toujours) |
| `--qpsk-mode` | `auto` | `auto` = 1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 QPSK nu ; `dvbs`, `dvbs2` ou `plain` forcent une classe |
| `--no-show` | — | Ne pas afficher le spectre |

Les bornes `--snr-min-db` et `--snr-max-db` encadrent les plages de SNR
nominales par modulation ; si l'intersection est vide, la plage globale
demandée est utilisée. Cela permet de forcer un test à très faible SNR,
même pour les modulations d'ordre élevé.

Pour les porteuses **QPSK**, la répartition est fixée à 1/2 DVB-S,
1/4 DVB-S2/S2X, 1/4 QPSK non structuré. Les porteuses DVB-S utilisent un
rendement de codage tiré parmi 1/2, 2/3, 3/4, 5/6, 6/7 et 7/8 et un décalage
de bits aléatoire. Le 6/7 est l'extension DVB-S/DSNG (motif de poinçonnage
X=100101, Y=111010) et est identifié comme DVB-DSNG. Les porteuses
DVB-S2/S2X utilisent un roll-off de 0,20,
0,25 ou 0,35 (maximum de la norme) et un MODCOD dont la modulation est
démodulable par la chaîne (QPSK, 8PSK, 8APSK, 16APSK, 32APSK, 64APSK). Les
porteuses génériques couvrent un roll-off de **0,05 à 0,40 par pas de
0,05** ; la mesure du roll-off par `analyze.py` accepte la même plage. Les
MODCOD DVB-S2X en 128APSK et 256APSK ne sont pas simulés, mais restent
détectables sur un signal réel.

**Biais DC et transitoire SRRC.** L'entrelaceur convolutif DVB-S démarre
avec des FIFO vides ; sans précaution, ses premiers octets nuls produisent
une longue suite de symboles identiques, donc une raie au centre de la
porteuse. Le simulateur **pré-remplit désormais les FIFO avec des octets
aléatoires** avant l'entrelacement : le flux commence directement sur des
données aléatoires, sans décalage ni rupture de l'alignement RS/sync. La
portion livrée est prélevée **après le transitoire du FIR SRRC** (marge de
`2 × SRRC_SPAN` symboles, début à ≈ 79,5 symboles pour un transitoire de
≈ 32 symboles). Le détecteur DVB-S recherche maintenant l'alignement
bits/octets, il n'exige plus que le flux commence sur le premier symbole de
la chaîne d'émission.

La **queue de flush de l'entrelaceur** (`DEINT_DELAY` octets nuls ajoutés
pour vider les FIFO) est également exclue de la fenêtre livrée : le
simulateur génère assez de symboles utiles **en plus** de cette queue, puis
ne prélève que les `n_symbols` premiers. Sans cela, une durée courte
(0,1 s) pouvait inclure une partie des zéros de flush et produire une raie
au centre de la porteuse DVB-S, en particulier aux rendements 6/7 et 7/8.

La représentativité DVB-S2/S2X du simulateur est volontairement limitée au
**SOF, au PLS, à la modulation de payload et à la longueur de trame**. En
particulier, les pilotes subissent le scrambling de la séquence : leurs
symboles ne sont pas modélisés par une constante. Ils sont remplacés par des
**symboles aléatoires de la même constellation que le payload**, ce qui
conserve la longueur de trame et le flag pilotes du PLS sans créer de raie
artificielle. Avec ou sans pilotes, le SOF/PLS ne produit pas de raie
significative. `--dvb-pilots 0` permet de simuler un flux sans pilotes ;
`auto` conserve le tirage aléatoire. `test_dc_bias.py` vérifie ces
propriétés (DVB-S tous rendements, DVB-S2/S2X avec et sans pilotes,
transitoire SRRC et détection DVB-S avec décalage de symboles).

### 2. Détection — `detect.py`

```bash
python3 detect.py
python3 detect.py --descriptor acquisition.json
python3 detect.py --no-show --threshold-db 1.0
# raies étroites accolées : PSD fine et séparation au bin
python3 detect.py --target-df-hz 150 --psd-min-averages 32 \
    --min-peak-distance-hz 0 --min-bandwidth-hz 1000
```

Le fichier I/Q est lu selon `signal_file`, `format` et `scale` du
descripteur : `int16_le` ou `float32_le`. La PSD est estimée par Welch à
partir de `Fs`, le plancher de bruit par un OS-CFAR, puis les maxima
significatifs sont associés à un support fréquentiel. `carriers.json`
reçoit `center_freq_hz`, `center_freq_rf_hz` (`F0 + center_freq_hz`),
`bandwidth_hz`, `occupied_band_hz`, `snr_db`, `peak_psd_db`,
`noise_psd_db`, `cfar_margin_db`, etc. Pour un signal réel,
`--descriptor` remplace `--params` : le format, le nom du fichier I/Q,
`F0` et `Fs` suffisent.

Deux modes CFAR sont disponibles :

- **`auto`** (défaut) : passe grossière d'occupation, masque des porteuses,
  recalcul du plancher sur les bins non masqués, puis segmentation et
  association des pics. Ce mode est conçu pour les porteuses larges
  (5, 10, 15 MHz) et les plateaux peu contrastés. Deux pics sont réunis
  lorsque le creux qui les sépare descend de moins de `--merge-dip-db` sous
  **le plus fort des deux** (ondulations d'une porteuse faible), ou lorsque
  le creux reste au-dessus de `seuil + 2 × merge-dip-db` tout en représentant
  plus de 40 % du plus petit pic (plateau continu d'une porteuse large).
  La borne `2 × merge-dip-db` évite de fusionner trois porteuses réelles dont
  le creux redescend à quelques dB du plancher, tout en conservant la fusion
  d'un plateau ondulé dont le creux reste haut au-dessus du bruit (cas réel
  test4 : 3 sous-porteuses à −37/−36,7/−36,2 MHz, creux à ~4 dB, séparées ;
  bloc de 17 MHz à creux 11–15 dB, conservé).
  Un trou *sous le seuil* ne peut relier deux tronçons que s'il fait moins de
  1,5 MHz : cela évite de fabriquer une fausse porteuse large à partir de
  deux fluctuations de bruit éloignées. Enfin, les supports voisins sont
  découpés au minimum de la statistique entre leurs pics, afin qu'aucune
  case ne soit revendiquée par deux porteuses. Un support qui contient moins
  de puissance que le seul bruit est rejeté (pas de SNR négatif publié).
  Si `auto` ne
  détecte **aucune** porteuse, `detect.py` retente automatiquement en mode
  `radiometer` : cela couvre le cas d'une porteuse unique très large à
  faible SNR, où le CFAR local n'a plus de référence de bruit. Le repli est
  signalé par `fallback_from = "auto"` dans le JSON de détection.
- **`radiometer`** : plancher global robuste (bords de bande / queue basse),
  puis intégration de l'énergie sur un banc de largeurs. Ce mode cible les
  cas difficiles : une seule porteuse occupant jusqu'à **80–90 % de la
  bande**, ou des porteuses à **2 dB de SNR**. Il n'est pas destiné aux
  transpondeurs multi-porteuses, pour lesquels `auto` reste préférable.
- **`fixed`** : ancien OS-CFAR à fenêtre fixe, conservé pour comparaison.

Options associées : `--cfar-mode`, `--coarse-threshold-db`,
`--merge-dip-db` (profondeur du creux sous le plus fort des deux pics),
`--merge-max-gap-ratio` (largeur du creux pour la clause de continuité),
`--radiometer-sigma`, `--radiometer-min-snr-db` et
`--radiometer-max-bw-fraction`.
`test_cfar_wide.py` valide `auto` sur 5/10/15 MHz et `radiometer` sur une
porteuse à 80 % de la bande, des SNR de 2 dB et un cas bruit seul.
`test_detection_segmentation.py` couvre spécifiquement la réparation d'une
porteuse faible découpée, la séparation de quatre porteuses voisines aux
supports recouvrants et la stabilité d'une porteuse large.

#### Détection U-Net 1D (optionnelle)

Le détecteur CFAR peut être remplacé par le **U-Net 1D** développé dans le
dépôt voisin `RF_ML_detection` :

```bash
python3 detect.py --detector unet \
    --descriptor acquisition.json \
    --unet-checkpoint ../RF_ML_detection/runs/unet_2500/best.pt
```

Le U-Net a été entraîné sur des PSD moyennées de transpondeurs simulés
(80 MHz / 72 MHz, 8192 bins, 10 à 50 porteuses). Pour une acquisition, la
PSD est recalculée avec la même convention (Welch, Hann, 50 % de
recouvrement), recadrée sur `bandwidth_hz` et rééchantillonnée à environ
9,77 kHz/bin avant l'inférence. Le masque binaire est ensuite post-traité
(seuil, largeur minimale, trous) et converti en intervalles.

Options principales : `--unet-repo`, `--unet-checkpoint`,
`--unet-threshold`, `--unet-min-interval-bins`, `--unet-max-hole-bins`,
`--unet-device`, `--unet-min-snr-db`, `--unet-nperseg`,
`--unet-max-segments`, `--unet-refine-edges` /
`--no-unet-refine-edges`. Les intervalles dont le SNR est négatif sont
rejetés (`--unet-min-snr-db`, défaut 0 dB), comme le fait le CFAR ; les
compteurs `unet.n_raw_carriers`, `unet.n_kept_carriers` et
`unet.n_rejected_carriers` documentent le filtrage.

Par défaut, les intervalles bruts du U-Net sont **affinés sur les fronts de
la PSD** : le masque du réseau est lissé de quelques bins, et une largeur
trop grande fausse l'estimation du rythme symbole par `analyze.py`. Le JSON
conserve les deux versions (`unet.raw_intervals_hz`,
`unet.refined_intervals_hz`, et `unet_raw_bandwidth_hz` par porteuse).
`--no-unet-refine-edges` conserve le masque brut. Le plancher de bruit est
publié dans l'unité absolue du signal (`noise_psd_db`), comme pour le CFAR,
afin que `channelize.py` et `analyze.py` restent compatibles.

L'option est aussi disponible dans l'orchestrateur
(`orchestrator.py --detector unet --unet-checkpoint ...`) et dans la GUI,
via le champ « Détecteur » de l'onglet Détection. La GUI et l'orchestrateur
utilisent l'interpréteur Python qui les lance : pour le U-Net, cet
interpréteur doit voir PyTorch.

Le mode U-Net reste **optionnel** : il nécessite PyTorch
(`pip install -r requirements-unet.txt` pour une installation générique)
et le dépôt `RF_ML_detection` (ou la variable `RF_ML_DETECTION_DIR`). Pour
le GPU CUDA 13.2 (testé avec une RTX A5000) :

```bash
source .venv/bin/activate
pip install -r requirements-unet-cu132.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`--unet-device auto` sélectionne CUDA dès qu'il est disponible ;
`--unet-device cuda` le force. La GUI et l'orchestrateur utilisent
l'interpréteur Python qui les lance : lancez-les depuis le `.venv` où
PyTorch CUDA est installé. Sans PyTorch, `detect.py` continue de
fonctionner en CFAR ; l'option U-Net affiche une erreur explicite. Le
CFAR reste le mode de référence pour les porteuses uniques très larges, les
faibles SNR et les signaux réels hors distribution d'entraînement.
`test_unet_detector.py` vérifie l'affinage PSD et, si PyTorch et le
checkpoint sont présents, une vue simulée et la capture réelle 32APSK 11/15.

#### Résolution de la PSD et séparation des raies

Trois leviers exposent la résolution sans modifier le comportement par
défaut (`df ≈ 6 kHz`, distance de 100 kHz, largeur minimale de 20 kHz) :

- `--target-df-hz` : résolution visée de la PSD de Welch. Une valeur plus
  faible affine la PSD, dans la limite de `--psd-min-averages` (défaut 32).
  La longueur de segment n'est plus plafonnée à 16384 échantillons : à
  40 MHz, `--target-df-hz 150 --psd-min-averages 32` donne `nperseg=262144`,
  `df=152,6 Hz` et 126 moyennes. L'ancien plafond interdisait toute
  résolution meilleure que `Fs/16384`.
- `--min-peak-distance-hz` : distance minimale entre deux pics retenus
  (défaut 100 kHz). `0` laisse la séparation descendre à deux bins, seule
  façon de séparer des porteuses accolées à quelques dizaines de kHz.
- `--min-bandwidth-hz` : largeur minimale publiée (défaut 20 kHz). La
  résolution impose de toute façon `max(min_bandwidth_hz, 2 × df)`.

Chaque porteuse publie `frequency_resolution_hz` et
`bandwidth_resolution_limited` (vrai lorsque `B ≤ 8 × df`, soit deux lobes
principaux de Hann) : une bande plus fine que la réponse de la fenêtre est
signalée, jamais présentée comme une mesure résolue. Le bloc `spectrum` du
JSON expose `nperseg`, `n_segments`, `frequency_resolution_hz`,
`target_df_hz`, `min_averages` et `auto_nperseg` ; le bloc `detection`
expose les seuils effectifs (`effective_min_bandwidth_hz`,
`effective_min_peak_distance_hz`, `resolution_limit_bandwidth_hz`,
`n_resolution_limited`). Le zero-padding n'est pas utilisé : il n'ajoute
aucune information de résolution.

`test_p0_resolution.py` vérifie le choix de `nperseg`, la séparation de
deux raies à 30 kHz, l'indicateur `bandwidth_resolution_limited` et la
conservation du comportement par défaut.

### 3. Canalisation — `channelize.py`

```bash
python3 channelize.py
python3 channelize.py --oversampling 2.5 --no-plot
```

Chaque porteuse est filtrée dans le domaine fréquentiel puis décimée. Le
suréchantillonnage par défaut de **2,5×** la bande occupée évite le repliement
des statistiques `Re(y)²` / `Im(y)²` utilisées pour distinguer QPSK et OQPSK.

Le filtre de canal n'est plus dimensionné sur la seule bande détectée :

- une **PSD de Welch** dédiée (segment de `2**17` points) raffine le bord de
  chaque support au niveau *plancher + 1,25 dB* ; ce raffinement n'est retenu
  que si le plateau dépasse le bruit de 12 dB et si la largeur reste dans
  `[0,50 ; 1,15] × B_détectée` (`bandwidth_refined_hz`,
  `bandwidth_refined_used`) ;
- le filtre applique une marge de **10 %** (`--filter-margin`) à la largeur
  raffinée. Pour une porteuse non raffinée, l'ancienne marge absolue de
  100 kHz reste appliquée par sécurité ;
- si une voisine est plus proche que la demi-largeur visée, le filtre est
  **borné au bord rapproché du voisin** : il ne peut plus englober son lobe
  principal. Le drapeau `channel_filter_reduced_by_neighbor` et les champs
  `adjacent_contamination_db` / `_uncapped` mesurent la puissance du voisin
  qui reste dans le filtre (et celle qui aurait fui sans le bornage).

Le raffinement peut être désactivé avec `--no-support-refinement`. Le signal
d'entrée (`int16_le` ou `float32_le`) est converti une seule fois en
flottants ; les canaux sont écrits en **float32_le** et les étapes suivantes
les lisent directement, sans requantification int16.

### 4. Analyse — `analyze.py`

```bash
python3 analyze.py
python3 analyze.py --no-plot
```

Mesure du rythme symbole (largeur à -3 dB puis cyclospectre), du roll-off
(ajustement SRRC, plage 0,05 à 0,40) et de la modulation (moments d'ordre
4/8, raie `4f`, comparaison des cyclospectres I/Q).

Trois contrôles supplémentaires évitent de publier une mesure fausse :

- **P1 — bruit / non modulé.** La distance KS à une enveloppe de Rayleigh,
  la fraction annulaire 0,8–1,2, la kurtosis avec intervalle de confiance,
  la planarité de la PSD et la proéminence cyclospectrale décident
  `signal_kind = carrier | noise | unknown`. Un canal `noise` est publié
  avec `modulation = "?"` et une confiance nulle, au lieu d'une 32APSK à
  1,00.
- **P2 — ajustement de constellation.** Les symboles sont filtrés par un
  SRRC adapté puis prélevés au meilleur des 16 calages temporels (entropie
  minimale de `|s|`, avec un mode Q décalé d'un demi-symbole pour OQPSK).
  Un mélange gaussien 1D à variance partagée compte les anneaux (BIC), puis
  la distance KS aux gabarits QPSK/8PSK/8APSK/16QAM/16APSK/32APSK/64APSK
  tranche la famille. Pour les APSK, plusieurs variantes de rapports de
  rayons sont comparées par famille (8APSK 2+4+2 100/180 et 104/180,
  16APSK 2/3 à 9/10, 32APSK DVB-S2 et 4+8+4+16 DVB-S2X 128/180, 132/180,
  140/180, 64APSK 16+16+16+16, 4+12+20+28 et 8+16+20+20) ; la variante retenue est publiée
  dans `modulation_constellation_variant`, avec
  `modulation_ring_ratios` et `modulation_ring_counts`, ce qui permet à
  `demodulate.py` de reconstruire la constellation exacte du MODCOD.
  QPSK/OQPSK restent départagés par les raies I²/Q². En cas de
  désaccord avec les moments, le JSON expose `modulation_blind`,
  `modulation_source`, `modulation_conflict` et les paramètres du fit ;
  un fit de qualité insuffisante produit `modulation = "?"`, jamais une
  décision forcée.
- **P3 — biais du filtre de canal.** Un contre-essai du roll-off sur une
  bande réduite (`rolloff_guard_raw`, `rolloff_consistency`) et la
  cohérence `Rs` cyclospectre/PSD (`symbol_rate_consistency`) déterminent
  `rolloff_locked`. La saturation aux bornes (`rolloff_saturated`) et la
  troncature de la transition SRRC par le filtre de canal
  (`rolloff_truncated`) sont explicitement publiées. Pour DVB, le
  roll-off est ramené à 0,20/0,25/0,35 (0,35 pour DVB-S) avec publication
  du résidu (`rolloff_dvb_residual`) et de la valeur mesurée d'origine.
- **P8 — timing non fiable et ambiguïté.** Quand le pic cyclospectral est
  sous le seuil (`symbol_timing_reliable = false`), la modulation n'est
  plus publiée avec une confiance élevée. Si le fit radial désigne une
  famille d'amplitude (16QAM/16APSK/32APSK) alors que les moments disent
  QPSK, la famille la plus probable est publiée avec
  `modulation_ambiguous = true`, `modulation_label = "16APSK?"` et la
  liste `modulation_candidates` (test4 : 16APSK/16QAM à 12–13 dB). Un
  ajustement radial insuffisant reste `modulation = "?"`.
- **P8 — bruit de phase.** La largeur à −10 dB de la raie M-ième des
  symboles donne `phase_noise_linewidth_hz` (ramenée à la porteuse) et
  `phase_noise_flag` au-delà de 12 Hz pour les PSK (30 Hz pour les
  familles QAM/APSK, dont la raie est naturellement plus large). Un signal
  propre reste à ~3–6 Hz ; les QPSK affectées du cas réel test4 atteignent
  35–44 Hz. La GUI et `summarize.py` affichent « bruit de phase » et
  « timing non fiable » sur la vignette.
- **P8 — OQPSK bas SNR.** Une constellation d'amplitude calculée en
  échantillonnage **aligné** ne masque plus une OQPSK : si le rapport
  d'énergie I/Q à T/2 vaut ~1 (`offset_ratio`) ou si les moments
  désignent OQPSK, la modulation publiée reste `OQPSK?`
  (`modulation_source = "oqpsk_evidence"`), et non `16QAM?`. Sans cette
  règle, les deux raies d'une OQPSK échantillonnée au même instant
  forment deux nuages elliptiques (horizontal ou vertical) que le fit
  radial prend pour deux anneaux 16QAM. La démodulation OQPSK prélève
  alors Q à +T/2 et retrouve les quatre amas.

Le coût de l'analyse est borné sans changer la mesure de `Rs`/`α` :

- la FFT du cyclospectre est calculée sur un **bloc central** de
  `2**20` échantillons au plus (`--cyclo-max-samples`, `0` = illimité) ;
  le calage temporel est ramené à l'origine du canal
  (`cyclospectrum_block_start_s`) ;
- les moments d'ordre élevé utilisent au plus `2**17` symboles centrés
  (`--feature-max-symbols`, `0` = illimité) ;
- les porteuses sont analysées en parallèle avec `ProcessPoolExecutor`
  (`--jobs`, `0` = tous les cœurs, `1` = séquentiel).

Sur la capture réelle de 93,33 Msps (32 porteuses après correction de la
segmentation, dont une de 17 MBd), l'analyse passe d'environ **11 min à 24 s**
avec 16 processus (P4/P7 puis P1/P2/P3).
`test_p4_p7.py` vérifie le raffinement (plateau synthétique), le bornage du
filtre au bord d'une voisine, la mesure de contamination, le recouvrement
irréductible, la conservation de `Rs`/`α` sur bloc borné et l'égalité des
mesures entre analyse séquentielle et parallèle. `test_p1_p2_p3.py` couvre
le bruit seul, les huit modulations à α = 0,20/0,40 et SNR 4/10/20 dB, le
rejet d'un fit de constellation incohérent, le verrouillage/saturation/
troncature du roll-off et le calage DVB.

### 5. Démodulation — `demodulate.py`

```bash
python3 demodulate.py
python3 demodulate.py --sps 8 --no-plot
```

Correction du CFO grossier puis fin (puissance M-ième), filtre adapté SRRC,
prélèvement des symboles aux instants fournis par la phase du pic
cyclospectral. La recherche CFO résiduelle est de **100 kHz** par défaut
(`--cfo-search-khz`), ce qui couvre l'erreur de centre PSD des porteuses
larges. Le cas OQPSK est traité spécifiquement. Écrit les symboles
complex64 et les bits.

Quand `symbol_timing_reliable` est faux, le calage n'est plus pris dans le
cyclospectre : une recherche aveugle balaie une période symbole en
minimisant la dispersion radiale (invariante au CFO), puis raffine le Rs si
l'analyse était en `psd_fallback`. Le JSON publie `timing_source =
blind_radial`, `timing_unreliable`, `timing_search_metric` et
`timing_refinement_symbols`.

Après correction du CFO/phase, un **suivi de phase par blocs** de 4096
symboles est calculé ; il n'est conservé que si l'EVM progresse d'au moins
0,5 %. Les champs `phase_tracking_applied`, `phase_tracking_evm_before` et
`phase_tracking_evm_after` documentent la décision. Cela rétablit des
constellations QPSK cohérentes sur les porteuses affectées par un bruit de
phase lent (cas réel test4). `test_p8_timing.py` couvre l'arbitrage
16APSK/16QAM, l'indicateur de bruit de phase, la récupération d'un timing
faux et l'orientation de la constellation après suivi de phase.

### 6. Détection DVB — `dvb_detect.py`

```bash
python3 dvb_detect.py
python3 dvb_detect.py --carriers carriers.json --pfa 1e-6
python3 dvb_detect.py --symbols-dir symbols --max-candidates 64
python3 dvb_detect.py --no-dvbs
python3 dvb_detect.py --no-dsngh
```

| Option | Défaut | Description |
|---|---|---|
| `--carriers` | `carriers.json` | Fichier à enrichir |
| `--symbols-dir` | chemins du JSON | Répertoire des `carrier_XX.iq` |
| `--pfa` | `1e-6` | Probabilité de fausse alarme SOF |
| `--rm-metric-ratio` | `0.55` | Corrélation PLS minimale |
| `--max-candidates` | détecteur | Nombre de pics SOF examinés |
| `--no-dvbs` | — | Désactive le second recours DVB-S |
| `--no-dsngh` | — | Désactive le repli DVB-DSNG (8PSK/16QAM et QPSK après DVB-S) |
| `--dvbs-min-symbols` | `8000` | Seuil minimal pour tenter DVB-S ou DVB-DSNG |
| `--ts-dir` | `dvb_s_ts` | Répertoire des trames MPEG-TS DVB-S/DVB-DSNG (relatif au run) |
| `--frames-dir` | `dvb_frames` | Répertoire des inventaires JSON de trames DVB-S2/S2X (relatif au run) |
| `--jobs` | `0` | Processus de détection en parallèle (`0` = tous les cœurs, `1` = séquentiel) |
| `--quiet` | — | Réduit les messages |

Les porteuses sont traitées en parallèle par `ProcessPoolExecutor` (voir
`--jobs` et le bloc `dvb_detection.parallelization`). Le repli DVB-DSNG QPSK
n'est pas rejoué lorsqu'un essai DVB-S vient déjà d'échouer sur la même
porteuse, puisque les deux détecteurs sont identiques pour ce mode ; il reste
actif lorsque `--no-dvbs` désactive explicitement DVB-S.

Le script met à jour `carriers.json` de façon atomique et ajoute un bloc
`dvb_detection` au niveau supérieur (nombre de détections, répartition
DVB-S/DVB-DSNG/S2/S2X, trames TS écrites, erreurs, disponibilité des
dépendances DVB-S). Quand un en-tête est valide, la modulation du PLS devient la valeur
publiée (`modulation_source = "dvb_pls"`, `modulation_blind` conservé) et
le roll-off est calé sur 0,20/0,25/0,35 avec `rolloff_dvb_residual` ; le
verrou de mesure reste refusé si le canal était déjà tronqué.

#### Inventaire des MODCOD (VCM/ACM)

Le détecteur ne publie pas seulement le MODCOD de la meilleure trame : il
inventorie **tous les PLS acceptés** dans le flux. Par porteuse :

- `dvb_modcod_list` : noms uniques triés par nombre de décodages
  (`["QPSK 2/3", "8PSK 3/4", "DUMMY"]`) ;
- `dvb_modcod_counts` : nombre de trames par nom ;
- `dvb_multi_modcod` : vrai si plusieurs MODCOD ou `DUMMY` coexistent ;
- `dvb_multi_pls` : vrai si au moins un PLS **non dummy** diffère du PLS
  majoritaire (flag `MULTI` de la GUI) ;
- `dvb_dummy_present` : vrai si au moins une trame dummy a été vue (flag
  `DUMMY` de la GUI) ;
- `dvb_majority_modcod`, `dvb_majority_frame_type`,
  `dvb_majority_fec_type`, `dvb_majority_pilots` : caractéristiques du
  PLS majoritaire (les dummy ne participent pas au vote ; un flux 100 %
  dummy donne `DUMMY`) ;
- `dvb_modcod` reste le MODCOD de la trame la mieux notée ;
- `dvb_n_dummy_frames` : nombre de trames dummy reçues ;
- `dvb_dummy_frame_ratio` : ratio `dvb_n_dummy_frames / dvb_n_frames`
  (entre 0 et 1).

Le terminal affiche une ligne `MODCODs PLS (VCM/ACM) : …` et une ligne
`PLS majoritaire : … [DUMMY] [MULTI]`. Dans la GUI, la colonne
`MODCODs (PLS)` garde la liste complète et la colonne `PLS majoritaire`
affiche MODCOD, type de trame, pilotes et les flags `DUMMY`/`MULTI` ;
`summarize.py` reprend ce résumé. L’inventaire est borné par
`--max-candidates` (nombre de pics SOF examinés) ; l’augmenter permet de
couvrir davantage de trames d’un long flux VCM.

#### Inventaire JSON des trames

Pour chaque porteuse DVB-S2/S2X, `dvb_detect.py` écrit
`dvb_frames/carrier_XX.json` (répertoire configurable par
`--frames-dir`). Le chemin relatif est publié dans `dvb_frames_file` et
le nombre de trames dans `dvb_n_frames`. Le fichier contient :

```json
{
  "carrier_id": 0,
  "standard": "DVB-S2",
  "symbols_file": "symbols/carrier_00.iq",
  "n_frames": 2,
  "frames": [
    {"sof_symbol_index": 0, "frame_len_symbols": 33282,
     "modcod": "QPSK 1/4", "frame_type": "normal",
     "fec_type": "NORMAL", "pilots": true, "dummy": false,
     "standard": "DVB-S2"},
    {"sof_symbol_index": 33282, "frame_len_symbols": 3330,
     "modcod": "DUMMY", "frame_type": "dummy",
     "fec_type": "DUMMY", "pilots": false, "dummy": true,
     "standard": "DVB-S2"}
  ]
}
```

`frame_len_symbols` est la longueur totale SOF + PLS + charge utile +
pilotes. Un fichier est produit même lorsqu’aucune trame n’est acceptée
(`n_frames = 0`).

#### Trames dummy DVB-S2 / DVB-S2X

Une trame dummy est un PLHEADER suivi de **36 slots de symboles non
modulés**, soit `37 × 90 = 3330` symboles. Son PLS vaut 0 et son MODCOD
vaut 0D. EN 302 307-1 Table 12 réserve explicitement MODCOD 0D à la trame
dummy, en DVB-S2 comme en DVB-S2X ; la QPSK 1/4 est le MODCOD 1D. Il n'y
a donc pas d'ambiguïté : un PLS 0 est publié directement comme `DUMMY`,
avec `dummy = true`, `frame_type = "dummy"`, `dvb_modcod = "DUMMY"` et
`dvb_frame_len = 3330`. Le mot PLS dummy est identique en S2 et S2X. Sur
une trame dummy, la charge utile non modulée ne fournit aucune référence
de phase : la phase absolue du PLS peut être décalée de π/2 ou de π par
rapport au pic SOF. Le détecteur balaie donc les huit rotations et retient
la meilleure corrélation avec le mot PLS 0 ; la norme déjà décodée
(S2/S2X) est conservée, sinon l'étiquette est alignée sur la norme
majoritaire du flux. La dispersion complexe du payload reste exposée à
titre diagnostique (`payload_flatness`), mais ne sert plus à distinguer
une dummy d'une QPSK 1/4.

`DUMMY` apparaît aussi dans `dvb_modcod_list` / `dvb_modcod_counts`.

Une trame dummy ne porte pas de modulation de charge utile : la modulation
mesurée par `analyze.py` est **conservée** (`modulation_source =
"dvb_dummy"`) au lieu d'être remplacée par une modulation de payload. Le compteur
`dvb_detection.n_dummy` compte les porteuses où **au moins une** trame
dummy a été vue ; `dvb_dummy_present` porte ce flag par porteuse (tandis
que `dvb_dummy` reste vrai si la meilleure trame est dummy). `dvb_frame_type`
et `dvb_n_frames` complètent le résumé.

`test_dvb_dummy.py` vérifie trois trames dummy DVB-S2, une trame QPSK 1/4
normale (MODCOD 1D), les champs de `detect_one` et l'intégration
`detect_carriers_dvb`. `test_dvb_modcod_list.py` vérifie l'inventaire VCM
DVB-S2 (QPSK 1/4, 8PSK 3/5, 16APSK 2/3), l'inventaire VCM DVB-S2X
(QPSK 13/45, 8PSK 23/36, 16APSK 1/2-L), les trames dummy S2 et S2X,
l'inventaire par trame (index SOF, longueur, pilotes), les flags
`DUMMY`/`MULTI` et le fichier `dvb_frames/carrier_00.json`. Le PLS 0 des
trames dummy est ajouté aux codebooks S2 et S2X et publié comme `DUMMY`.

### 7. Synthèse — `summarize.py`

```bash
python3 summarize.py --no-show
```

Produit `summary.png` : spectre du transpondeur avec bandes colorées par
porteuse, plancher de bruit en pointillés, et une vignette par porteuse
(Fc, Rs, roll-off, modulation, constellation, et informations DVB regroupées
sur une seule ligne). Le petit trait coloré en haut de chaque bande marque
la fréquence centrale de la porteuse ; ce n'est pas une raie du signal.

---

## Fichiers et formats

### Signal global

| Fichier | Format |
|---|---|
| `signal.bin` | I/Q entrelacés little-endian, soit **int16** signés (`int16_le`), soit **float32** (`float32_le`) : `I0, Q0, I1, Q1, …` |
| `acquisition.json` | Descripteur d'acquisition : `f0_hz`, `sample_rate_hz`, `signal_file`, `format`, `bandwidth_hz`, échelle, nombre d'échantillons |
| `signal_params.json` | Paramètres complets de la simulation : `sample_rate_hz`, `duration_s`, porteuses simulées, format, échelle, plancher de bruit, bloc `dvb` |

### Canaux par porteuse

| Fichier | Format |
|---|---|
| `channels/carrier_XX.bin` | I/Q entrelacés **float32 little-endian** (`complex64`), centrés en bande de base |
| `carriers.json` | Détection + canalisation + analyse + démodulation + DVB, par porteuse |

### Symboles démodulés

| Fichier | Format |
|---|---|
| `symbols/carrier_XX.iq` | Brut sans en-tête, **complex64** : `float32 I` puis `float32 Q` par symbole (8 octets/symbole), puissance moyenne unitaire |
| `symbols/carrier_XX.bits.txt` | Une chaîne de bits par symbole, avec en-tête de codage |
| `symbols/carrier_XX.bitstream.txt` | Flux de bits concaténé (les retours à la ligne ne font pas partie des données) |

### Trames MPEG-TS DVB-S

| Fichier | Format |
|---|---|
| `dvb_s_ts/carrier_XX/carrier_XX.ts` | Trames MPEG-TS désembrouillées (paquets de 188 octets), une par porteuse DVB-S détectée |

Le sous-répertoire `carrier_XX` permet d'identifier la porteuse d'origine.
Seules les porteuses effectivement décodées en DVB-S produisent un fichier.

### Arborescence d'un run

```
runs/run_YYYYMMDD_HHMMSS_seed<graine>/
├── signal.bin
├── acquisition.json
├── signal_params.json
├── spectrum.png
├── carriers.json
├── detection.png
├── channels/
│   ├── carrier_00.bin
│   └── ...
├── channels.png
├── analysis.png
├── cyclospectrum.png
├── symbols/
│   ├── carrier_00.iq
│   ├── carrier_00.bits.txt
│   ├── carrier_00.bitstream.txt
│   └── ...
├── constellations.png
├── dvb_s_ts/
│   └── carrier_05/
│       └── carrier_05.ts
├── summary.png
├── orchestrator.log
└── orchestrator_run.json
```

`orchestrator_run.json` est le manifeste du run : graine, commandes exécutées,
durées, statuts et sorties attendues. Il permet de rejouer une exécution à
l'identique.

---

## Modulations et démodulation

| Modulation | Bits/symbole | Codage |
|---|:---:|---|
| QPSK | 2 | Gray sur les signes I/Q |
| OQPSK | 2 | Même table que QPSK, voie Q retardée d'un demi-symbole |
| 8PSK | 3 | Gray autour du cercle |
| 8APSK | 3 | DVB-S2X 2+4+2 (Table 10a), index binaire naturel |
| 16QAM | 4 | Gray sur chaque voie I et Q |
| 16APSK | 4 | Index binaire naturel (non Gray), anneaux 4 + 12 |
| 32APSK | 5 | Index binaire naturel (non Gray), anneaux 4 + 12 + 16 ou 4+8+4+16 S2X |
| 64APSK | 6 | DVB-S2X 16+16+16+16, 4+12+20+28 ou 8+16+20+20, index binaire naturel |

L'ordre des bits est **MSB d'abord**. La phase absolue est résolue à une
symétrie près (π/2 pour QPSK/OQPSK/16QAM/16APSK/32APSK et 64APSK, π/4 pour
8PSK, π/2 pour 8APSK), car le signal ne contient pas de préambule connu.

---

## Banc de test DVB

Le banc de test d'origine est conservé dans `dvb_test_bench.py` :

```bash
python3 dvb_test_bench.py
python3 dvb_test_bench.py resultats.csv
```

Il couvre 28 MODCOD DVB-S2, 55 valeurs PLS DVB-S2X (normales ou courtes) et la
classe `AUTRE`, soit 84 classes et 252 cas, avec matrice de confusion
complète, rotations `k·π/2`, départs hors SOF et export CSV.

Le type de FECFRAME (`NORMAL` ou `SHORT`) est décodé depuis le PLS, utilisé
pour calculer la longueur de trame attendue et vérifier le SOF suivant, puis
exposé dans `carriers.json` (`dvb_fec_type`, `dvb_frame_len`, et
`dvb.fec_type` / `dvb.expected_frame_len`). Pour DVB-S2X, le type est imposé
par la table des MODCOD (Table 17a) et non par un champ libre du simulateur.

Le détecteur DVB-S (`detecteur_dvbs.py`) et sa chaîne d'émission
(`simulateur_dvbs.py`) sont repris du projet `détecteur_DVB-S`. Leur banc de
test d'origine (`test_detection_dvbs.py`) reste exécutable depuis ce projet
source avec les dépendances `commpy`/`reedsolo`.

---

## Reproductibilité

- `transponder.py` utilise une graine explicite (`--seed`, défaut `1973`).
- `orchestrator.py` tire une graine aléatoire au démarrage et l'écrit dans le
  nom du run, le journal et le manifeste. Utiliser `--seed` pour la réimposer.
- Chaque run est isolé dans `runs/`, ce qui évite d'écraser les résultats
  précédents.
- Les étapes peuvent être relancées indépendamment tant que `carriers.json`
  et les fichiers associés sont présents.

---

## Structure du dépôt

```
.
├── transponder.py                # Étape 1 — simulation du transpondeur + DVB
├── acquisition.py                # Descripteur d'acquisition (F0, Fs)
├── detect.py                     # Étape 2 — détection CFAR ou U-Net
├── unet_detector.py              # Détection U-Net 1D (optionnelle)
├── test_unet_detector.py         # Validation de l'option U-Net
├── channelize.py                 # Étape 3 — filtrage et décimation
├── analyze.py                    # Étape 4 — Rs, roll-off, modulation
├── demodulate.py                 # Étape 5 — symboles et bits
├── dvb_detect.py                 # Étape 6 — détection DVB-S/DSNG/S2/S2X
├── detecteur_dsngh.py            # Détecteur DVB-DSNG (8PSK/16QAM)
├── test_dvb_dsngh.py             # Validation des modes DVB-DSNG
├── summarize.py                  # Étape 7 — figure de synthèse
├── orchestrator.py               # Pipeline complet
├── characterization_gui.py       # Interface Tkinter de pilotage
├── test_cfar_wide.py             # Validation CFAR des porteuses larges
├── test_detection_segmentation.py # Validation segmentation/association des pics
├── test_dc_bias.py               # Validation biais DC, SRRC et offsets DVB-S
├── test_p4_p7.py                 # Validation voisinage (P4) et performance (P7)
├── test_p1_p2_p3.py              # Validation bruit, constellation, roll-off
├── detector.py                   # Détecteur SOF + PLS (DVB-S2/S2X)
├── dvb_tables.py                 # Tables ETSI EN 302 307-1/-2
├── simulator.py                  # Simulateur de trames DVB-S2/S2X
├── detecteur_dvbs.py             # Détecteur MPEG-TS DVB-S
├── simulateur_dvbs.py            # Chaîne d'émission DVB-S
├── dvb_test_bench.py             # Banc de test du détecteur DVB-S2/S2X
├── detect_and_analyze_carriers.md  # Spécification d'origine
└── README.md
```

Les sorties générées (`runs/`, `channels/`, `symbols/`, `*.bin`, `*.png`,
`*.log`, `*.json` de résultats) ne sont pas versionnées : voir `.gitignore`.

---

## Limites

- Le détecteur DVB-S2/S2X ne démodule pas la charge utile : il ne lit que
  l'en-tête PL de 90 symboles.
- Les trames VL-SNR DVB-S2X (PLS 129/131) ne sont pas couvertes.
- La simulation DVB-S2/S2X du transpondeur se limite aux MODCOD dont la
  modulation est démodulable par la chaîne (QPSK, 8PSK, 8APSK, 16APSK,
  32APSK, 64APSK).
- Le second recours DVB-S et le repli DVB-DSNG QPSK ne s'appliquent qu'aux
  porteuses classées QPSK après `analyze.py`. Une confusion QPSK/OQPSK en
  amont peut donc empêcher leur déclenchement.
- Le repli DVB-DSNG 8PSK/16QAM ne s'applique qu'aux porteuses classées 8PSK
  ou 16QAM après `analyze.py` (une modulation mal classée n'est pas
  rattrapée).
- Les fichiers I/Q pris en charge sont entrelacés et little-endian, en
  **int16** (`int16_le`) ou **float32** (`float32_le`). Les formats
  propriétaires de numériseur (fichiers à en-tête, big-endian, séries
  complexes séparées, etc.) doivent être convertis au préalable.
- La détection DVB-S est plus exigeante que DVB-S2/S2X : elle nécessite
  plusieurs paquets MPEG-TS consécutifs. Aux SNR faibles et aux rendements
  élevés (5/6, 7/8), ou sur les porteuses très courtes, elle peut échouer
  même si le signal est bien DVB-S. La probabilité de détection augmente avec
  la durée du signal et avec les rendements 1/2 à 3/4.
- Le démarrage de l'entrelaceur convolutif DVB-S consomme plusieurs dizaines
  de milliers de symboles. Le simulateur avertit lorsqu'une porteuse DVB-S
  est trop courte pour que la détection dispose d'une marge utile suffisante
  après ce transitoire. Le remède recommandé est d'augmenter `--duration`
  (0,3 s ou plus), sans filtrer ni altérer le signal simulé.
- Les signaux DVB-S/S2/S2X peuvent présenter des raies spectrales réelles au
  voisinage de la porteuse, dues aux en-têtes de trame et à la structure de
  trame. Elles ne sont pas retirées : le traitement doit rester applicable à
  des signaux réels. La raie artificielle du démarrage de l'entrelaceur DVB-S
  a été supprimée à la source (pré-remplissage aléatoire des FIFO), pas
  filtrée. Les symboles de pilote du simulateur sont aléatoires : ils ne
  créent pas de raie artificielle.
- Une raie à 0 Hz peut également apparaître dans le spectre global : elle
  correspond à l'offset DC de la fenêtre simulée, dont la moyenne n'est pas
  exactement nulle sur une durée finie. Ce n'est pas une porteuse et elle
  n'est pas retirée, afin de ne pas altérer le signal.
- La marge de filtre de canal (10 %) et la recherche CFO élargie (100 kHz)
  corrigent le cas des porteuses DVB-S larges : une bande détectée
  légèrement sous-estimée ne tronque plus le plateau, et le CFO résiduel
  est retrouvé. Les porteuses très larges à très faible SNR restent un cas
  difficile.
- Le mode `auto` n'est pas conçu pour une occupation supérieure à environ
  60–70 % de la bande : le CFAR local n'a plus de référence de bruit. Dans
  ce cas, utiliser `--cfar-mode radiometer` ou `detect_carriers(...,
  cfar_mode="radiometer")`.
- Le mode `radiometer` est destiné aux cas à une seule porteuse très large
  ou à faible SNR. Sur un transpondeur multi-porteuses, il peut fusionner
  des supports voisins ; `auto` reste le mode recommandé.
- Une occupation de 100 % ne laisse aucune référence de bruit dans la
  capture : il faut alors fournir un plancher externe ou une capture de
  référence.
- La détection à 2 dB dépend du nombre de segments Welch : plus la capture
  est longue, plus la variance de la PSD diminue et plus le seuil est
  stable.
- Les détecteurs supposent des symboles à l'instant de décision, à un
  échantillon par symbole : c'est le format produit par `demodulate.py`.
- Une erreur importante de rythme symbole ou de calage temporel en amont
  dégrade l'EVM et peut empêcher la détection DVB.
