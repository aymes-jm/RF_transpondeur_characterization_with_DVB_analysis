# Détection et analyse de porteuses dans un transpondeur satellite
Objectif: l'objectif de ce projet est de fournir les scripts python permettant de:

- transponder.py : simuler le contenu signal d'un transpondeur
- detect.py : détecter les supports fréquentiels des porteuses du transpondeur
- channelize.py : canaliser le signal transpondeur pour chaque porteuse détecter
- analyze.py : fournir les caractéristiques de chaque porteuse (rythme symbole, modulation, rolloff)
- demodulate.py : synchroniser et démoduler les symboles de chaque porteuse
- dvb_detect.py : détecter DVB-S2/DVB-S2X (norme, MODCOD, pilotes), puis DVB-S en second recours QPSK
- summarize.py : produire la synthèse spectrale et les vignettes par porteuse

## Etape 1 : simulation du signal du transpondeur
Génére le script python "transponder.py" qui crée un signal complexe simulant le contenu d'un transpondeur de satellite de télécommunication.

- La durée du signal généré est paramétrable, valeur par défaut 100 ms. 
- Le transpondeur a une bande passante de 40 MHz de large.
- Il contient 10 à 30 porteuses de 100 kHz à 5 MHz de bande passante.
- Leurs supports fréquentiels doivent être disjoints.
- Les modulations des porteuses sont QPSK, OQPSK, 8PSK, 16QAM, 16APSK ou 32APSK.
- Elles sont mises en forme SRRC avec rolloff compris entre 0.05 et 0.25 par pas de 0.05 .
- Leurs SNR est tiré entre un minimum propre à la modulation et ce minimum + 5 dB :
  - QPSK et OQPSK : 2 à 7 dB ;
  - 8PSK : 6 à 11 dB ;
  - 16APSK : 10 à 15 dB ;
  - 16QAM : 12 à 17 dB ;
  - 32APSK : 15 à 20 dB.
- Le plancher de bruit du transpondeur peut présenter de 1 à 4 ondulations comprises entre 0.5 et 3 dB.

Génère le fichier "signal.bin" contenant les données IQ entrelacées du signal, au format "int16_le" (entiers signés 16 bits little endian) ou "float32_le" (flottants 32 bits little endian), au choix.
Pour le format int16, le pic du signal est placé à 50 % de la pleine échelle (6 dB de recul) afin d'éviter toute saturation lors des traitements ultérieurs.
Génère le fichier "acquisition.json" décrivant les conditions d'acquisition, indépendamment du simulateur :
- "f0_hz" : fréquence centrale RF, fixée à 0 pour le simulateur (signal en bande de base) ;
- "sample_rate_hz" : fréquence d'échantillonnage Fs, fixée à 40 Msps par défaut ;
- "signal_file" : nom du fichier des IQ ;
- "format" : "int16_le" ou "float32_le" ;
- "scale" et "full_scale" : facteur de normalisation associé.

Ce descripteur est le format commun avec un enregistrement réel issu d'un numériseur RF (USRP, par exemple). Pour un signal réel, il suffit de fournir le fichier IQ et "acquisition.json".
Génère aussi le fichier "signal_params.json" contenant les paramètres complets de la simulation.
Affiche un spectre moyenné du signal généré.

## Etape 2 : détection des porteuses présentes dans le spectre
Génère le script python "detect.py" qui détecte où, fréquentiellement, se trouvent les porteuses présentes dans le signal.

- Le signal bruit IQ est récupéré dans le fichier indiqué par "signal_file" du descripteur.
- Le format ("int16_le" ou "float32_le"), le facteur d'échelle, la fréquence centrale F0 et la fréquence d'échantillonnage Fs sont récupérés dans le descripteur "acquisition.json" (l'ancien "signal_params.json" reste accepté).
- Fs dimensionne la PSD et la bande d'analyse ; F0 permet d'exprimer les fréquences en RF absolu (champ "center_freq_rf_hz", axes des figures, vignettes). Pour le simulateur, F0 = 0 et Fs = 40 Msps.
- Les I/Q sont convertis une seule fois en flottants à la lecture ; les formats int16 et float32 sont traités de façon équivalente.

Reconstruis le spectre du signal et utilise la méthode CFAR pour identifier le support fréquentiel des porteuses.
Les paramètres à identifier sont :

- fréquence centrale,
- bande passante,
- SNR de la porteuse.

Affiche le spectre avec les informations d'identification associées à chaque porteuse trouvée et le plancher de bruit estimé.
Enregistre les caractéristiques des porteuses trouvées dans le fichier "carriers.json".

## Etape 3 : canalisation des porteuses par filtrage et décimation
Génère le script python "channelize.py" qui, à partir des données de détection contenues dans le fichier "carriers.json" réalise pour chaque porteuse le filtrage passe-bande de son support fréquentiel et la décimation appropriée pour réduire la cadence d'échantillonnage au strict nécessaire.
Pour chaque porteuse, enrichis le fichier "carriers.json" du nom du fichier des IQ de la porteuse et de la fréquence d'échantillonnage de ses IQ.
Les IQ de canal sont écrits en "float32_le" entrelacés (complex64). Le signal d'entrée est converti une seule fois en flottants ; aucune requantification int16 n'est effectuée dans les étapes suivantes.

## Etape 4 : caractérisation des porteuses isolées après canalisation
Génère le script python "analyze.py" qui, pour chaque fichier IQ associé à une porteuse et prenant en compte les informations du fichier "carriers.json" (dont "iq_format" et "iq_scale"), mesure le rythme symbole de la porteuse, estime la modulation utilisée et le rolloff de mise en forme. Ces paramètres mesurés enrichissent le fichier "carriers.json".
La mesure du rythme symbole est réalisée à l'aide d'un cyclospectre: son pic donne la valeur de Rs.
Son sommet est interpolé paraboliquement pour trouver la fréquence précise du Rs.
La phase du pic est aussi mémorisée dans "carriers.json" en vue d'une démodulation ultérieure : en effet, la phase du pic permet de retrouver le calage temporel des instants symboles.

## Etape 5 : démodulation des symboles de chaque porteuse
Génère un script "demodulate.py" qui, grâce aux informations mesurées à l'étape précédente, fournit pour chaque porteuse les symboles synchronisés de celle-ci.
Ceci suppose une mesure de fréquence très précise et une mesure très précise de la phase initiale de la porteuse.
Enregistre les symboles de 2 manières : sous forme de complexes IQ et sous forme de chaînes de bits en précisant le codage adopté.

Pour OQPSK, la voie Q est décalée d'un demi-symbole à la génération. La
démodulation corrige la porteuse sur le signal continu avant le
prélèvement I/Q (une rotation quelconque mélange les deux voies), puis
recherche le meilleur calage temporel sur une période symbole.

## Etape 6 : détection DVB-S / DVB-S2 / DVB-S2X
Génère le script "dvb_detect.py" qui, pour chaque porteuse, relit les
symboles synchronisés produits à l'étape 5 et lance le détecteur d'en-tête
PL du projet `détecteur_DVB_S2X`.

Le détecteur DVB-S2/S2X corrèle les 26 symboles du SOF, décode en souple le
PLS de 64 symboles (Reed-Muller `RM(32,6)` en DVB-S2, `RM(32,7)` en DVB-S2X),
lève l'ambiguïté de phase grâce au SOF (grille `k·π/4`, qui couvre le
résidu plus fin des modulations ≥ 8PSK) et vérifie la cohérence de la trame
suivante. Il ne démodule pas la charge utile.

**Second recours DVB-S.** Si la détection DVB-S2/S2X échoue sur une porteuse
classée QPSK, `dvb_detect.py` lance le détecteur du projet `détecteur_DVB-S` :
démodulation QPSK souple, dépoinçonnage, Viterbi, désentrelacement
convolutif, Reed-Solomon RS(204,188), recherche des sync bytes MPEG-TS
`0x47`/`0xB8` et désembrouillage. Il identifie le rendement de codage DVB-S
(1/2 à 7/8) et le nombre de paquets TS décodés. Les trames MPEG-TS décodées
sont écrites dans le répertoire de run sous
`dvb_s_ts/carrier_XX/carrier_XX.ts`, le sous-répertoire identifiant la
porteuse ; le chemin est reporté dans `dvb.ts_file`. Le second recours est
désactivable par `--no-dvbs` et exige un minimum de symboles
(`--dvbs-min-symbols`, 8000 par défaut).

Lorsqu'une structure est valide, `carriers.json` est enrichi avec :
`is_dvb`, `dvb_standard` (`DVB-S`, `DVB-S2` ou `DVB-S2X`), `dvb_modcod`,
`dvb_modulation`, `dvb_code_rate` (DVB-S), `dvb_pilots` (DVB-S2/S2X) et un
bloc `dvb` de diagnostics (dont `ts_file` pour DVB-S).

Le simulateur `transponder.py` génère 10 à 30 porteuses. Pour les porteuses
QPSK, la répartition est imposée : 1/2 DVB-S, 1/4 DVB-S2/S2X, 1/4 QPSK non
structuré (`--qpsk-mode auto`). Pour les autres modulations,
`--dvb-share` règle la fraction DVB-S2/S2X. Les fichiers `detector.py`,
`dvb_tables.py`, `simulator.py`, `detecteur_dvbs.py` et `simulateur_dvbs.py`
sont repris des projets détecteurs.

## Etape 7 : synthèse spectrale et vignettes
Génère le script "summarize.py" qui produit une figure de synthèse :
spectre du transpondeur avec bandes colorées par porteuse, puis vignettes
reliées par couleur donnant Fc (en RF absolu, via F0), Rs, rolloff,
modulation, constellation et, le cas échéant, toutes les caractéristiques
DVB (norme, MODCOD ou rendement DVB-S, pilotes) regroupées sur une seule
ligne. Le sous-titre rappelle F0 et Fs utilisés.

## Etape 8 : orchestrateur
Génère le script "orchestrator.py" qui enchaîne les sept étapes, tire une
graine aléatoire au démarrage, journalise chaque étape et écrit un
manifeste rejouable dans un répertoire de run isolé. L'orchestrateur
transmet le descripteur "acquisition.json" à la détection, à la
canalisation et à la synthèse, puis suit ce fichier dans les sorties et le
manifeste du run.

Le module `analyze.py` estime Rs par le cyclospectre de `|y|^2`, `Re(y)^2`
et `Im(y)^2`. Pour OQPSK, les raies I²/Q² sont fortes alors que celle de
l'enveloppe s'annule (décalage d'un demi-symbole) ; c'est le critère
principal de distinction QPSK/OQPSK. La raie I²/Q² peut être dédoublée par
un résidu de porteuse : le milieu des deux pics est utilisé. Pour éviter
le repliement de ces statistiques réelles, `channelize.py` échantillonne
les canaux à 2,5 fois la bande occupée.
