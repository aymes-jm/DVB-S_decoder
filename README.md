# Détecteur DVB-S (bande de base synchronisée)

Détecteur de flux MPEG-TS DVB-S à partir de symboles IQ **déjà synchronisés et
filtrés SRRC**. Le détecteur ne réalise ni la synchronisation de rythme ni la
récupération de porteuse : il suppose un symbole complexe par échantillon, à
l'instant de décision, avec une phase résiduelle multiple de 90°.

## Chaîne

**Émission** (`simulateur_dvbs.py`) :

```
TS 188 o
  -> embrouillage PRBS par groupes de 8 paquets (0x47 -> 0xB8 sur le premier)
  -> RS(204,188)
  -> entrelacement convolutif I=12, M=17 (+ flush de 2244 octets)
  -> codage convolutif K=7 (171,133), puis poinçonnage 1/2, 2/3, 3/4, 5/6, 7/8
  -> préfixe aléatoire de 0..7 bits
  -> QPSK Gray, rotation de phase 0/90/180/270
  -> bruit blanc gaussien
```

**Réception** (`detecteur_dvbs.py`) :

```
préfiltrage : 4 phases x 8 décalages x 5 rendements (160 hypothèses)
  -> 3 meilleures hypothèses seulement
     -> démodulation QPSK souple (une valeur par bit, signe = décision)
     -> dépoinçonnage (positions non transmises marquées comme effacements)
     -> Viterbi souple avec effacements (Numba)
     -> désentrelacement (+ flush de 2244 octets)
     -> RS(204,188)
     -> recherche de la plus longue chaîne de sync bytes 0x47/0xB8 espacés de 188
     -> extraction à partir du premier 0xB8 (alignement du PRBS)
     -> désembrouillage et restitution 0xB8 -> 0x47
```

Le préfiltrage exploite deux propriétés : la branche 0 de l’entrelaceur a un
délai nul, et la parité RS est ajoutée après le message. Le premier octet de
chaque paquet RS est donc directement lisible tous les 204 octets dans la
sortie du Viterbi : ni désentrelacement ni RS ne sont nécessaires pour noter
une hypothèse. Si le préfiltrage est ambigu (signal trop court ou SNR très
dégradé), le détecteur retombe automatiquement sur le balayage complet.

Le dépoinçonnage réinsère les bits supprimés à l’émission et les marque comme
effacements : le Viterbi ignore ces positions au lieu de leur faire confiance.
Le rendement est ainsi identifié en même temps que la phase et le décalage.

Le Viterbi Numba calcule les métriques de branche à la volée, là où `commpy`
alloue un tableau `(n_symbols, 64, 2, 2)` qui domine le temps de calcul.

Le détecteur utilise le **soft decision** : la démodulation QPSK fournit une
valeur souple par bit (composante Q ou I, signe = décision dure, amplitude =
confiance). Le Viterbi minimise donc une distance euclidienne au lieu d’une
simple distance de Hamming, ce qui améliore sensiblement la sensibilité. La
version dure reste disponible (`viterbi_hard`) pour la comparaison avec
`commpy` ; à entrée dure, les deux produisent des bits identiques.

## Fichiers

| Fichier | Rôle |
|---|---|
| `simulateur_dvbs.py` | Génère les signaux IQ valide et invalide |
| `detecteur_dvbs.py` | Détecte et extrait le flux MPEG-TS |
| `test_detection_dvbs.py` | Tests unitaires et de bout en bout |
| `signal_dvbs_valide.bin` | Signal IQ de test (80 paquets TS) |
| `signal_dvbs_invalide.bin` | Signal IQ sans structure TS |

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` utilise `commpy[fast]`, qui installe Numba. Sans Numba, le
Viterbi souple s’exécute en Python pur (correct mais lent) ; le Viterbi dur
retombe sur `commpy`.

## Performances

Mesures sur `signal_dvbs_valide.bin` (148 514 symboles, 80 paquets TS),
imports Python exclus :

| Chemin | Temps |
|---|---:|
| Détection complète avec préfiltrage (160 hypothèses) | ~0,9 s |
| Balayage complet (repli, early exit) | ~3,6 s |
| Ancienne version (`commpy` seul, 32 hypothèses, rendement 1/2) | ~16,8 s |

La ligne de commande complète prend ~1,8 s sur le flux valide (~2,0 s sur le
flux invalide), dont ~0,9 s d’imports (`numpy`, `commpy`, `reedsolo`,
`numba`). La première exécution après installation compile le Viterbi Numba ;
le cache `__pycache__` rend les exécutions suivantes immédiates.

## Utilisation

```bash
# Générer les signaux de test
.venv/bin/python simulateur_dvbs.py

# Détecter le flux valide
.venv/bin/python detecteur_dvbs.py signal_dvbs_valide.bin

# Vérifier qu'un signal aléatoire est rejeté
.venv/bin/python detecteur_dvbs.py signal_dvbs_invalide.bin
```

Le détecteur écrit le flux extrait dans `<nom>_extrait.ts`.

### API Python

La fonction de détection globale renvoie un objet `DetectionResult` :

```python
import detecteur_dvbs as det

result = det.detect("signal_dvbs_valide.bin")
# ou : result = det.detect_symbols(symboles_iq)

result.is_dvbs    # True / False
result.code_rate  # "1/2", "2/3", "3/4", "5/6", "7/8" ou None
result.ts_bytes   # trames MPEG-TS décodées (bytes, paquets de 188) ou None
```

Les champs `phase`, `bit_shift`, `score`, `start` et `total_sync` sont
également disponibles pour le diagnostic.

```python
if result.is_dvbs:
    print(result.code_rate, len(result.ts_bytes) // 188, "paquets")
```

## Tests

```bash
.venv/bin/python test_detection_dvbs.py
```

Chaque type de décodeur est testé sur **10 cas** aléatoires déterministes :

1. démodulateur QPSK (réciprocité du mapping Gray, 4 phases) ;
2. Viterbi dur Numba **vs** `commpy` (bits identiques, message retrouvé) ;
3. Viterbi **souple** (message retrouvé sans bruit, puis moins d’erreurs que
   le dur sur un flux bruité à `VITERBI_SNR_DB`) ;
4. désentrelaceur convolutif (10 longueurs/paquets différents) ;
5. décodeur Reed-Solomon RS(204,188) avec 0 à 8 octets erronés par paquet ;
6. désembrouilleur DVB-S (PRBS + `0xB8` → `0x47`) ;
7. détecteur complet sur 10 signaux DVB-S au rendement 1/2 ;
8. les **5 rendements de codage** (1/2, 2/3, 3/4, 5/6, 7/8), avec **10 cas
   chacun** : phase et décalage de bits tirés au hasard à chaque cas ;
9. **10 cas de QPSK sans structure DVB-S** (ni codage convolutif, ni RS, ni
   entrelacement, ni tramage) qui doivent être rejetés ;
10. le contrat de la fonction globale : `is_dvbs`, `code_rate` et `ts_bytes`
    (octets TS, multiple de 188).

Le SNR de test est un **paramètre global** en tête de `test_detection_dvbs.py` :

```python
SNR_DB = 8.0
```

Il est utilisé par tous les tests de détection et transmis au simulateur
(`simulateur_dvbs.py --snr <valeur>`) pour régénérer les fixtures de la CLI.
Le test de stress du Viterbi souple se place à `VITERBI_SNR_DB = SNR_DB - 6`.

S’y ajoute le bout en bout via la CLI : détection du fichier valide, rendement
1/2 identifié, égalité octet-à-octet avec le TS source, et rejet du fichier
invalide.

Le script termine par une **matrice de confusion** :

- **lignes** = signal émis : les 5 rendements, plus une ligne `Non DVB-S` ;
- **colonnes** = rendement prédit, plus une colonne `Rejet` ;
- diagonale = rendement correctement identifié ; `Non DVB-S → Rejet` = QPSK
  sans structure DVB-S correctement rejeté.

Elle est agrégée sur 60 cas : 50 détections DVB-S (10 par rendement) et
10 QPSK non DVB-S. Le script affiche aussi l’exactitude par rendement et le
taux de rejet des QPSK non DVB-S.

## Notes

- Le flush de 2244 octets (`12 × 11 × 17`) est nécessaire en émission **et** en
  réception : sans lui, les derniers paquets restent bloqués dans les FIFO.
- L’extraction démarre sur le premier `0xB8` de la chaîne pour que la
  réinitialisation du PRBS tous les 8 paquets soit alignée.
- Le désembrouillage repose sur les sync bytes non brouillés (paquets 1 à 7 en
  `0x47`, premier paquet du groupe inversé en `0xB8`), conformément à la
  structure DVB-S.
- Les motifs de poinçonnage suivent EN 300 421 : `1/2`, `2/3`, `3/4`, `5/6`,
  `7/8`. Les bits supprimés sont traités comme des effacements par le Viterbi.
- Le Viterbi souple exploite l’amplitude des symboles QPSK. À 8 dB, il décode
  correctement le rendement 7/8, ce que le Viterbi dur ne garantissait pas.
- Le SNR des tests est piloté par `SNR_DB` ; le simulateur accepte l’option
  `--snr` pour générer des fixtures à un autre niveau de bruit.
