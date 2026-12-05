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
  -> codage convolutif K=7 (171,133), rendement 1/2
  -> préfixe aléatoire de 0..7 bits
  -> QPSK Gray, rotation de phase 0/90/180/270
  -> bruit blanc gaussien
```

**Réception** (`detecteur_dvbs.py`) :

```
préfiltrage : 4 phases x 8 décalages notés sur un court préfixe (Viterbi)
  -> 2 meilleures hypothèses seulement
     -> démodulation QPSK dure (mapping Gray)
     -> Viterbi (Numba, repli commpy)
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

Le Viterbi Numba calcule les métriques de branche à la volée, là où `commpy`
alloue un tableau `(n_symbols, 64, 2, 2)` qui domine le temps de calcul. Les
deux implémentations produisent des bits identiques.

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

`requirements.txt` utilise `commpy[fast]` (Viterbi accéléré par Numba). Le
détecteur fonctionne aussi sans Numba : il retombe alors sur `commpy`, plus
lent mais correct.

## Performances

Mesures sur `signal_dvbs_valide.bin` (148 514 symboles, 80 paquets TS),
imports Python exclus :

| Chemin | Temps |
|---|---:|
| Détection complète avec préfiltrage | ~0,13 s |
| Balayage complet (repli, early exit) | ~0,47 s |
| Ancienne version (`commpy` seul, 32 hypothèses) | ~16,8 s |

La ligne de commande complète prend ~1,2 s, dont ~0,9 s d’imports
(`numpy`, `commpy`, `reedsolo`, `numba`). La première exécution après
installation compile le Viterbi Numba ; le cache `__pycache__` rend les
exécutions suivantes immédiates.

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

## Tests

```bash
.venv/bin/python test_detection_dvbs.py
```

Chaque type de décodeur est testé sur **10 cas** aléatoires déterministes :

1. démodulateur QPSK (réciprocité du mapping Gray, 4 phases) ;
2. décodeurs Viterbi Numba **et** `commpy` (bits identiques, message retrouvé) ;
3. désentrelaceur convolutif (10 longueurs/paquets différents) ;
4. décodeur Reed-Solomon RS(204,188) avec 0 à 8 octets erronés par paquet ;
5. désembrouilleur DVB-S (PRBS + `0xB8` → `0x47`) ;
6. détecteur complet sur 10 signaux DVB-S synthétiques (phases/décalages variés) ;
7. les **32 hypothèses de codage** (4 phases × 8 décalages), une par une ;
8. **10 cas de QPSK valide non DVB-S** qui doivent être rejetés.

S’y ajoute le bout en bout via la CLI : détection du fichier valide, égalité
octet-à-octet avec le TS source, et rejet du fichier invalide.

Le script termine par une **matrice de confusion multi-classes** :

- **lignes** = hypothèse réelle (les 32 couples phase/décalage, plus `AUCUNE`) ;
- **colonnes** = hypothèse prédite (les 32 couples, plus `R` pour un rejet) ;
- diagonale = hypothèse correctement retrouvée ; `AUCUNE → R` = non DVB-S
  correctement rejeté.

Elle est agrégée sur 54 décisions : 10 détections synthétiques, 32 hypothèses
balayées, 10 QPSK non DVB-S, et les fixtures valide/invalide de la CLI.
L’exactitude, la précision et le rappel binaires sont affichés en dessous.

## Notes

- Le flush de 2244 octets (`12 × 11 × 17`) est nécessaire en émission **et** en
  réception : sans lui, les derniers paquets restent bloqués dans les FIFO.
- L’extraction démarre sur le premier `0xB8` de la chaîne pour que la
  réinitialisation du PRBS tous les 8 paquets soit alignée.
- Le désembrouillage repose sur les sync bytes non brouillés (paquets 1 à 7 en
  `0x47`, premier paquet du groupe inversé en `0xB8`), conformément à la
  structure DVB-S.
