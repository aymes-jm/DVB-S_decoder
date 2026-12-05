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
     -> démodulation QPSK dure (mapping Gray)
     -> dépoinçonnage (positions non transmises marquées comme effacements)
     -> Viterbi avec effacements (Numba, repli commpy)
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
alloue un tableau `(n_symbols, 64, 2, 2)` qui domine le temps de calcul. Avec
un masque d’effacement entièrement à 1, les deux implémentations produisent
des bits identiques.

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
| Détection complète avec préfiltrage (160 hypothèses) | ~0,7 s |
| Balayage complet (repli, early exit) | ~3,2 s |
| Ancienne version (`commpy` seul, 32 hypothèses, rendement 1/2) | ~16,8 s |

La ligne de commande complète prend ~1,7 s sur le flux valide (~2,0 s sur le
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
6. détecteur complet sur 10 signaux DVB-S au rendement 1/2 ;
7. les **5 rendements de codage** (1/2, 2/3, 3/4, 5/6, 7/8), avec **10 cas
   chacun** : phase et décalage de bits tirés au hasard à chaque cas ;
8. **10 cas de QPSK valide non DVB-S** qui doivent être rejetés.

S’y ajoute le bout en bout via la CLI : détection du fichier valide, rendement
1/2 identifié, égalité octet-à-octet avec le TS source, et rejet du fichier
invalide.

Le script termine par une **matrice de confusion des rendements** :

- **lignes** = rendement émis (1/2, 2/3, 3/4, 5/6, 7/8) ;
- **colonnes** = rendement prédit, plus une colonne `Rejet` ;
- diagonale = rendement correctement identifié ; colonne `Rejet` = flux DVB-S
  manqué.

Elle est agrégée sur les 50 cas dédiés (10 par rendement). Le script affiche
aussi l’exactitude par rendement et le nombre de QPSK non DVB-S correctement
rejetés (10/10).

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
- À 8 dB, le rendement 7/8 est en limite du code (quelques erreurs résiduelles
  possibles sur le dernier paquet). Les tests dédiés aux rendements utilisent
  10 dB pour vérifier l’identification et l’extraction sans erreur de payload.
