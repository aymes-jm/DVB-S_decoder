"""
Tests du détecteur DVB-S.

Chaque type de décodeur est testé sur 10 cas aléatoires déterministes :

    1. démodulateur QPSK ;
    2. décodeurs Viterbi dur (Numba vs commpy) et souple ;
    3. désentrelaceur convolutif ;
    4. décodeur Reed-Solomon RS(204,188) ;
    5. désembrouilleur DVB-S (PRBS + 0xB8 -> 0x47) ;
    6. détecteur complet (10 signaux DVB-S au rendement 1/2).

Les 5 rendements de codage DVB-S (1/2, 2/3, 3/4, 5/6, 7/8) sont testés sur
**10 cas chacun**, avec une phase et un décalage de bits tirés au hasard à
chaque cas. S'y ajoutent 10 cas de **QPSK sans structure DVB-S** (ni codage
convolutif, ni RS, ni entrelacement, ni tramage) qui doivent être rejetés,
un test du contrat de la détection globale (flag DVB-S, rendement, octets TS)
et un test de bout en bout via la ligne de commande.

La suite se termine par une matrice de confusion : lignes = rendement émis
(plus une ligne « Non DVB-S »), colonnes = rendement prédit (plus une colonne
« Rejet »).

Le SNR de test est un paramètre global, `SNR_DB`, utilisé par tous les tests
de détection et par la génération des fixtures de la CLI.

Hypothèse du détecteur : les symboles IQ sont déjà synchronisés et filtrés
SRRC ; ils correspondent au symbole à l'instant de décision.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import detecteur_dvbs as det
import simulateur_dvbs as sim

ROOT = Path(__file__).resolve().parent
VALID = "signal_dvbs_valide.bin"
INVALID = "signal_dvbs_invalide.bin"
N_CASES = 10

# ===========================================================================
# Configuration de test : modifier cette valeur pour changer le SNR partout.
# ===========================================================================
SNR_DB = 8.0

# SNR du test de stress du Viterbi souple (plus sévère que la détection).
VITERBI_SNR_DB = SNR_DB - 6.0

# Matrice : 5 rendements + ligne « Non DVB-S » ; 5 rendements + colonne rejet.
RATE_LABELS = list(det.CODE_RATES)
N_RATES = len(RATE_LABELS)
RATE_INDEX = {rate: i for i, rate in enumerate(RATE_LABELS)}
NON_DVBS_ROW = N_RATES
RATE_MATRIX = np.zeros((N_RATES + 1, N_RATES + 1), dtype=int)

# Compteur dédié au cas QPSK sans structure DVB-S.
NON_DVBS = {"total": 0, "rejected": 0}


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _reset_matrices():
    RATE_MATRIX.fill(0)
    NON_DVBS["total"] = 0
    NON_DVBS["rejected"] = 0


def _record_rate(true_rate, result):
    """Enregistre le rendement prédit (ou un rejet) pour un signal DVB-S."""
    row = RATE_INDEX[true_rate]
    detected = result.is_dvbs and result.code_rate in RATE_INDEX
    column = RATE_INDEX[result.code_rate] if detected else N_RATES
    RATE_MATRIX[row, column] += 1


def _record_non_dvbs(result):
    """Enregistre le cas QPSK sans structure DVB-S."""
    detected = result.is_dvbs
    if detected and result.code_rate in RATE_INDEX:
        column = RATE_INDEX[result.code_rate]
    else:
        column = N_RATES
    RATE_MATRIX[NON_DVBS_ROW, column] += 1
    NON_DVBS["total"] += 1
    if not detected:
        NON_DVBS["rejected"] += 1


def _percent(numerator, denominator):
    if not denominator:
        return "n/a"
    return f"{100 * numerator / denominator:.1f}".replace(".", ",") + " %"


def _snr_label(value):
    return f"{value:.1f}".replace(".", ",") + " dB"


def _print_rate_matrix():
    correct = sum(RATE_MATRIX[i, i] for i in range(N_RATES))
    correct += RATE_MATRIX[NON_DVBS_ROW, N_RATES]
    total = int(RATE_MATRIX.sum())
    wrong_rejections = int(RATE_MATRIX[:N_RATES, N_RATES].sum())

    print("\n=== Matrice de confusion — rendements et QPSK non DVB-S ===")
    print(f"SNR de test : {_snr_label(SNR_DB)}")
    print("Lignes = signal émis, colonnes = prédiction "
          "(· = 0, Rejet = aucun flux)")
    header = (f"{'Réel \\ Prédit':<16}"
              + "".join(f"{label:>8}" for label in RATE_LABELS)
              + f"{'Rejet':>8}")
    print(header)
    row_labels = RATE_LABELS + ["Non DVB-S"]
    for row, label in enumerate(row_labels):
        cells = "".join(
            "       ·" if value == 0 else f"{value:>8}"
            for value in RATE_MATRIX[row]
        )
        print(f"{label:<16}{cells}")

    print(f"\nCas évalués : {total} "
          f"({N_RATES * N_CASES} DVB-S + {N_CASES} non DVB-S)")
    print(f"Décisions correctes : {correct}/{total} "
          f"({_percent(correct, total)})")
    print("Exactitude par rendement : " + "  ".join(
        f"{label} {RATE_MATRIX[i, i]}/{int(RATE_MATRIX[i].sum())}"
        for i, label in enumerate(RATE_LABELS)
    ))
    print(f"Rejets à tort : {wrong_rejections}")
    print(f"QPSK sans structure DVB-S correctement rejeté : "
          f"{NON_DVBS['rejected']}/{NON_DVBS['total']} "
          f"({_percent(NON_DVBS['rejected'], NON_DVBS['total'])})")


def _run_detector(filename):
    return subprocess.run(
        [sys.executable, str(ROOT / "detecteur_dvbs.py"), filename],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _parse_detector_hypothesis(stdout):
    phase = re.search(r"Phase\s*:\s*(\d+)°", stdout)
    shift = re.search(r"Décalage de bits\s*:\s*(\d+)", stdout)
    rate = re.search(r"Rendement de codage\s*:\s*(\d+/\d+)", stdout)
    if phase and shift and rate:
        return int(phase.group(1)), int(shift.group(1)), rate.group(1)
    return None


# ---------------------------------------------------------------------------
# 1. Démodulateur QPSK : 10 cas
# ---------------------------------------------------------------------------
def test_qpsk_decoder_cases():
    rng = np.random.default_rng(20241205)
    for case in range(N_CASES):
        n_bits = 2 * int(rng.integers(512, 4096))
        bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
        phase = int(rng.choice(det.PHASES))
        symbols = sim.qpsk_modulate(bits, phase_deg=phase)
        recovered = det.qpsk_demodulate(symbols, phase_deg=phase)
        _require(np.array_equal(recovered, bits),
                 f"cas {case + 1}/{N_CASES} : QPSK non réciproque "
                 f"(phase={phase}°)")


# ---------------------------------------------------------------------------
# 2. Décodeurs Viterbi : dur Numba/commpy (10 cas) et souple (10 cas)
# ---------------------------------------------------------------------------
def test_viterbi_decoder_cases():
    rng = np.random.default_rng(4242)
    for case in range(N_CASES):
        n_bits = int(rng.integers(1000, 5000))
        message = rng.integers(0, 2, n_bits, dtype=np.uint8)
        coded = sim.conv_encode_bits(message)

        decoded = det.viterbi_hard(coded)
        keep = n_bits - det.trellis.memory
        _require(np.array_equal(decoded[:keep], message[:keep]),
                 f"cas {case + 1}/{N_CASES} : Viterbi dur Numba incorrect")

        reference = det.viterbi_decode(
            det.trellis, coded, mode="hard", terminated=False
        )
        _require(np.array_equal(decoded, reference),
                 f"cas {case + 1}/{N_CASES} : Numba dur != commpy")


def test_soft_viterbi_cases():
    rng = np.random.default_rng(9090)
    sigma = 10 ** (-VITERBI_SNR_DB / 20)
    soft_errors = 0
    hard_errors = 0

    for case in range(N_CASES):
        n_bits = int(rng.integers(8000, 20000))
        message = rng.integers(0, 2, n_bits, dtype=np.uint8)
        coded = sim.conv_encode_bits(message)
        keep = n_bits - det.trellis.memory

        # Sans bruit : le Viterbi souple doit retrouver le message.
        clean = (1 - 2 * coded).astype(np.float32)
        decoded = det.viterbi_soft(
            clean, np.ones_like(clean, dtype=np.uint8)
        )
        _require(np.array_equal(decoded[:keep], message[:keep]),
                 f"cas {case + 1}/{N_CASES} : Viterbi souple incorrect "
                 f"sans bruit")

        # Avec bruit : le souple doit faire au moins aussi bien que le dur.
        noise = (sigma * rng.standard_normal(len(clean))).astype(np.float32)
        noisy_soft = clean + noise
        noisy_hard = (noisy_soft < 0).astype(np.uint8)
        decoded_soft = det.viterbi_soft(
            noisy_soft, np.ones_like(noisy_soft, dtype=np.uint8)
        )
        decoded_hard = det.viterbi_hard(noisy_hard)
        soft_errors += int(np.sum(decoded_soft[:keep] != message[:keep]))
        hard_errors += int(np.sum(decoded_hard[:keep] != message[:keep]))

    _require(soft_errors <= hard_errors,
             f"Viterbi souple moins bon que le dur "
             f"({soft_errors} vs {hard_errors} erreurs)")


# ---------------------------------------------------------------------------
# 3. Désentrelaceur convolutif : 10 cas
# ---------------------------------------------------------------------------
def test_deinterleaver_cases():
    rng = np.random.default_rng(17)
    for case in range(N_CASES):
        n_packets = int(rng.integers(4, 20))
        data = rng.integers(
            0, 256, n_packets * det.RS_PACKET_SIZE, dtype=np.uint8
        ).tobytes()
        interleaved = sim.convolutional_interleave(data, flush=True)
        deinterleaved = det.convolutional_deinterleave(interleaved, flush=True)
        delay = sim.DEINT_DELAY
        _require(deinterleaved[delay:delay + len(data)] == data,
                 f"cas {case + 1}/{N_CASES} : entrelacement non réciproque")


# ---------------------------------------------------------------------------
# 4. Décodeur Reed-Solomon : 10 cas, 0 à 8 octets erronés par paquet
# ---------------------------------------------------------------------------
def test_reed_solomon_cases():
    rng = np.random.default_rng(2718)
    for case in range(N_CASES):
        n_packets = int(rng.integers(2, 6))
        message = rng.integers(
            0, 256, n_packets * det.TS_PACKET_SIZE, dtype=np.uint8
        ).tobytes()
        coded = bytearray(sim.rs_encode(message))

        n_errors = int(rng.integers(0, 9))  # capacité RS : t = 8
        for packet in range(n_packets):
            if n_errors == 0:
                continue
            positions = rng.choice(det.RS_PACKET_SIZE, n_errors, replace=False)
            for pos in positions:
                index = packet * det.RS_PACKET_SIZE + int(pos)
                coded[index] ^= int(rng.integers(1, 256))

        decoded = det.rs_decode(bytes(coded))
        _require(decoded == message,
                 f"cas {case + 1}/{N_CASES} : RS non corrigé "
                 f"({n_errors} erreurs/paquet)")


# ---------------------------------------------------------------------------
# 5. Désembrouilleur DVB-S : 10 cas
# ---------------------------------------------------------------------------
def test_descrambler_cases():
    rng = np.random.default_rng(31415)
    for case in range(N_CASES):
        n_packets = 8 * int(rng.integers(1, 4))
        data = bytearray(rng.integers(
            0, 256, n_packets * det.TS_PACKET_SIZE, dtype=np.uint8
        ).tobytes())
        for packet in range(n_packets):
            data[packet * det.TS_PACKET_SIZE] = det.SYNC_BYTE
        data = bytes(data)

        scrambled = sim.dvbs_scramble(data)
        _require(det.dvbs_descramble(scrambled) == data,
                 f"cas {case + 1}/{N_CASES} : désembrouillage non réciproque")


# ---------------------------------------------------------------------------
# 6. Détecteur complet : 10 signaux DVB-S au rendement 1/2
# ---------------------------------------------------------------------------
def test_detector_cases():
    np.random.seed(42)
    source = sim.generate_ts_packets(2)  # 16 paquets
    n_packets = len(source) // det.TS_PACKET_SIZE
    rng = np.random.default_rng(606)

    last_symbols = last_phase = last_shift = None
    for case in range(N_CASES):
        phase = int(rng.choice(det.PHASES))
        shift = int(rng.integers(0, 8))
        symbols = sim.full_tx_chain(
            source, phase, shift, snr_db=SNR_DB, seed=100 + case
        )
        result = det.detect_symbols(symbols, verbose=False)
        _require(result.is_dvbs,
                 f"cas {case + 1}/{N_CASES} : DVB-S non détecté")
        _require(result.score == n_packets,
                 f"cas {case + 1}/{N_CASES} : chaîne={result.score}, "
                 f"attendu={n_packets}")
        _require((result.phase, result.bit_shift, result.code_rate)
                 == (phase, shift, "1/2"),
                 f"cas {case + 1}/{N_CASES} : hypothèse="
                 f"{result.phase}/{result.bit_shift}/{result.code_rate}, "
                 f"attendu {phase}/{shift}/1/2")
        _require(result.ts_bytes == source,
                 f"cas {case + 1}/{N_CASES} : TS extrait différent")
        last_symbols, last_phase, last_shift = symbols, phase, shift

    # Le balayage complet doit donner le même résultat que le préfiltrage.
    result_full = det.detect_symbols(
        last_symbols, verbose=False, screening=False
    )
    _require(result_full.is_dvbs
             and (result_full.score, result_full.phase,
                  result_full.bit_shift, result_full.code_rate)
             == (n_packets, last_phase, last_shift, "1/2"),
             "repli balayage complet : résultat différent du préfiltrage")
    _require(result_full.ts_bytes == source,
             "repli balayage complet : TS extrait différent")


# ---------------------------------------------------------------------------
# 7. Rendements de codage : 5 rendements x 10 cas, phase/shift aléatoires
# ---------------------------------------------------------------------------
def test_code_rate_cases():
    np.random.seed(42)
    source = sim.generate_ts_packets(2)  # 16 paquets
    n_packets = len(source) // det.TS_PACKET_SIZE
    rng = np.random.default_rng(20251205)

    for rate in RATE_LABELS:
        for case in range(N_CASES):
            phase = int(rng.choice(det.PHASES))
            shift = int(rng.integers(0, 8))
            seed = int(rng.integers(0, 2**31 - 1))
            symbols = sim.full_tx_chain(
                source, phase, shift, snr_db=SNR_DB,
                seed=seed, code_rate=rate,
            )
            result = det.detect_symbols(symbols, verbose=False)
            _record_rate(rate, result)

            label = f"rendement {rate}, cas {case + 1}/{N_CASES}"
            _require(result.is_dvbs, f"{label} : DVB-S non détecté")
            _require(result.score == n_packets,
                     f"{label} : chaîne={result.score}, "
                     f"attendu={n_packets}")
            _require((result.phase, result.bit_shift, result.code_rate)
                     == (phase, shift, rate),
                     f"{label} : hypothèse="
                     f"{result.phase}/{result.bit_shift}/{result.code_rate}"
                     f", attendu {phase}/{shift}/{rate}")
            _require(result.ts_bytes == source,
                     f"{label} : TS extrait différent")


# ---------------------------------------------------------------------------
# 7 bis. Contrat de la fonction de détection globale
# ---------------------------------------------------------------------------
def test_detection_result_contract():
    """Vérifie les trois champs retournés par detect_symbols()."""
    np.random.seed(42)
    source = sim.generate_ts_packets(1)  # 8 paquets
    rng = np.random.default_rng(123)

    # --- Signal DVB-S valide ---
    rate = str(rng.choice(RATE_LABELS))
    phase = int(rng.choice(det.PHASES))
    shift = int(rng.integers(0, 8))
    symbols = sim.full_tx_chain(
        source, phase, shift, snr_db=SNR_DB, seed=555, code_rate=rate
    )
    result = det.detect_symbols(symbols, verbose=False)

    _require(result.is_dvbs is True, "DVB-S valide : flag à False")
    _require(result.code_rate == rate,
             f"DVB-S valide : rendement {result.code_rate}, attendu {rate}")
    _require(isinstance(result.ts_bytes, bytes),
             "DVB-S valide : ts_bytes n'est pas de type bytes")
    _require(len(result.ts_bytes) % det.TS_PACKET_SIZE == 0,
             "DVB-S valide : ts_bytes n'est pas un multiple de 188 octets")
    _require(result.ts_bytes == source,
             "DVB-S valide : octets TS différents de la source")

    # --- QPSK sans structure DVB-S ---
    np.random.seed(777)
    bits = np.random.randint(0, 2, 2 * 40000, dtype=np.uint8)
    symbols = sim.qpsk_modulate(bits, phase_deg=phase)
    symbols = sim.add_noise(symbols, snr_db=SNR_DB)
    result = det.detect_symbols(symbols, verbose=False)

    _require(result.is_dvbs is False, "QPSK non DVB-S : flag à True")
    _require(result.code_rate is None,
             f"QPSK non DVB-S : rendement inattendu {result.code_rate}")
    _require(result.ts_bytes is None,
             "QPSK non DVB-S : ts_bytes devrait être None")


# ---------------------------------------------------------------------------
# 8. QPSK sans structure DVB-S : 10 cas qui doivent être rejetés
# ---------------------------------------------------------------------------
def test_non_dvbs_qpsk_cases():
    rng = np.random.default_rng(9000)
    for case in range(N_CASES):
        phase = int(rng.choice(det.PHASES))
        shift = int(rng.integers(0, 8))

        np.random.seed(9000 + case)
        prefix = np.random.randint(0, 2, shift, dtype=np.uint8)
        payload = np.random.randint(0, 2, 2 * 40000, dtype=np.uint8)
        bits = np.concatenate([prefix, payload])
        if len(bits) % 2:
            bits = np.concatenate([bits, np.zeros(1, dtype=np.uint8)])

        symbols = sim.qpsk_modulate(bits, phase_deg=phase)
        symbols = sim.add_noise(symbols, snr_db=SNR_DB)

        result = det.detect_symbols(symbols, verbose=False)
        _record_non_dvbs(result)
        _require(not result.is_dvbs,
                 f"cas {case + 1}/{N_CASES} : faux positif QPSK sans "
                 f"structure DVB-S (score={result.score}, "
                 f"rendement={result.code_rate}, phase={phase}, shift={shift})")


# ---------------------------------------------------------------------------
# 9. Bout en bout par la ligne de commande
# ---------------------------------------------------------------------------
def test_end_to_end_cli():
    """Génération des fixtures, détection CLI et comparaison du TS extrait."""
    for name in (VALID, INVALID):
        out = ROOT / (Path(name).stem + "_extrait.ts")
        if out.exists():
            out.unlink()

    result = subprocess.run(
        [sys.executable, str(ROOT / "simulateur_dvbs.py"),
         "--snr", str(SNR_DB)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"simulateur en échec :\n{result.stderr}")

    # Le simulateur initialise np.random.seed(42) : le TS source est reproductible.
    np.random.seed(42)
    source_ts = sim.generate_ts_packets(10)

    # --- Cas valide (rendement 1/2 par défaut) ---
    result = _run_detector(VALID)
    if "Flux MPEG-TS DÉTECTÉ" not in result.stdout:
        raise AssertionError(f"flux valide non détecté :\n{result.stdout}")
    if "Vérification sync 0x47 : OK" not in result.stdout:
        raise AssertionError(f"sync invalide après extraction :\n{result.stdout}")

    predicted = _parse_detector_hypothesis(result.stdout)
    if predicted is None or predicted[2] != "1/2":
        raise AssertionError(
            f"rendement du flux valide mal identifié :\n{result.stdout}"
        )

    extracted_path = ROOT / (Path(VALID).stem + "_extrait.ts")
    if not extracted_path.exists():
        raise AssertionError(f"fichier extrait absent : {extracted_path}")
    extracted = extracted_path.read_bytes()
    if extracted != source_ts:
        raise AssertionError(
            f"TS extrait != TS source "
            f"({len(extracted)} vs {len(source_ts)} octets)"
        )

    # --- Cas invalide ---
    result = _run_detector(INVALID)
    if "Flux MPEG-TS DÉTECTÉ" in result.stdout:
        raise AssertionError(
            f"faux positif sur données aléatoires :\n{result.stdout}"
        )


def run_tests():
    tests = [
        (f"démodulateur QPSK ({N_CASES} cas)",
         test_qpsk_decoder_cases, N_CASES),
        (f"Viterbi dur Numba/commpy ({N_CASES} cas)",
         test_viterbi_decoder_cases, N_CASES),
        (f"Viterbi souple ({N_CASES} cas)",
         test_soft_viterbi_cases, N_CASES),
        (f"désentrelaceur ({N_CASES} cas)",
         test_deinterleaver_cases, N_CASES),
        (f"décodeur Reed-Solomon ({N_CASES} cas)",
         test_reed_solomon_cases, N_CASES),
        (f"désembrouilleur DVB-S ({N_CASES} cas)",
         test_descrambler_cases, N_CASES),
        (f"détecteur complet ({N_CASES} cas)",
         test_detector_cases, N_CASES),
        (f"rendements de codage ({N_RATES * N_CASES} cas)",
         test_code_rate_cases, N_RATES * N_CASES),
        ("contrat de détection (flag, rendement, TS)",
         test_detection_result_contract, None),
        (f"QPSK sans structure DVB-S rejeté ({N_CASES} cas)",
         test_non_dvbs_qpsk_cases, N_CASES),
        ("bout en bout CLI (valide + invalide)", test_end_to_end_cli, None),
    ]
    _reset_matrices()
    print(f"Configuration : SNR de test = {_snr_label(SNR_DB)}, "
          f"Viterbi souple = {_snr_label(VITERBI_SNR_DB)}")
    passed = 0
    for name, fn, cases in tests:
        print(f"\n--- {name} ---")
        try:
            fn()
            suffix = f" ({cases}/{cases} cas)" if cases else ""
            print(f"✅ SUCCÈS{suffix}")
            passed += 1
        except Exception as exc:
            print(f"❌ ÉCHEC : {exc}")
    print(f"\nRésumé : {passed}/{len(tests)} tests réussis")
    _print_rate_matrix()
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
