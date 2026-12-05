"""
Tests du détecteur DVB-S.

Chaque type de décodeur est testé sur 10 cas aléatoires déterministes :

    1. démodulateur QPSK ;
    2. décodeur Viterbi, versions Numba et commpy ;
    3. désentrelaceur convolutif ;
    4. décodeur Reed-Solomon RS(204,188) ;
    5. désembrouilleur DVB-S (PRBS + 0xB8 -> 0x47) ;
    6. détecteur complet (10 signaux DVB-S synthétiques).

Les 32 hypothèses de codage (4 phases x 8 décalages) sont balayées une par
une. S'y ajoutent 10 cas de QPSK valide **non DVB-S** qui doivent être
rejetés, et un test de bout en bout via la ligne de commande.

La suite se termine par une matrice de confusion multi-classes : une ligne
et une colonne par hypothèse de codage, plus « AUCUNE » (vérité) et « R »
(rejet) pour les signaux non DVB-S.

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

# Matrice de confusion binaire de la détection : DVB-S présent vs absent.
CONFUSION = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}

# Matrice multi-classes : 32 hypothèses de codage + « aucune / rejet ».
HYPOTHESES = [(phase, shift) for phase in det.PHASES for shift in range(8)]
HYP_INDEX = {hypothesis: i for i, hypothesis in enumerate(HYPOTHESES)}
N_HYP = len(HYPOTHESES)
MULTI = np.zeros((N_HYP + 1, N_HYP + 1), dtype=int)  # ligne/col 32 = aucune/rejet


def _hyp_label(hypothesis):
    phase, shift = hypothesis
    return f"P{phase}/S{shift}"


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _reset_confusion():
    for key in CONFUSION:
        CONFUSION[key] = 0
    MULTI.fill(0)


def _record_decision(expected_dvb, detected, true_hyp=None, predicted_hyp=None):
    """Enregistre une décision binaire et une décision multi-classes."""
    if expected_dvb and detected:
        CONFUSION["TP"] += 1
    elif expected_dvb and not detected:
        CONFUSION["FN"] += 1
    elif not expected_dvb and detected:
        CONFUSION["FP"] += 1
    else:
        CONFUSION["TN"] += 1

    if expected_dvb and true_hyp in HYP_INDEX:
        row = HYP_INDEX[true_hyp]
    else:
        row = N_HYP
    if detected and predicted_hyp is not None:
        column = HYP_INDEX[predicted_hyp]
    else:
        column = N_HYP
    MULTI[row, column] += 1


def _print_confusion_matrix():
    tp, tn = CONFUSION["TP"], CONFUSION["TN"]
    fp, fn = CONFUSION["FP"], CONFUSION["FN"]
    total = tp + tn + fp + fn

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 1.0

    accuracy = ratio(tp + tn, total)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)

    print("\n=== Matrice de confusion — hypothèses de codage ===")
    print("Lignes = hypothèse réelle, colonnes = hypothèse prédite "
          "(· = 0, R = rejet)")
    header = f"{'':10}" + "".join(f"{i:>3}" for i in range(N_HYP)) + f"{'R':>3}"
    print(header)

    labels = [_hyp_label(hypothesis) for hypothesis in HYPOTHESES]
    for row, label in enumerate(labels + ["AUCUNE"]):
        cells = "".join(
            "  ·" if value == 0 else f"{value:>3}" for value in MULTI[row]
        )
        print(f"{label:<10}{cells}")

    print("\nLégende :")
    for start in range(0, N_HYP, 8):
        entries = "  ".join(
            f"{i}={labels[i]}" for i in range(start, min(start + 8, N_HYP))
        )
        print(f"  {entries}")

    def percent(value):
        return f"{100 * value:.1f}".replace(".", ",") + " %"

    print(f"\nCas évalués : {total}"
          f"  ({tp + fn} DVB-S, {tn + fp} non DVB-S)")
    print(f"Exactitude : {percent(accuracy)}"
          f" | Précision : {percent(precision)}"
          f" | Rappel : {percent(recall)}")
    print("Diagonale = hypothèse retrouvée ; R = aucune hypothèse / rejet")


def _run_detector(filename):
    return subprocess.run(
        [sys.executable, str(ROOT / "detecteur_dvbs.py"), filename],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _parse_simulator_hypothesis(stdout):
    match = re.search(r"phase=(\d+)°,\s*bit_shift=(\d+)", stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _parse_detector_hypothesis(stdout):
    phase = re.search(r"Phase\s*:\s*(\d+)°", stdout)
    shift = re.search(r"Décalage de bits\s*:\s*(\d+)", stdout)
    if phase and shift:
        return int(phase.group(1)), int(shift.group(1))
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
# 2. Décodeurs Viterbi : 10 cas (Numba + commpy)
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
                 f"cas {case + 1}/{N_CASES} : Viterbi Numba incorrect")

        if det.NUMBA_AVAILABLE:
            reference = det.viterbi_decode(
                det.trellis, coded, mode="hard", terminated=False
            )
            _require(np.array_equal(decoded, reference),
                     f"cas {case + 1}/{N_CASES} : Numba != commpy")
        else:
            reference = det.viterbi_decode(
                det.trellis, coded, mode="hard", terminated=False
            )
            _require(np.array_equal(decoded, reference),
                     f"cas {case + 1}/{N_CASES} : Viterbi commpy incorrect")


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
# 6. Détecteur complet : 10 signaux DVB-S
# ---------------------------------------------------------------------------
def test_detector_cases():
    np.random.seed(42)
    source = sim.generate_ts_packets(2)  # 16 paquets
    n_packets = len(source) // det.TS_PACKET_SIZE

    last_symbols = None
    last_phase = last_shift = None
    for case in range(N_CASES):
        phase = det.PHASES[case % len(det.PHASES)]
        shift = case % 8
        symbols = sim.full_tx_chain(
            source, phase, shift, snr_db=8.0, seed=100 + case
        )
        best = det.detect_symbols(symbols, verbose=False)
        detected = best["score"] >= det.MIN_CONSECUTIVE
        _record_decision(True, detected, (phase, shift),
                         (best["phase"], best["bit_shift"]))
        _require(best["score"] == n_packets,
                 f"cas {case + 1}/{N_CASES} : chaîne={best['score']}, "
                 f"attendu={n_packets}")
        _require((best["phase"], best["bit_shift"]) == (phase, shift),
                 f"cas {case + 1}/{N_CASES} : phase/shift="
                 f"{best['phase']}/{best['bit_shift']}, attendu {phase}/{shift}")
        _require(det.extract_ts(best) == source,
                 f"cas {case + 1}/{N_CASES} : TS extrait différent")
        last_symbols, last_phase, last_shift = symbols, phase, shift

    # Le balayage complet doit donner le même résultat que le préfiltrage.
    best_full = det.detect_symbols(last_symbols, verbose=False, screening=False)
    _require((best_full["score"], best_full["phase"], best_full["bit_shift"])
             == (n_packets, last_phase, last_shift),
             "repli balayage complet : résultat différent du préfiltrage")
    _require(det.extract_ts(best_full) == source,
             "repli balayage complet : TS extrait différent")


# ---------------------------------------------------------------------------
# 6 bis. Toutes les hypothèses de codage : 32 cas (4 phases x 8 décalages)
# ---------------------------------------------------------------------------
def test_all_coding_hypotheses():
    np.random.seed(42)
    source = sim.generate_ts_packets(2)  # 16 paquets
    n_packets = len(source) // det.TS_PACKET_SIZE

    for index, (phase, shift) in enumerate(HYPOTHESES):
        symbols = sim.full_tx_chain(
            source, phase, shift, snr_db=8.0, seed=1000 + index
        )
        best = det.detect_symbols(symbols, verbose=False)
        detected = best["score"] >= det.MIN_CONSECUTIVE
        _record_decision(True, detected, (phase, shift),
                         (best["phase"], best["bit_shift"]))
        _require(detected and best["score"] == n_packets,
                 f"hypothèse {_hyp_label((phase, shift))} : "
                 f"chaîne={best['score']}, attendu={n_packets}")
        _require((best["phase"], best["bit_shift"]) == (phase, shift),
                 f"hypothèse {_hyp_label((phase, shift))} : prédite "
                 f"{_hyp_label((best['phase'], best['bit_shift']))}")
        _require(det.extract_ts(best) == source,
                 f"hypothèse {_hyp_label((phase, shift))} : TS différent")


# ---------------------------------------------------------------------------
# 7. QPSK valide non DVB-S : 10 cas qui doivent être rejetés
# ---------------------------------------------------------------------------
def test_non_dvbs_qpsk_cases():
    for case in range(N_CASES):
        phase = det.PHASES[case % len(det.PHASES)]
        shift = case % 8

        np.random.seed(9000 + case)
        prefix = np.random.randint(0, 2, shift, dtype=np.uint8)
        payload = np.random.randint(0, 2, 2 * 40000, dtype=np.uint8)
        bits = np.concatenate([prefix, payload])
        if len(bits) % 2:
            bits = np.concatenate([bits, np.zeros(1, dtype=np.uint8)])

        symbols = sim.qpsk_modulate(bits, phase_deg=phase)
        symbols = sim.add_noise(symbols, snr_db=8.0)

        best = det.detect_symbols(symbols, verbose=False)
        detected = best["score"] >= det.MIN_CONSECUTIVE
        predicted = ((best["phase"], best["bit_shift"])
                     if best["phase"] is not None else None)
        _record_decision(False, detected, None, predicted)
        _require(best["score"] < det.MIN_CONSECUTIVE,
                 f"cas {case + 1}/{N_CASES} : faux positif QPSK non DVB-S "
                 f"(score={best['score']}, phase={phase}, shift={shift})")


# ---------------------------------------------------------------------------
# 8. Bout en bout par la ligne de commande
# ---------------------------------------------------------------------------
def test_end_to_end_cli():
    """Génération des fixtures, détection CLI et comparaison du TS extrait."""
    for name in (VALID, INVALID):
        out = ROOT / (Path(name).stem + "_extrait.ts")
        if out.exists():
            out.unlink()

    result = subprocess.run(
        [sys.executable, str(ROOT / "simulateur_dvbs.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"simulateur en échec :\n{result.stderr}")
    true_hypothesis = _parse_simulator_hypothesis(result.stdout)

    # Le simulateur initialise np.random.seed(42) : le TS source est reproductible.
    np.random.seed(42)
    source_ts = sim.generate_ts_packets(10)

    # --- Cas valide ---
    result = _run_detector(VALID)
    detected = "Flux MPEG-TS DÉTECTÉ" in result.stdout
    predicted = _parse_detector_hypothesis(result.stdout) if detected else None
    _record_decision(True, detected, true_hypothesis, predicted)
    if not detected:
        raise AssertionError(f"flux valide non détecté :\n{result.stdout}")
    if "Vérification sync 0x47 : OK" not in result.stdout:
        raise AssertionError(f"sync invalide après extraction :\n{result.stdout}")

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
    detected = "Flux MPEG-TS DÉTECTÉ" in result.stdout
    predicted = _parse_detector_hypothesis(result.stdout) if detected else None
    _record_decision(False, detected, None, predicted)
    if detected:
        raise AssertionError(
            f"faux positif sur données aléatoires :\n{result.stdout}"
        )


def run_tests():
    tests = [
        (f"démodulateur QPSK ({N_CASES} cas)",
         test_qpsk_decoder_cases, N_CASES),
        (f"décodeurs Viterbi Numba/commpy ({N_CASES} cas)",
         test_viterbi_decoder_cases, N_CASES),
        (f"désentrelaceur ({N_CASES} cas)",
         test_deinterleaver_cases, N_CASES),
        (f"décodeur Reed-Solomon ({N_CASES} cas)",
         test_reed_solomon_cases, N_CASES),
        (f"désembrouilleur DVB-S ({N_CASES} cas)",
         test_descrambler_cases, N_CASES),
        (f"détecteur complet ({N_CASES} cas)",
         test_detector_cases, N_CASES),
        (f"hypothèses de codage ({len(HYPOTHESES)} cas)",
         test_all_coding_hypotheses, len(HYPOTHESES)),
        (f"QPSK non DVB-S rejeté ({N_CASES} cas)",
         test_non_dvbs_qpsk_cases, N_CASES),
        ("bout en bout CLI (valide + invalide)", test_end_to_end_cli, None),
    ]
    _reset_confusion()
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
    _print_confusion_matrix()
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
