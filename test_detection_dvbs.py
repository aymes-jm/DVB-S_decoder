"""
Tests unitaires et de bout en bout du détecteur DVB-S.

Hypothèse du détecteur : les symboles IQ sont déjà synchronisés et filtrés
SRRC ; ils correspondent au symbole à l'instant de décision.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

import detecteur_dvbs as det
import simulateur_dvbs as sim

ROOT = Path(__file__).resolve().parent
VALID = "signal_dvbs_valide.bin"
INVALID = "signal_dvbs_invalide.bin"


def _run_detector(filename):
    return subprocess.run(
        [sys.executable, str(ROOT / "detecteur_dvbs.py"), filename],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def _ensure_signals():
    """Génère les fixtures si elles manquent (simulateur déterministe)."""
    if (ROOT / VALID).exists() and (ROOT / INVALID).exists():
        return
    result = subprocess.run(
        [sys.executable, str(ROOT / "simulateur_dvbs.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"simulateur en échec :\n{result.stderr}")


def test_qpsk_demodulation():
    """Le mapping QPSK Gray du modulateur doit être inversé par le démodulateur."""
    rng = np.random.default_rng(1234)
    bits = rng.integers(0, 2, 4096, dtype=np.uint8)
    for phase in (0, 90, 180, 270):
        symbols = sim.qpsk_modulate(bits, phase_deg=phase)
        recovered = det.qpsk_demodulate(symbols, phase_deg=phase)
        if not np.array_equal(recovered, bits):
            raise AssertionError(f"QPSK non réciproque pour phase={phase}°")


def test_interleaver_roundtrip():
    """Entrelacement puis désentrelacement avec flush doit restituer les données."""
    rng = np.random.default_rng(42)
    data = rng.integers(0, 256, 8192, dtype=np.uint8).tobytes()
    interleaved = sim.convolutional_interleave(data, flush=True)
    deinterleaved = det.convolutional_deinterleave(interleaved, flush=True)
    delay = sim.DEINT_DELAY
    recovered = deinterleaved[delay:delay + len(data)]
    if recovered != data:
        raise AssertionError("entrelacement/désentrelacement non réciproque")


def test_known_parameters_recovery():
    """Avec les vrais paramètres, le détecteur doit restituer tout le TS."""
    np.random.seed(42)
    source_ts = sim.generate_ts_packets(2)  # 16 paquets
    n_packets = len(source_ts) // sim.TS_PACKET_SIZE
    for phase in (0, 90, 180, 270):
        for bit_shift in (0, 1, 5, 7):
            symbols = sim.full_tx_chain(
                source_ts, phase, bit_shift, snr_db=8.0, seed=7
            )
            decoded, start, chain, _ = det.decode_chain(symbols, phase, bit_shift)
            if decoded is None:
                raise AssertionError(
                    f"décodage nul (phase={phase}°, shift={bit_shift})"
                )
            if chain != n_packets:
                raise AssertionError(
                    f"chaîne={chain}, attendu={n_packets} "
                    f"(phase={phase}°, shift={bit_shift})"
                )
            ts = det.extract_ts(
                {"decoded": decoded, "start": start, "score": chain}
            )
            if ts != source_ts:
                raise AssertionError(
                    f"TS extrait différent (phase={phase}°, shift={bit_shift})"
                )


def test_fast_viterbi_matches_commpy():
    """Le Viterbi Numba doit produire exactement la sortie de commpy."""
    if not det.NUMBA_AVAILABLE:
        print("  (numba absent : test ignoré)")
        return
    rng = np.random.default_rng(1234)
    bits = rng.integers(0, 2, 20000, dtype=np.uint8)
    fast = det.viterbi_hard(bits)
    reference = det.viterbi_decode(
        det.trellis, bits, mode="hard", terminated=False
    )
    if not np.array_equal(fast, reference):
        raise AssertionError("sorties Viterbi Numba/commpy différentes")


def test_prefix_screening():
    """Le préfiltrage doit retrouver la phase et le décalage exacts."""
    np.random.seed(42)
    source = sim.generate_ts_packets(2)
    for phase, shift in ((0, 0), (90, 1), (180, 5), (270, 7)):
        symbols = sim.full_tx_chain(source, phase, shift, snr_db=8.0, seed=7)
        scores = det.prefix_sync_scores(symbols)
        if not scores:
            raise AssertionError(f"préfiltrage vide (phase={phase}°)")
        n_sync, run, found_phase, found_shift = scores[0]
        if (found_phase, found_shift) != (phase, shift):
            raise AssertionError(
                f"préfiltrage -> phase={found_phase}°, shift={found_shift} "
                f"au lieu de {phase}°, {shift}"
            )
        if n_sync < det.PREFIX_PACKETS - 1:
            raise AssertionError(
                f"score de sync trop faible : {n_sync}/{det.PREFIX_PACKETS}"
            )


def test_detect_valid_file():
    """Détection directe du fichier valide, TS identique octet-à-octet."""
    _ensure_signals()
    best = det.detect(str(ROOT / VALID), verbose=False)
    if best["score"] != 80:
        raise AssertionError(f"chaîne={best['score']}, attendu 80")
    ts = det.extract_ts(best)
    np.random.seed(42)
    if ts != sim.generate_ts_packets(10):
        raise AssertionError("TS extrait différent du TS source")


def test_full_scan_fallback():
    """Le balayage complet (sans préfiltrage) doit donner le même résultat."""
    _ensure_signals()
    best = det.detect(str(ROOT / VALID), verbose=False, screening=False)
    if best["score"] != 80:
        raise AssertionError(f"chaîne={best['score']}, attendu 80")
    ts = det.extract_ts(best)
    np.random.seed(42)
    if ts != sim.generate_ts_packets(10):
        raise AssertionError("TS extrait différent du TS source")


def test_invalid_rejected():
    """Le signal aléatoire doit rester rejeté par le chemin rapide."""
    _ensure_signals()
    best = det.detect(str(ROOT / INVALID), verbose=False)
    if best["score"] >= det.MIN_CONSECUTIVE:
        raise AssertionError(f"faux positif : chaîne={best['score']}")


def test_end_to_end():
    """Génération des signaux, détection CLI et comparaison du TS extrait."""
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

    # Le simulateur initialise np.random.seed(42) : le TS source est reproductible.
    np.random.seed(42)
    source_ts = sim.generate_ts_packets(10)

    # --- Cas valide ---
    result = _run_detector(VALID)
    if "Flux MPEG-TS DÉTECTÉ" not in result.stdout:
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
    if "Flux MPEG-TS DÉTECTÉ" in result.stdout:
        raise AssertionError(f"faux positif sur données aléatoires :\n{result.stdout}")


def run_tests():
    tests = [
        ("démodulation QPSK (mapping Gray)", test_qpsk_demodulation),
        ("entrelaceur/désentrelaceur", test_interleaver_roundtrip),
        ("Viterbi Numba == commpy", test_fast_viterbi_matches_commpy),
        ("préfiltrage des 32 hypothèses", test_prefix_screening),
        ("récupération à paramètres connus", test_known_parameters_recovery),
        ("détection du fichier valide", test_detect_valid_file),
        ("repli balayage complet", test_full_scan_fallback),
        ("rejet du signal invalide", test_invalid_rejected),
        ("bout en bout (valide + invalide)", test_end_to_end),
    ]
    passed = 0
    for name, fn in tests:
        print(f"\n--- {name} ---")
        try:
            fn()
            print("✅ SUCCÈS")
            passed += 1
        except Exception as exc:
            print(f"❌ ÉCHEC : {exc}")
    print(f"\nRésumé : {passed}/{len(tests)} tests réussis")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if run_tests() else 1)
