#!/usr/bin/env python3
"""Prova una sequenza di forze WEART su un dito, senza ROS.

Prima di partire: avvia il Middleware e ferma gli altri client WEART.
Il test inizia dopo la calibrazione e dura 90 secondi:
    0-15 s: forza crescente da 0 a 1.
    15-30 s: forza decrescente da 1 a 0.
    30-90 s: forza casuale per 3 s, poi zero per 2 s, per 12 cicli.
Premi Ctrl+C in qualsiasi momento per interrompere il test.

Esempi, dalla cartella principale del progetto:
    python3 preliminary_test/weart_max_force_index_test.py
    python3 preliminary_test/weart_max_force_index_test.py --duration 90
    python3 preliminary_test/weart_max_force_index_test.py --duration 0
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
import time

from weartsdk import (
    MiddlewareStatusListener,
    TouchEffect,
    WeArtClient,
    WeArtCommon,
    WeArtForce,
    WeArtHapticObject,
    WeArtMessages,
    WeArtTemperature,
    WeArtTexture,
    WeArtThimbleTrackingObject,
    WeArtTrackingCalibration,
    WeArtTrackingRawData,
)


# Parametri del test. Mano, dito e durata sono impostabili anche da terminale.
DEFAULT_HAND = "Right"       # Right = destra, Left = sinistra
DEFAULT_FINGER = "index"     # thumb = pollice, index = indice, middle = medio
FORCE_UPDATE_HZ = 50        # Numero di invii della forza ogni secondo

# Sequenza: 30 s di salita/discesa, poi 60 s di forza casuale alternata a zero.
RAMP_DURATION_S = 30.0
RANDOM_DURATION_S = 60.0
RANDOM_HOLD_S = 3.0
ZERO_HOLD_S = 2.0
DEFAULT_DURATION_S = RAMP_DURATION_S + RANDOM_DURATION_S

FINGER_POINTS = {
    "thumb": WeArtCommon.ActuationPoint.Thumb,
    "index": WeArtCommon.ActuationPoint.Index,
    "middle": WeArtCommon.ActuationPoint.Middle,
}
HAND_LABELS = {"Right": "destra", "Left": "sinistra"}
FINGER_LABELS = {"thumb": "pollice", "index": "indice", "middle": "medio"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test WEART: 30 s di salita/discesa, poi 60 s di forza casuale 3 s / zero 2 s.",
        epilog="Esempio: %(prog)s --hand Right --finger index --duration 90",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ip", default=WeArtCommon.DEFAULT_IP_ADDRESS,
                        help="indirizzo del Middleware WEART")
    parser.add_argument("--port", type=int, default=WeArtCommon.DEFAULT_TCP_PORT,
                        help="porta TCP del Middleware")
    parser.add_argument("--hand", choices=HAND_LABELS, default=DEFAULT_HAND,
                        help="mano: Right = destra, Left = sinistra")
    parser.add_argument("--finger", choices=FINGER_POINTS, default=DEFAULT_FINGER,
                        help="dito: thumb = pollice, index = indice, middle = medio")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_S,
                        help="durata totale dopo la calibrazione; 0 = ripeti i cicli fino a Ctrl+C")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration < 0:
        parser.error("--duration deve essere un numero finito maggiore o uguale a 0")
    return args


def check_connection(client: WeArtClient) -> None:
    if not client.IsConnected():
        raise RuntimeError("Connessione al Middleware WEART assente o interrotta.")


def connect_and_start(client: WeArtClient, status_listener: MiddlewareStatusListener) -> None:
    """Collega il client e avvia il guanto, con le stesse attese del controller ROS."""
    try:
        client.Run()
    except SystemExit as exc:
        # L'SDK termina il processo se non riesce ad aprire il socket.
        raise RuntimeError("Connessione fallita: controlla Middleware, indirizzo e porta.") from exc
    check_connection(client)

    deadline = time.monotonic() + 3.0
    while status_listener.LastStatus().timestamp == 0:
        if time.monotonic() >= deadline:
            print("Nessuno stato iniziale ricevuto: provo comunque ad avviare il guanto.")
            break
        time.sleep(0.1)

    client.Start()
    time.sleep(2.0)
    check_connection(client)
    status = status_listener.LastStatus()
    if status.errorDesc:
        print(f"Il Middleware segnala: {status.errorDesc} (codice {status.statusCode})")
    print("Connessione stabilita.")


def calibrate(client: WeArtClient, calibration: WeArtTrackingCalibration, hand_side) -> None:
    """Aspetta la calibrazione della mano scelta prima di consentire la forza."""
    input("Indossa il guanto, tieni la mano ferma nella posizione di calibrazione e premi INVIO...")
    try:
        client.StartCalibration()
        deadline = time.monotonic() + 20.0
        while not (calibration.getResult() and calibration.getCurrentHand() == hand_side):
            check_connection(client)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Calibrazione non riuscita entro 20 secondi. "
                    "Controlla il guanto e verifica che gli altri client WEART siano chiusi."
                )
            time.sleep(0.2)
    finally:
        client.StopCalibration()
    print("Calibrazione completata.")


def wait_for_device(client: WeArtClient, raw_data: WeArtTrackingRawData,
                    status_listener: MiddlewareStatusListener, hand_side) -> None:
    """Verifica che arrivino dati dal dito e che il Middleware abiliti la forza."""
    client.StartRawData()
    deadline = time.monotonic() + 10.0
    while raw_data.GetLastSample().timestamp == 0:
        check_connection(client)
        if time.monotonic() >= deadline:
            raise RuntimeError("Nessun dato dal dito entro 10 secondi: controlla mano e dito selezionati.")
        time.sleep(0.01)

    deadline = time.monotonic() + 15.0

    while True:
        check_connection(client)
        status = status_listener.LastStatus()
        hand_connected = any(device.handSide == hand_side for device in status.connectedDevices)
        if hand_connected and status.actuationsEnabled:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "Il guanto non è pronto ad applicare la forza dopo 15 secondi: "
                f"mano collegata={hand_connected}, attuazione abilitata={status.actuationsEnabled}."
            )
        time.sleep(0.1)
    print("Il guanto è pronto.")


def stop_force(haptic: WeArtHapticObject, effect: TouchEffect) -> None:
    """Prova anche il comando di stop diretto se la rimozione dell'effetto fallisce."""
    try:
        haptic.RemoveEffect(effect)
    except Exception as exc:
        print(f"Impossibile rimuovere l'effetto: {exc}")
    try:
        haptic.SendMessage(WeArtMessages.StopForceMessage())
    except Exception as exc:
        print(f"Impossibile inviare lo stop della forza: {exc}")


def apply_force_sequence(client: WeArtClient, hand_side, finger_point, duration_s: float) -> None:
    """Esegue la salita/discesa, poi alterna forza casuale e zero; invia sempre a 50 Hz."""
    temperature = WeArtTemperature()
    temperature.active = False
    texture = WeArtTexture(
        active=False,
        texture_type=WeArtCommon.TextureType.AluminiumFineMeshSlow,
        velocity=0.0,
        volume=0.0,
    )
    haptic = WeArtHapticObject(client)
    haptic.handSideFlag = hand_side
    haptic.actuationPointFlag = finger_point
    effect = TouchEffect(temperature, WeArtForce(active=True, force=0.0), texture)

    print("Avvio sequenza di forza. Premi Ctrl+C per interrompere.")
    start_time = time.monotonic()
    last_reported_second = -1
    effect_added = False
    half_ramp_s = RAMP_DURATION_S / 2.0
    cycle_duration_s = RANDOM_HOLD_S + ZERO_HOLD_S
    last_random_cycle = -1
    random_force = 0.0
    random_forces = []
    try:
        while True:
            elapsed_s = time.monotonic() - start_time
            if duration_s > 0 and elapsed_s >= duration_s:
                break
            check_connection(client)

            if elapsed_s < half_ramp_s:
                # Primi 15 secondi: salita lineare da 0 a 1.
                force_value = elapsed_s / half_ramp_s
            elif elapsed_s < RAMP_DURATION_S:
                # Successivi 15 secondi: discesa lineare da 1 a 0.
                force_value = (RAMP_DURATION_S - elapsed_s) / half_ramp_s
            else:
                # Ogni ciclo di 5 secondi ha una forza casuale propria.
                random_elapsed_s = elapsed_s - RAMP_DURATION_S
                cycle_number = int(random_elapsed_s // cycle_duration_s)
                time_in_cycle_s = random_elapsed_s % cycle_duration_s
                if cycle_number != last_random_cycle:
                    random_force = random.uniform(0.0, 1.0)
                    random_forces.append(random_force)
                    last_random_cycle = cycle_number
                    print(f"Ciclo {cycle_number + 1}: forza {random_force:.2f} per 3 s, poi zero per 2 s.")

                # Mantieni lo stesso valore per 3 secondi, poi zero per 2.
                force_value = random_force if time_in_cycle_s < RANDOM_HOLD_S else 0.0

            force = WeArtForce(active=True, force=force_value)
            effect.Set(temperature, force, texture)

            if not effect_added:
                effect_added = True  # AddEffect può già inviare comandi prima di fallire.
                haptic.AddEffect(effect)
            haptic.UpdateEffects()
            # UpdateEffects non reinvia valori invariati: serve anche il comando esplicito.
            haptic.SendMessage(WeArtMessages.SetForceMessage([force.value, 0.0, 0.0]))

            if int(elapsed_s) != last_reported_second:
                if duration_s > 0:
                    print(f"  Forza {force_value:.3f}: {max(0.0, duration_s - elapsed_s):.1f} s rimanenti.")
                else:
                    print(f"  Forza {force_value:.3f} a {elapsed_s:.0f} s. Ctrl+C per terminare.")
                last_reported_second = int(elapsed_s)

            sleep_s = 1.0 / FORCE_UPDATE_HZ
            if duration_s > 0:
                remaining_s = duration_s - (time.monotonic() - start_time)
                sleep_s = min(sleep_s, max(0.0, remaining_s))
            time.sleep(sleep_s)
    finally:
        if effect_added:
            stop_force(haptic, effect)
            print(f"Forze casuali inviate: {[f'{value:.2f}' for value in random_forces]}")


def close_client(client: WeArtClient) -> None:
    """Tenta ogni operazione di chiusura, anche se una precedente fallisce."""
    for operation in (client.StopRawData, client.Stop, client.Close):
        try:
            operation()
        except Exception as exc:
            print(f"Problema durante la chiusura ({operation.__name__}): {exc}")


def main() -> int:
    args = parse_args()
    hand_side = getattr(WeArtCommon.HandSide, args.hand)
    client = WeArtClient(args.ip, args.port, log_level=logging.INFO)

    # I listener ricevono dall'SDK stato del Middleware, calibrazione e dati delle dita.
    status_listener = MiddlewareStatusListener()
    calibration = WeArtTrackingCalibration()
    client.AddMessageListener(status_listener)
    client.AddMessageListener(calibration)
    raw_objects = {}
    for finger, point in FINGER_POINTS.items():
        client.AddThimbleTracking(WeArtThimbleTrackingObject(hand_side, point))
        raw_objects[finger] = WeArtTrackingRawData(hand_side, point)
        client.AddMessageListener(raw_objects[finger])

    duration_label = f"{args.duration:g} secondi" if args.duration else "fino a Ctrl+C"
    print(f"Test WEART: {FINGER_LABELS[args.finger]}, mano {HAND_LABELS[args.hand]}, {duration_label}.")
    print("Lascia aperto il Middleware e chiudi combined_controller e gli altri client WEART.")
    try:
        print(f"\n1/4 — Connessione a {args.ip}:{args.port}")
        connect_and_start(client, status_listener)

        print("\n2/4 — Calibrazione del guanto")
        calibrate(client, calibration, hand_side)

        print("\n3/4 — Verifica del dito e dell'abilitazione della forza")
        wait_for_device(client, raw_objects[args.finger], status_listener, hand_side)

        print("\n4/4 — Applicazione della forza")
        apply_force_sequence(
            client,
            hand_side,
            FINGER_POINTS[args.finger],
            args.duration,
        )
        print("Durata del test completata.")
        return 0
    except KeyboardInterrupt:
        print("\nTest interrotto con Ctrl+C.")
        return 130
    except EOFError:
        print("\nServe un terminale interattivo per premere INVIO e avviare la calibrazione.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\nTest non riuscito: {exc}", file=sys.stderr)
        return 1
    finally:
        close_client(client)


if __name__ == "__main__":
    sys.exit(main())
