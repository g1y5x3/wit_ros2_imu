"""Helpers for the WitMotion serial protocol."""

import time
from collections import Counter


PACKET_HEADER = 0x55
PACKET_SIZE = 11
DATA_PACKET_TYPES = frozenset((0x51, 0x52, 0x53, 0x59))

UNLOCK_COMMAND = bytes((0xFF, 0xAA, 0x69, 0x88, 0xB5))
OUTPUT_RATE_100_HZ_COMMAND = bytes((0xFF, 0xAA, 0x03, 0x09, 0x00))
SAVE_COMMAND = bytes((0xFF, 0xAA, 0x00, 0x00, 0x00))

BAUD_REGISTER_VALUES = {
    4800: 0x01,
    9600: 0x02,
    19200: 0x03,
    38400: 0x04,
    57600: 0x05,
    115200: 0x06,
    230400: 0x07,
    460800: 0x08,
    921600: 0x09,
}


def extract_valid_packet_types(read_buffer):
    """Remove complete packets from a buffer and return their packet types."""
    packet_types = []

    while len(read_buffer) >= PACKET_SIZE:
        if read_buffer[0] != PACKET_HEADER:
            del read_buffer[0]
            continue

        packet = read_buffer[:PACKET_SIZE]
        if (sum(packet[:10]) & 0xFF) != packet[10]:
            del read_buffer[0]
            continue

        if packet[1] in DATA_PACKET_TYPES:
            packet_types.append(packet[1])
        del read_buffer[:PACKET_SIZE]

    return packet_types


def estimate_packet_rate(packet_counts, elapsed_seconds):
    """Estimate the sensor sample rate from the most frequent packet type."""
    if not packet_counts or elapsed_seconds <= 0.0:
        return 0.0
    return max(packet_counts.values()) / elapsed_seconds


def probe_stream(serial_port, timeout, minimum_rate_hz):
    """Return the observed packet rate and counts for a serial connection."""
    serial_port.reset_input_buffer()
    read_buffer = bytearray()
    packet_counts = Counter()
    start_time = time.monotonic()

    while time.monotonic() - start_time < timeout:
        waiting = serial_port.in_waiting
        chunk = serial_port.read(max(waiting, 1))
        if chunk:
            read_buffer.extend(chunk)
            packet_counts.update(extract_valid_packet_types(read_buffer))

            elapsed = time.monotonic() - start_time
            rate = estimate_packet_rate(packet_counts, elapsed)
            if max(packet_counts.values(), default=0) >= 5 and rate >= minimum_rate_hz:
                return rate, packet_counts

    elapsed = time.monotonic() - start_time
    return estimate_packet_rate(packet_counts, elapsed), packet_counts


def configure_imu(serial_port, target_baud=115200, command_delay=0.1):
    """Configure and persist the 100 Hz output rate and requested baud rate."""
    try:
        baud_register_value = BAUD_REGISTER_VALUES[target_baud]
    except KeyError as exc:
        supported = ", ".join(str(baud) for baud in BAUD_REGISTER_VALUES)
        raise ValueError(
            f"Unsupported WitMotion baud rate {target_baud}; expected one of: {supported}"
        ) from exc

    commands = (
        UNLOCK_COMMAND,
        OUTPUT_RATE_100_HZ_COMMAND,
        bytes((0xFF, 0xAA, 0x04, baud_register_value, 0x00)),
        SAVE_COMMAND,
    )

    for command in commands:
        serial_port.write(command)
        serial_port.flush()
        time.sleep(command_delay)
