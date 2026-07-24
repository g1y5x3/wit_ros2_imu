from collections import Counter

from wit_ros2_imu.protocol import (
    OUTPUT_RATE_100_HZ_COMMAND,
    SAVE_COMMAND,
    UNLOCK_COMMAND,
    configure_imu,
    estimate_packet_rate,
    extract_valid_packet_types,
    probe_stream,
)


def make_packet(packet_type, payload=None):
    payload = payload or bytes(8)
    packet = bytearray((0x55, packet_type)) + bytearray(payload)
    packet.append(sum(packet) & 0xFF)
    return packet


class FakeSerial:
    def __init__(self):
        self.writes = []
        self.flush_count = 0

    def write(self, data):
        self.writes.append(data)

    def flush(self):
        self.flush_count += 1


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


class FakeStreamingSerial:
    def __init__(self, clock, packet_interval):
        self.clock = clock
        self.packet_interval = packet_interval
        self.packet = bytes(make_packet(0x51))

    @property
    def in_waiting(self):
        return len(self.packet)

    def reset_input_buffer(self):
        pass

    def read(self, _size):
        self.clock.now += self.packet_interval
        return self.packet


def test_extract_valid_packet_types_handles_noise_and_partial_packets():
    partial_packet = make_packet(0x52)
    read_buffer = bytearray((0x00, 0x01))
    read_buffer.extend(make_packet(0x51))
    read_buffer.extend(partial_packet[:5])

    assert extract_valid_packet_types(read_buffer) == [0x51]
    assert read_buffer == partial_packet[:5]


def test_extract_valid_packet_types_rejects_bad_checksum():
    bad_packet = make_packet(0x51)
    bad_packet[-1] ^= 0xFF
    read_buffer = bad_packet + make_packet(0x59)

    assert extract_valid_packet_types(read_buffer) == [0x59]
    assert not read_buffer


def test_estimate_packet_rate_uses_most_frequent_data_type():
    counts = Counter({0x51: 50, 0x52: 49, 0x53: 50})

    assert estimate_packet_rate(counts, 0.5) == 100.0


def test_probe_stream_recognizes_a_100_hz_connection(monkeypatch):
    clock = FakeClock()
    serial_port = FakeStreamingSerial(clock, packet_interval=0.01)
    monkeypatch.setattr("wit_ros2_imu.protocol.time.monotonic", clock.monotonic)

    rate, counts = probe_stream(
        serial_port,
        timeout=0.75,
        minimum_rate_hz=80.0,
    )

    assert rate == 100.0
    assert counts[0x51] == 5


def test_configure_imu_writes_and_flushes_expected_commands(monkeypatch):
    serial_port = FakeSerial()
    monkeypatch.setattr("wit_ros2_imu.protocol.time.sleep", lambda _: None)

    configure_imu(serial_port, target_baud=115200)

    assert serial_port.writes == [
        UNLOCK_COMMAND,
        OUTPUT_RATE_100_HZ_COMMAND,
        bytes((0xFF, 0xAA, 0x04, 0x06, 0x00)),
        SAVE_COMMAND,
    ]
    assert serial_port.flush_count == 4
