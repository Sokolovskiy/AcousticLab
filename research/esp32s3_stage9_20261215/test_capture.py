"""Protocol fault injection and exact PCM boundary conversion tests."""
import struct
import unittest
import zlib
import numpy as np
from capture import HEADER, decode
from analyze import pcm24, pcm16, metrics


def packet(seq, words=(), overflow=0, errors=0, reason=0):
    payload = struct.pack('<'+'I'*len(words), *words)
    data = HEADER.pack(0x394d5049, seq, len(words)//2, overflow, errors, 1000, reason)+payload
    return data+struct.pack('<I', zlib.crc32(data))


class CaptureTests(unittest.TestCase):
    def test_crc_and_exact_bytes(self):
        data = packet(0, [0x80000000, 0, 0x7fffff00, 0])+packet(1)
        raw, stats = decode(data)
        self.assertTrue(stats['transport_ok'])
        self.assertEqual(raw, struct.pack('<4I', 0x80000000, 0, 0x7fffff00, 0))
        self.assertEqual(stats['frames'], 2)

    def test_every_truncation(self):
        data = packet(0, [1, 2])+packet(1)
        for index in range(len(data)):
            self.assertFalse(decode(data[:index])[1]['transport_ok'])

    def test_crc_corruption(self):
        data = bytearray(packet(0, [1, 2])+packet(1))
        data[28] ^= 1
        self.assertFalse(decode(data)[1]['transport_ok'])
        self.assertEqual(decode(data)[1]['crc_errors'], 1)

    def test_missing_duplicate_reorder(self):
        for sequences in [(1, 2), (0, 0), (1, 0)]:
            data = b''.join(packet(seq, [1, 2]) for seq in sequences)+packet(2)
            self.assertFalse(decode(data)[1]['transport_ok'])

    def test_overflow_read_error_and_trailing(self):
        for data in [packet(0, overflow=1), packet(0, errors=1), packet(0)+b'x', b'bad header'*5]:
            self.assertFalse(decode(data)[1]['transport_ok'])

    def test_stop_is_distinct_from_transport_error(self):
        self.assertEqual(decode(packet(0, reason=1))[1]['stop_reason'], 1)
        self.assertTrue(decode(packet(0, reason=1))[1]['transport_ok'])

    def test_sign_and_full_scale(self):
        words = np.array([0, 0x7fffff00, 0x80000000, 0xffffff00, 0x00010000, 0xffff0000], dtype='<u4')
        expected = [0, 8388607, -8388608, -1, 256, -256]
        np.testing.assert_array_equal(pcm24(words), expected)
        np.testing.assert_array_equal(pcm16(pcm24(words)), [0, 32767, -32768, -1, 1, -1])
        np.testing.assert_array_equal(pcm24(words | 255), expected)

    def test_all_pcm16_values_round_trip(self):
        values = np.arange(-32768, 32768, dtype=np.int64)
        words = ((values*65536) % 2**32).astype('<u4')
        np.testing.assert_array_equal(pcm16(pcm24(words)), values)

    def test_metrics_known_values(self):
        result = metrics(np.array([-32768, 0, 32767, 0]), 32768)
        self.assertEqual(result['peak'], 1)
        self.assertEqual(result['zero_fraction'], .5)
        self.assertEqual(result['clipping_fraction'], .5)
        self.assertEqual(result['dc_offset'], -1/131072)


if __name__ == '__main__':
    unittest.main()
