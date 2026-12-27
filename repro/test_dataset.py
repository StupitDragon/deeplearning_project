import struct
import tempfile
import unittest
from pathlib import Path

class DatasetTests(unittest.TestCase):
    def test_original_dimensions_accepted_resized_rejected(self):
        from dataset_check import validate_kodak_dimensions
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'kodim01.png'
            for size in [(768,512),(512,768)]:
                p.write_bytes(b'\x89PNG\r\n\x1a\n'+b'\0\0\0\rIHDR'+struct.pack('>II',*size))
                self.assertEqual(validate_kodak_dimensions(p),size)
            p.write_bytes(b'\x89PNG\r\n\x1a\n'+b'\0\0\0\rIHDR'+struct.pack('>II',500,500))
            with self.assertRaisesRegex(ValueError,'500'):
                validate_kodak_dimensions(p)

    def test_non_png_rejected(self):
        from dataset_check import validate_kodak_dimensions
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'bad.png'
            p.write_text('download error')
            with self.assertRaises(ValueError):
                validate_kodak_dimensions(p)
