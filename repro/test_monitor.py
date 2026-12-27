import json
import tempfile
import unittest
from pathlib import Path

class MonitorTests(unittest.TestCase):
    def test_missing_and_partial_records(self):
        from monitor import read_records
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'metrics.jsonl'
            self.assertEqual(read_records(p), [])
            p.write_text('{"step":1,"loss":0.2}\n{"step":', encoding='utf-8')
            self.assertEqual(read_records(p), [{'step': 1, 'loss': 0.2}])

    def test_atomic_status_and_nonfinite(self):
        from monitor import write_status
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'status.json'
            write_status(p, {'state': 'running', 'psnr': float('inf')})
            self.assertEqual(json.loads(p.read_text()), {'state': 'running', 'psnr': None})

if __name__ == '__main__':
    unittest.main()
