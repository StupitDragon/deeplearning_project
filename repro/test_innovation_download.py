import http.client
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import innovation_download as export
from monitor import Handler, ThreadingHTTPServer


class DownloadTests(unittest.TestCase):
    def test_archive(self):
        class Quiet(Handler):
            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(('127.0.0.1', 0), Quiet) as server:
            path = Path(tmp) / 'test.zip'
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()

            def get(method='GET', url=export.ROUTE, **headers):
                conn = http.client.HTTPConnection(*server.server_address, timeout=4)
                try:
                    conn.request(method, url, headers=headers)
                    res = conn.getresponse()
                    return res.status, res.headers, res.read()
                finally:
                    conn.close()

            try:
                with patch.object(export, 'ARCHIVE', path):
                    self.assertEqual(get()[0], 404)
                    path.write_bytes(b'abcdef')
                    status, headers, body = get('HEAD')
                    self.assertEqual((status, headers['Content-Length'], body), (200, '6', b''))
                    self.assertEqual(headers['Accept-Ranges'], 'bytes')
                    self.assertIn('attachment', headers['Content-Disposition'])
                    self.assertEqual(get()[2], b'abcdef')
                    status, headers, body = get(Range='bytes=1-3')
                    self.assertEqual((status, headers['Content-Range'], body), (206, 'bytes 1-3/6', b'bcd'))
                    self.assertEqual(get(Range='bytes=-2')[2], b'ef')
                    self.assertEqual(get(Range='bytes=4-')[2], b'ef')
                    self.assertEqual(get(Range='bytes=4-', **{'If-Range':'"old"'})[2], b'abcdef')
                    for invalid in ('bytes=6-', 'bytes=3-1', 'bytes=-0', 'bytes=-', 'bytes=0-2,4-5'):
                        self.assertEqual(get(Range=invalid)[0], 416)
                    self.assertEqual(get(url=export.ROUTE+'/../monitor.py')[0], 404)
                    self.assertEqual(get(url='/downloads/test.zip')[0], 404)
            finally:
                server.shutdown()
                worker.join()
