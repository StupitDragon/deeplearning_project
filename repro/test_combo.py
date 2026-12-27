import csv
import gzip
import json
import tempfile
import threading
import unittest
from pathlib import Path
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from combo_api import respond


class CombinedExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.results = root / 'combo-results'
        self.results.mkdir()
        class TestHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                respond(self,root,self.path)
            do_HEAD = do_GET
            def log_message(self,*args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1',0),TestHandler)
        worker = threading.Thread(target=self.server.serve_forever,daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def req(self, route, method='GET'):
        client = HTTPConnection(*self.server.server_address, timeout=4)
        client.request(method, route, headers={'Accept-Encoding':'gzip'})
        r=client.getresponse()
        body=r.read()
        client.close()
        if body and r.headers.get('Content-Encoding')=='gzip':
            body=gzip.decompress(body)
        return r.status, r.headers, body

    def test_status_and_csv(self):
        self.assertEqual(json.loads(self.req('/api/combo')[2])['state'],'preparing')
        (self.results/'progress.json').write_text('{"processed":123}')
        self.assertEqual(json.loads(self.req('/api/combo')[2])['processed'],123)
        (self.results/'summary.json').write_text(json.dumps(dict(stage='paired', rows=[dict(image='example')]*200)))
        (self.root/'combo-compute').mkdir()
        (self.root/'combo-compute/progress.json').write_text('{"processed":15}')
        self.assertEqual(json.loads(self.req('/api/combo')[2])['checked'],15)
        self.assertEqual(len(json.loads(self.req('/api/combo')[2])['rows']),200)
        for name in ('matrix.csv','per_image.csv','notes_per_image.csv','notes_matrix.csv'):
            (self.results/name).write_text('dataset,job')
            status,h,body=self.req('/api/combo/'+name)
            self.assertEqual((status,body),(200,b'dataset,job'))
            self.assertIn('attachment',h['Content-Disposition'])
        self.assertEqual(self.req('/api/combo','HEAD')[2],b'')

    def test_preview_paths(self):
        for name in ['previews/kodak/g50/kodim01/combo.png','previews/mcmaster/p10/McM18/notes.webp']:
            path=self.results/name
            path.parent.mkdir(parents=True)
            path.write_bytes(b'sample')
            self.assertEqual(self.req('/api/combo/'+name)[2],b'sample')
        for name in ('../monitor.py','summary.json','a/matrix.csv','previews/kodak/../../etc/passwd','previews/kodak/g50/kodim01/secret.png'):
            self.assertEqual(self.req('/api/combo/'+name)[0],404)

    def test_split_upload_progress_does_not_double_count(self):
        from combo_api import dashboard_data
        import unittest.mock as mock
        (self.results/'summary.json').write_text('{"stage":"paired","rows":[]}')
        sizes = {'combo-inputs.zip':340*2**20, 'combo-inputs.334':16*2**20,
                 'combo-inputs.382':20*2**20, 'combo-inputs.430':10*2**20}
        stat, is_file = Path.stat, Path.is_file
        def status(path, *args, **kwargs):
            if path.name in sizes:
                return mock.Mock(st_size=sizes[path.name], st_mode=0o100644)
            return stat(path,*args,**kwargs)
        with mock.patch.object(Path,'stat',status), mock.patch.object(Path,'is_file',lambda p: p.name in sizes or is_file(p)):
            self.assertEqual(dashboard_data(self.results)['transfer'],380*2**20*100//500892698)
            sizes['combo-inputs.zip']=500892698
            self.assertEqual(dashboard_data(self.results)['transfer'],100)
