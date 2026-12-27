"""Tests for the dashboard and independent consistency checks on the exported CSV."""
import csv
import gzip
import io
import json
import statistics
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from ablation_api import respond, status


class Request:
    def __init__(self, command):
        self.command = command
        self.headers = {"Accept-Encoding":"gzip"}
        self.fields = {}
        self.wfile = io.BytesIO()
    def send_response(self, code):
        self.code = code
    send_error = send_response
    def send_header(self,k,v):
        self.fields[k] = v
    def end_headers(self):
        pass


class DashboardTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.out = self.root/"ablation-results"
        self.out.mkdir()
        self.train = self.root/"ablation-orig"
        self.train.mkdir()

    def test_progress(self):
        self.assertEqual(status(self.root)["state"],"preparing")
        (self.out/"summary.json").write_text('{"state":"training","completed_groups":18}')
        p = self.train/"progress.json"
        p.write_text(json.dumps(dict(state="training",updated=0,done=12,private_key="private")))
        s = status(self.root)
        self.assertNotIn("private_key",s["training"])
        self.assertEqual(s["state"],"stale")
        p.write_text(json.dumps(dict(state="training",updated=time.time(),done=12)))
        self.assertEqual(status(self.root)["state"],"training")
        p.write_text('{"state":"completed"}')
        (self.out/"summary.json").write_text('{"state":"completed"}')
        self.assertEqual(status(self.root)["state"],"verifying")
        (self.out/"verified.done").write_text("{}")
        self.assertTrue(status(self.root)["verified"])
        self.assertEqual(status(self.root)["state"],"completed")

    def test_routes(self):
        for filename in ["results.zip","psnr.svg","ssim.svg","matrix.csv","per_image.csv","single_seed.csv"]:
            path = self.out/filename
            path.write_bytes(b"data"*1000)
            for command in ("GET","HEAD"):
                r = Request(command)
                respond(r,self.root,"/api/ablation/"+filename)
                self.assertEqual(r.code,200)
                self.assertIn("attachment",r.fields["Content-Disposition"])
                body = r.wfile.getvalue()
                if body and r.fields.get("Content-Encoding")=="gzip":
                    body=gzip.decompress(body)
                self.assertEqual(body,path.read_bytes() if command=="GET" else b"")
        for name in ("../monitor.py","checkpoint.pt","summary.json","x/matrix.csv","ablation.js"):
            r = Request("GET")
            respond(r,self.root,"/api/ablation/"+name)
            self.assertEqual(r.code,404)


def audit(filename):
    with zipfile.ZipFile(filename) as z:
        assert z.testzip() is None
        data = json.loads(z.read("summary.json"))
        def csv_rows(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
        records = csv_rows("per_image.csv")
        single = csv_rows("single_seed.csv")
        assert len(records)==504 and len(single)==126
        identity = lambda r:(r["dataset"], r["job"], r["removed"])
        assert len({identity(r)+(r["image"],) for r in records})==504
        assert len(csv_rows("matrix.csv"))==len(data["matrix"])==24
        assert sum(r["status"]=="paired" for r in records)==data["paired"]
        assert len(data["single"])==6
        for metric in ("psnr","ssim"):
            tree = ET.fromstring(z.read(metric+".svg"))
            words = list(tree.itertext())
            for r in data["matrix"]+data["single"]:
                batch=[line for line in records+single if identity(line)==identity(r)]
                assert len(batch)==r["total"]
                matched = [item for item in batch if item["status"]=="paired"]
                assert len(matched)==r["n"]
                if not matched:
                    assert r["removed"]=="split" and r["delta_"+metric] is None
                    assert not any(b["value_"+metric] or b["delta_"+metric] for b in batch)
                    continue
                deltas=[float(item["value_"+metric])-float(item["full_"+metric]) for item in matched]
                assert abs(statistics.mean(deltas)-r["delta_"+metric])<1e-10
                assert r["wins_"+metric]==sum(d>0 for d in deltas)
                if r["removed"]!="single" and r["n"]==r["total"]:
                    digits = 4 if metric=="psnr" else 5
                    for key in ("full_", "value_"):
                        assert f"{r[key+metric]:.{digits}f}" in words
    print("Verified",data["completed_groups"],"groups,",data["paired"],"paired rows and both SVGs.")


if __name__=="__main__":
    if len(sys.argv)==2 and sys.argv[1].endswith(".zip"):
        audit(sys.argv[1])
    else:
        unittest.main()
