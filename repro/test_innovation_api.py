import json
import tempfile
import unittest
from pathlib import Path

class InnovationApiTests(unittest.TestCase):
    def test_isolated_experiments_and_real_partial_records(self):
        from innovation_api import payload
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'official';old.mkdir();(old/'status.json').write_text('{"state":"completed"}')
            run=root/'innovation';run.mkdir()
            (run/'status.json').write_text(json.dumps(dict(kind='innovation',state='training',image_count=24,image_index=1,step=500,total_steps=1500,arm='confidence',image_dir='images/kodim01',config={'warmup':500})))
            folder=run/'images/kodim01';folder.mkdir(parents=True)
            (folder/'confidence-metrics.jsonl').write_text('{"step":500,"psnr":23.0}\n{"step":')
            result=payload(root)
            self.assertEqual(len(result['experiments']),1)
            job=result['experiments'][0]
            self.assertEqual(job['curves']['confidence'],[{'step':500,'psnr':23.0}])
            self.assertGreater(job['eta_remaining_seconds'],0)

    def test_completed_has_zero_remaining(self):
        from innovation_api import estimate
        self.assertEqual(estimate({'state':'completed'},[]),0)

    def test_queue_includes_pending_sigma25(self):
        from innovation_api import queue_status
        active=dict(state='training',config={'sigma':50,'warmup':500},image_count=24,image_index=1,
                    arm='confidence',step=700,total_steps=1500,summary=[])
        q=queue_status([active],1000)
        self.assertGreater(q['remaining_seconds'],q['stages'][0]['remaining_seconds'])
        self.assertEqual(q['stages'][1]['state'],'queued')
        self.assertEqual(q['finish_at'],1000+q['remaining_seconds'])

    def test_queue_completed_and_failed(self):
        from innovation_api import queue_status
        jobs=[dict(state='completed',config={'sigma':s},summary=[]) for s in [50,25]]
        self.assertEqual(queue_status(jobs,1000)['remaining_seconds'],0)
        jobs[0]['state']='failed'
        self.assertIsNone(queue_status(jobs,1000)['finish_at'])
