import unittest

class BankUpdateTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        torch.set_num_threads(2)

    def test_policy_rejects_each_unreliable_cue(self):
        from bank_update import confidence_gate
        t=self.t
        args=[t.tensor([.2]*7),t.ones(7,dtype=t.bool),t.ones(7,dtype=t.bool),t.ones(7),t.tensor([.2]*7),t.ones(7,dtype=t.bool)]
        args[0][1]=.01;args[1][2]=False;args[2][3]=False;args[3][4]=.1;args[4][5]=.01;args[5][6]=False
        self.assertEqual(confidence_gate(*args).tolist(),[True,False,False,False,False,False,False])

    def test_preserves_original_half_and_only_accepted_slots(self):
        from bank_update import apply_update
        t=self.t
        original=t.arange(32).reshape(4,8)
        current=original.clone();current[:,4:]+=100
        proposal={'coords':t.arange(200,216).reshape(4,4),'accept':t.tensor([[True,False,True,False]]*4)}
        changed,stats=apply_update(original,current,proposal,'confidence')
        self.assertTrue(t.equal(changed[:,:4],original[:,:4]))
        self.assertTrue(t.equal(changed[:,5],current[:,5]))
        self.assertEqual(stats['replaced_slots'],8)
        unfiltered,_=apply_update(original,current,proposal,'unfiltered')
        self.assertTrue(t.equal(unfiltered[:,4:],proposal['coords']))
        fixed,_=apply_update(original,current,proposal,'fixed')
        self.assertTrue(t.equal(fixed,current))

    def test_proposals_exclude_self_duplicates_and_preserve_global_rng(self):
        from bank_update import propose
        t=self.t;h=w=8;n=h*w;k=8
        t.manual_seed(9);x=t.rand(1,3,h,w)
        original=(t.arange(n)[:,None]+t.arange(1,k+1)[None,:])%n
        rng=t.get_rng_state().clone();before=x.clone()
        a=propose(x,x,x,original,original,50,3,44,candidates=32,patch_size=3,batch=8)
        b=propose(x,x,x,original,original,50,3,44,candidates=32,patch_size=3,batch=8)
        self.assertTrue(t.equal(t.get_rng_state(),rng))
        self.assertTrue(t.equal(a['coords'],b['coords']))
        self.assertTrue((a['coords']!=t.arange(n)[:,None]).all())
        self.assertTrue((a['coords'].sort(1).values[:,1:]!=a['coords'].sort(1).values[:,:-1]).all())
        self.assertFalse(a['scores'].requires_grad)
        self.assertTrue(t.equal(x,before))

    def test_rejected_old_candidate_does_not_duplicate_new_acceptance(self):
        from bank_update import apply_update
        t=self.t;original=t.arange(8).reshape(1,8)
        p={'coords':t.tensor([[5,20,21,22]]),'accept':t.tensor([[True,False,False,False]])}
        changed,stats=apply_update(original,original,p,'confidence')
        self.assertTrue(t.equal(changed,original))
        self.assertEqual(stats['replaced_slots'],0)

    def test_matching_metrics_have_known_error_and_exclude_self(self):
        from bank_eval import evaluate_bank
        t=self.t;clean=t.arange(16,dtype=t.float32).reshape(1,1,4,4)/15
        ids=t.arange(16)[:,None].repeat(1,2)
        bank=ids.clone();bank[:,1]=(t.arange(16)+1)%16
        m=evaluate_bank(clean,bank,patch_size=1,anchors=16,seed=3)
        self.assertAlmostEqual(m['self_match_rate'],.5)
        self.assertEqual(m['evaluated_matches'],16)
        self.assertEqual(m['match_precision'],0)

if __name__=='__main__': unittest.main()
