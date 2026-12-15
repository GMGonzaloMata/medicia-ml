import unittest
import numpy as np
from inference import prepare, InputError, normalize, tabular_features, head_score

def fake_head():
    return dict(tab_w=np.zeros((32,8)),tab_b=np.zeros(32),w1=np.zeros((64,1068)),b1=np.zeros(64),
                w2=np.zeros((1,64)),b2=np.zeros(1),medians=np.array([63.,81.,154.,90.,449.]),
                mean=np.array([61.,83.,159.,95.,453.,.1,0.]),scale=np.array([16.,20.,30.,22.,40.,.3,1.]),
                missing_columns=np.array([2,4]))

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.wave=np.tile(np.linspace(-1,1,5000),(12,1)).tolist()
        self.mask=np.ones((12,5000),dtype=int).tolist()
        self.tabs=dict(age_at_ecg=64,sex=1,ventricular_rate=73,pr_interval=None,qrs_duration=100,qt_corrected=420)

    def payload(self): return dict(waveform_uv=self.wave,observed=self.mask,tabular=self.tabs)

    def test_masked_samples_do_not_change_normalization(self):
        self.mask[0][0]=0
        x,frac,t=prepare(self.payload())
        self.wave[0][0]=1e100
        y,_,_=prepare(self.payload())
        np.testing.assert_array_equal(x,y)
        self.assertEqual(x.shape,(1,12,5000))
        self.assertEqual(x[0,0,0],0)
        self.assertTrue(np.isnan(t[3]))
        self.assertAlmostEqual(frac[0],4999/5000)
        self.assertEqual(frac[1],1.)

    def test_missing_signal_is_not_a_negative_prediction(self):
        with self.assertRaises(InputError):
            normalize(np.zeros((12,5000)),np.zeros((12,5000),bool))

    def test_unexpected_fields_do_not_cross_the_contract(self):
        with self.assertRaises(InputError):
            prepare(dict(self.payload(),name='test'))

    def test_missing_sex_is_unscored_not_guessed(self):
        self.tabs['sex']=None
        with self.assertRaises(InputError) as ctx: prepare(self.payload())
        self.assertEqual(str(ctx.exception),'missing_sex')

    def test_tabular_features_follow_the_trained_transformer(self):
        head=fake_head()
        raw=np.array([64,1,73,np.nan,100,np.nan],dtype=float)
        f=tabular_features(raw,head)
        self.assertEqual(f.shape,(8,))
        self.assertAlmostEqual(f[2],(154-159)/30)          # median-imputed PR
        self.assertAlmostEqual(f[5],(1-.1)/.3)              # PR missing flag
        self.assertAlmostEqual(f[6],(1-0)/1.)               # QTc missing flag
        self.assertEqual(f[7],1.)                           # sex passthrough

    def test_head_is_a_probability(self):
        p=head_score(np.zeros(1024),np.ones(12),np.array([64,1,73,90,100,420.]),fake_head())
        self.assertEqual(p,.5)

if __name__=='__main__': unittest.main()
