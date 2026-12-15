import unittest
import numpy as np
from inference import prepare, InputError, normalize

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.wave=np.tile(np.linspace(-1,1,5000),(12,1)).tolist()
        self.mask=np.ones((12,5000),dtype=int).tolist()
        self.tabs=dict(age_at_ecg=64,sex=1,ventricular_rate=73,pr_interval=None,qrs_duration=100,qt_corrected=420)

    def test_masked_samples_do_not_change_normalization(self):
        self.mask[0][0]=0
        p=dict(waveform_uv=self.wave,observed=self.mask,tabular=self.tabs)
        x,t=prepare(p)
        self.wave[0][0]=1e100
        y,_=prepare(p)
        np.testing.assert_array_equal(x,y)
        self.assertEqual(x.shape,(1,12,5000))
        self.assertEqual(x[0,0,0],0)
        self.assertTrue(np.isnan(t[0,3]))

    def test_missing_signal_is_not_a_negative_prediction(self):
        with self.assertRaises(InputError):
            normalize(np.zeros((12,5000)),np.zeros((12,5000),bool))

    def test_unexpected_fields_do_not_cross_the_contract(self):
        with self.assertRaises(InputError):
            prepare(dict(waveform_uv=self.wave,observed=self.mask,tabular=self.tabs,name='test'))

if __name__=='__main__': unittest.main()
