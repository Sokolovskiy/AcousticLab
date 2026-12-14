"""Exercise capture completeness and integrity rejection with synthetic log events."""
import copy
import json
import unittest
from collect import collect

class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.reference = dict(model_sha256='model',inputs_sha256='inputs',samples=[dict(sample=0,nodes=[dict(node=0,tensor=4,hash=123,op='CONV_2D')])])
        self.events = [dict(event='start',model_sha256='model',inputs_sha256='inputs')]
        for repeat in range(2):
            self.events += [dict(event='invoke',sample=0,repeat=repeat,us=110,ok=True),dict(event='node',sample=0,repeat=repeat,node=0,tensor=4,hash=123,us=100),dict(event='output',sample=0,repeat=repeat,hex='0000')]
        self.events.append(dict(event='complete',samples=1))
    def run_capture(self):
        return collect(self.reference,'\n'.join('BENCH '+json.dumps(x) for x in self.events))
    def test_profile(self):
        result=self.run_capture()
        self.assertEqual(result['mean_kernel_sum_us'],100)
        self.assertEqual(result['mean_instrumentation_overhead_us'],10)
        self.assertTrue(result['outputs_bit_exact_between_repeats'])
    def test_missing_completion(self):
        self.events.pop()
        with self.assertRaises(AssertionError): self.run_capture()
    def test_payload_mismatch(self):
        self.events[0]['inputs_sha256']='wrong'
        with self.assertRaises(AssertionError): self.run_capture()
    def test_duplicate_node(self):
        self.events.insert(2,copy.deepcopy(self.events[2]))
        with self.assertRaises(AssertionError): self.run_capture()
    def test_missing_output(self):
        self.events=[x for x in self.events if x['event']!='output']
        with self.assertRaises(AssertionError): self.run_capture()
    def test_failure(self):
        self.events[1]['ok']=False
        with self.assertRaises(AssertionError): self.run_capture()
    def test_divergence(self):
        self.events[2]['hash']=99
        result=self.run_capture()
        self.assertEqual(result['comparisons'][0]['first_divergent_node'],0)
        self.assertFalse(result['intermediate_hashes_repeatable'])
    def test_two_boots(self):
        self.events.append(self.events[0])
        with self.assertRaises(AssertionError): self.run_capture()

if __name__=='__main__': unittest.main()
