"""Offline checks only: no Falcor device, renderer, or GPU execution."""
import itertools
import math
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
import nominal_proximity_experiment as ex


class ProximityTests(unittest.TestCase):
    def test_algorithm_r_exact_uniform_subsets(self):
        # Enumerate every bounded-draw sequence. Every sequence is equiprobable;
        # each distinct K-subset must have exactly the same multiplicity.
        for n in range(1,8):
            for k in range(1,min(6,n)+1):
                counts=Counter()
                for draws in itertools.product(*(range(t+1) for t in range(k,n))):
                    selected=list(range(k))
                    for t,slot in zip(range(k,n),draws):
                        if slot<k:selected[slot]=t
                    counts[tuple(sorted(selected))]+=1
                self.assertEqual(len(counts),math.comb(n,k))
                self.assertEqual(len(set(counts.values())),1)

    def test_ancestry_groups_weight_not_addresses(self):
        r=ex.lineage(np.array([[1,1,1,1],[1,1,1,1],[0,0,0,0.]]),
                     np.array([[1,2,3,4],[9,9,9,9],[ex.INVALID]*4],dtype=np.uint32))
        self.assertAlmostEqual(r['meanDistinctRoots'],5/3)
        self.assertAlmostEqual(r['meanRootWeightConcentration'],5/3)
        self.assertAlmostEqual(r['fractionWithDuplicateRoots'],1/3)
        with self.assertRaises(AssertionError):ex.lineage([[1]],np.array([[ex.INVALID]],dtype=np.uint32))

    def test_physical_channel_metrics_keep_reference_epsilon(self):
        got=ex.metrics(np.array([1.,3.]),np.array([2.,2.]),.1)
        self.assertEqual(got['RMSE'],1.)
        self.assertAlmostEqual(got['relRMSE'],1/2.1)
        self.assertAlmostEqual(got['MAPE'],1/2.1)

    def test_fixed_cohort_all_channels_and_boundaries(self):
        ids=ex.sample_ids()
        self.assertEqual(len(ids),24576)
        self.assertEqual(len(np.unique(ids)),len(ids))
        self.assertTrue(np.all(ids<11059200))
        self.assertTrue(np.array_equal(ids.reshape(-1,3)%3,np.tile(np.arange(3),(8192,1))))
        self.assertEqual(len(ex.sample_ids(3)),3)
        self.assertTrue(np.array_equal(ex.sample_ids(3),np.arange(3)))

    def test_shared_masks_exclude_underfill_never_duplicate(self):
        population=np.array([[2,3,6,8],[5,4,6,9],[9,8,7,11]])
        self.assertEqual(np.all(population>=3,axis=0).tolist(),[False,True,True,True])
        self.assertEqual(np.all(population>=6,axis=0).tolist(),[False,False,True,True])

    def test_mask_preserves_seed_target_alignment_for_ancestry(self):
        selected=np.zeros((2,4,7,3,4),dtype='<f4')
        selected[:,:,:,0,2]=np.uint32(ex.INVALID).view('<f4')
        for seed in range(2):
            for target in range(4):
                slot=(seed+target)%7
                selected[seed,target,slot,0,0]=seed+target+1
                selected[seed,target,slot,0,2]=np.uint32(10*seed+target).view('<f4')
        got=ex.masked_lineage(selected,np.array([True,False,True,True]))
        self.assertEqual(got['meanPositiveInputs'],1.)
        self.assertEqual(got['meanDistinctRoots'],1.)

    def test_analysis_pipeline_on_synthetic_captures(self):
        # This is generated test data, not a renderer measurement.
        ids=np.array([3,4,5],dtype=np.uint32)
        h=np.zeros((6,3,4,4),dtype='<f4');s=np.zeros((6,3,7,3,4),dtype='<f4')
        h[:,:,0,1]=1.75;h[:,:,0,3]=8;h[:,:,1,3]=ids.view('<f4')[None,:]
        h[:,:,3,0]=ids[None,:]
        for a,arm in enumerate(ex.ARMS):
            h[a,:,0,2]=arm['neighbors']
            s[a,:,:,0,2:4]=np.uint32(ex.INVALID).view('<f4')
            for target in range(3):
                inputs=list(range(arm['neighbors']))
                inputs=[(0,1,2,6,7,8)[q] for q in inputs]
                for slot,source in list(enumerate(inputs))+[(6,int(ids[target]))]:
                    s[a,target,slot,0]=[1.,1.,np.uint32(source).view('<f4'),np.uint32(source).view('<f4')]
                    s[a,target,slot,1,3]=s[a,target,slot,2,3]=1.
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);np.save(out/'ref.npy',np.full((1,4,3),2.))
            manifest={'reference':{'path':str(out/'ref.npy')}}
            capture=({'nominalMap':'mock'},h,s,np.full(3,.25,dtype='f4'))
            with patch.object(ex,'verify',return_value=manifest),patch.object(ex,'sample_ids',return_value=ids), \
                 patch.object(ex,'load_capture',return_value=capture),patch('numpy.fromfile',return_value=np.zeros(11059200,dtype='u1')):
                ex.analyze(out)
            result=ex.common.read(out/'results.json')
            self.assertEqual(len(result['rows']),6)
            self.assertTrue(all(row['metrics']['RMSE']==0 for row in result['rows']))


if __name__=='__main__':unittest.main()
