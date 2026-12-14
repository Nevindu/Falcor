"""CPU-only scientific and bookkeeping checks; never invokes Falcor."""
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

import psf_disparity_sweep as sweep
import psf_sweep_core as core


class PSFSweepTests(unittest.TestCase):
    def setUp(self):
        self.settings = sweep.read(sweep.ASSETS/'settings.json')
        self.profile = sweep.read(sweep.ASSETS/'calibration.json')
        self.profile['optics']['reverseViews'] = True
        self.config = sweep.read(sweep.DEFAULT_CONFIG)

    def test_depth_inverse_and_fixed_projection(self):
        cases = core.make_cases(self.settings,self.profile,self.config)
        self.assertEqual(len(cases),12)
        for case in cases:
            z = case['depthMeters']
            self.assertAlmostEqual(core.disparity(self.settings,self.profile,z,682),case['disparityQuiltPixelsPerView'],places=11)
            for size in ((1440,2560),(372,682)):
                actual = core.project(case['settings'],self.profile,*size,32.5)
                expected = core.project(self.settings,self.profile,*size,32.5)
                np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-12)
            self.assertEqual(case['settings']['emitterDiameterMeters'],.0015)

    def test_projection_against_ray_plane_construction(self):
        for d in [-4,0,4]:
            z = core.depth_from_disparity(self.settings,self.profile,d)
            s = copy.deepcopy(self.settings)
            s['depthOffsetMeters'] = z-1.2
            for v in [0,32,65]:
                ox = (v-32.5)*self.profile['camera']['viewSpacing']
                # Independently intersect camera->source with convergence plane.
                plane_x = ox+(s['emitterXYMeters'][0]-ox)*1.2/z
                plane_y = s['emitterXYMeters'][1]*1.2/z
                focal = 2560*35/24
                expected = [720+focal*plane_x/1.2,1280-focal*plane_y/1.2]
                np.testing.assert_allclose(core.project(s,self.profile,1440,2560,v),expected,rtol=0,atol=2e-12)

    def test_fixed_quilt_pixel_diameter_preserves_zero_and_reference(self):
        cfg=copy.deepcopy(self.config)
        cfg.update(sourcePolicy='fixed-quilt-pixel-diameter-and-radiance',
                   sourcePixelDiameter=682*35/24*.0015/1.2,
                   disparitiesQuiltPixelsPerView=[-5.5,-4,0,4,5,5.5])
        cases=sweep.make_plan(cfg,self.settings,self.profile)['cases']
        for case in cases:
            diameter=case['settings']['emitterDiameterMeters']
            if case['kind']=='regression':
                self.assertEqual(diameter,.0015)
                continue
            self.assertAlmostEqual((682*35/24)*diameter/case['depthMeters'],cfg['sourcePixelDiameter'],places=12)
            self.assertAlmostEqual(diameter/.0015,case['depthMeters']/1.2,places=12)
            if case['disparityQuiltPixelsPerView']==0:
                self.assertAlmostEqual(diameter,.0015,places=15)
        for invalid in [0,-1,float('nan'),float('inf')]:
            cfg['sourcePixelDiameter']=invalid
            with self.assertRaises(ValueError): sweep.make_plan(cfg,self.settings,self.profile)

    def dense_oracle(self, route):
        # Independent full-panel gather, equivalent to the November experiment.
        # It does not enumerate source candidates or use selected_view/lookup.
        s,p = self.settings,self.profile
        xs = np.arange(1440,dtype=np.float32)[None,:]
        result = np.zeros((2560,1440,3),np.uint8)
        pitch,tilt,offset = [np.float32(p['optics'][k]) for k in ('lineCount','tanTilt','offset')]
        view = np.arange(66,dtype=np.float64)
        ox = (view-32.5)*p['camera']['viewSpacing']
        z = s['convergenceDistanceMeters']+s['depthOffsetMeters']
        width,height = (1440,2560) if route=='direct' else (372,682)
        focal = height*35/24
        px = width/2+focal*(s['emitterXYMeters'][0]/z+ox*(1/1.2-1/z))
        py = height/2-focal*s['emitterXYMeters'][1]/z
        lookup_x = np.floor(np.clip((xs+np.float32(.5))*np.float32(372)/np.float32(1440)-np.float32(.5),0,371)+np.float32(.5)).astype(int)
        for y0 in range(0,2560,128):
            ys = np.arange(y0,y0+128,dtype=np.float32)[:,None]
            tilted = (3*ys.astype(np.float64)*float(tilt)).astype(np.float32)
            lookup_y = np.floor(np.clip((ys+np.float32(.5))*np.float32(682)/np.float32(2560)-np.float32(.5),0,681)+np.float32(.5)).astype(int)
            for c in range(3):
                raw = (((3*xs+c+tilted)-offset).astype(np.float64)/float(pitch)).astype(np.float32)
                selected = 65-np.minimum(((raw-np.floor(raw))*np.float32(66)).astype(int),65)
                if route=='direct':
                    hit = (xs==np.floor(px[selected]-(c+.5)/3+.5)) & (ys==math.floor(py))
                else:
                    hit = (lookup_x==np.floor(px[selected])) & (lookup_y==math.floor(py))
                result[y0:y0+128,:,c] = hit
        return result

    def test_historical_full_panel_masks_and_independent_gather(self):
        expected = {
            'direct':(6,'36d4a57b86fc4ae446d48bc9c636943ff81b17ad2d99d8b82460992eb8345255'),
            'quilt-nearest':(48,'3814d4bcbdb82794935b1493bc9a5ca2be2d405407dd2cb49897bbc60e2a6b9d')}
        for route,(count,digest) in expected.items():
            with self.subTest(route=route):
                rows,_ = core.analytic_samples(self.settings,self.profile,route)
                self.assertEqual(len(rows),count)
                mask = sweep.panel_from_rows(rows,self.profile).astype(np.uint8)
                self.assertEqual(hashlib.sha256(mask.tobytes()).hexdigest(),digest)
                np.testing.assert_array_equal(mask,self.dense_oracle(route))

    def test_reversal_and_lookup_edges(self):
        normal = copy.deepcopy(self.profile['optics'])
        normal['reverseViews'] = False
        for x,y,c in [(0,0,0),(1439,2559,2),(485,1278,0),(1058,1278,1)]:
            self.assertEqual(core.selected_view(x,y,c,normal)+core.selected_view(x,y,c,self.profile['optics']),65)
        self.assertEqual(core.nearest_lookup(0,1440,372),0)
        self.assertEqual(core.nearest_lookup(1439,1440,372),371)

    def test_rendered_readback_analysis_and_quilt_conversion(self):
        rows,_ = core.analytic_samples(self.settings,self.profile,'direct')
        direct = sweep.panel_from_rows(rows,self.profile)
        self.assertEqual(sweep.render_rows(direct,self.settings,self.profile,'direct'),rows)
        quilt = np.zeros((4092,4092,3),dtype=np.float32)
        for v in range(66):
            x,y = core.project(self.settings,self.profile,372,682,v)
            quilt[(5-v//11)*682+math.floor(y),(v%11)*372+math.floor(x)] = 1
        expected,_ = core.analytic_samples(self.settings,self.profile,'quilt-nearest')
        self.assertEqual(sweep.render_rows(quilt,self.settings,self.profile,'quilt-nearest'),expected)

    def test_empty_and_centroid_vs_rms(self):
        summary,pv = core.summarize([],66)
        self.assertEqual(summary['missingViewFraction'],1)
        self.assertIsNone(summary['channels']['R']['rmsResidualX'])
        self.assertEqual(len(pv),66)
        row = core.sample_record(485,1278,0,1,12,self.settings,self.profile,'direct')
        summary,_ = core.summarize([row],66)
        self.assertAlmostEqual(summary['channels']['R']['rmsResidualX'],abs(row['residualX']))
        self.assertEqual(summary['channels']['R']['standardDeviationX'],0)

    def test_plans_keep_branches_and_routes_separate(self):
        plan = sweep.make_plan(self.config,self.settings,self.profile)
        self.assertEqual(len(plan['jobs']),24)
        self.assertEqual(plan['spp'],4096)
        self.config['includeQuiltComparison'] = True
        self.assertEqual(len(sweep.make_plan(self.config,self.settings,self.profile)['jobs']),48)
        self.config['interlacedViewMode'] = 'Continuous'
        with self.assertRaises(ValueError):
            sweep.make_plan(self.config,self.settings,self.profile)

    def test_invalid_depth_and_overflow_seed_rejected(self):
        with self.assertRaises(ValueError):
            core.depth_from_disparity(self.settings,self.profile,100)
        self.config['render']['firstSeed'] = 2**32-1
        with self.assertRaises(ValueError):
            sweep.make_plan(self.config,self.settings,self.profile)

    def test_render_requires_explicit_execution_before_any_process(self):
        with patch.object(sweep.subprocess,'run') as process:
            with self.assertRaises(RuntimeError):
                sweep.run_branch(Path('unused'),'rendered')
            process.assert_not_called()

    def test_corrupt_output_is_not_success_and_attempts_are_preserved(self):
        # Only tiny bookkeeping fixtures; no benchmark images are written on C:.
        fixture_root = (sweep.WORK/'tmp').resolve()
        with tempfile.TemporaryDirectory(dir=fixture_root,prefix='psf-unit-') as td:
            job = Path(td)
            self.assertTrue(job.resolve().is_relative_to(fixture_root))
            sweep.write(job/'plan.json',{'id':'fixture'})
            a = sweep.new_attempt(job)
            sweep.write(a/'summary.json',{'litSubpixels':6})
            sweep.write(a/'completion.json',dict(complete=True,jobPlanSHA256=sweep.sha(job/'plan.json'),
                        outputs={'summary.json':sweep.sha(a/'summary.json')}))
            self.assertEqual(sweep.successful(job),a)
            sweep.write(a/'summary.json',{'litSubpixels':7})
            self.assertIsNone(sweep.successful(job))
            b = sweep.new_attempt(job)
            self.assertEqual(b.name,'attempt-0002')
            self.assertTrue((a/'summary.json').exists())

    def test_campaign_requires_all_jobs_and_invalidates_stale_marker(self):
        fixture_root = (sweep.WORK/'tmp').resolve()
        with tempfile.TemporaryDirectory(dir=fixture_root,prefix='psf-status-unit-') as td:
            out = Path(td)
            self.assertTrue(out.resolve().is_relative_to(fixture_root))
            items = [dict(id='reference/'+b+'-direct',case='reference',branch=b,route='direct')
                     for b in ['analytic','rendered']]
            plan = dict(jobs=items,qualification='Unit fixture',
                        cases=[dict(id='reference',disparityQuiltPixelsPerView=3.051575)])
            sweep.write(out/'manifest.json',{})
            for item in items:
                job = out/'jobs'/item['id']
                sweep.write(job/'plan.json',item)
                a = sweep.new_attempt(job)
                sweep.write(a/'summary.json',{'litSubpixels':1})
                sweep.write(a/'completion.json',dict(complete=True,jobPlanSHA256=sweep.sha(job/'plan.json'),
                    outputs={'summary.json':sweep.sha(a/'summary.json')}))
                state = sweep.campaign_report(out,plan)
                if item['branch']=='analytic':
                    self.assertFalse(state['complete'])
                    self.assertFalse((out/'completion.json').exists())
            self.assertTrue(state['complete'])
            self.assertTrue((out/'completion.json').exists())
            sweep.write(a/'summary.json',{'litSubpixels':2})
            self.assertFalse(sweep.campaign_report(out,plan)['complete'])
            self.assertFalse((out/'completion.json').exists())
            self.assertEqual(len(list(out.glob('invalidated-completion-*.json'))),1)

    def test_archived_dll_restored_only_to_private_copy(self):
        fixture_root = (sweep.WORK/'tmp').resolve()
        with tempfile.TemporaryDirectory(dir=fixture_root,prefix='psf-archive-unit-') as td:
            root = Path(td).resolve()
            self.assertTrue(root.is_relative_to(fixture_root))
            old,new,archive = root/'old',root/'new',root/'archive'
            for path in (old,new,archive):
                path.mkdir()
            payload = b'unit fixture, not an executable'
            digest = hashlib.sha256(payload).hexdigest()
            rec = dict(runtime=str(old),path=str(old/'fixture.dll'),sha256=digest,
                       member='blobs/'+digest,size=len(payload))
            sweep.write(archive/'manifest.json',dict(files=[rec]))
            with zipfile.ZipFile(archive/'unique-dlls.zip','w') as zipped:
                zipped.writestr(rec['member'],payload)
            sweep.write(archive/'integrity.json',dict(manifest_sha256=sweep.sha(archive/'manifest.json'),
                archive_sha256=sweep.sha(archive/'unique-dlls.zip')))
            sweep.write(old/'DLL_ARCHIVE.json',dict(archive_directory=str(archive),
                manifest_sha256=sweep.sha(archive/'manifest.json')))
            plan = sweep.archived_dll_plan(old,{'fixture.dll':digest},{})
            sweep.restore_private_dlls(new,plan)
            self.assertEqual((new/'fixture.dll').read_bytes(),payload)
            self.assertFalse((old/'fixture.dll').exists())
            with self.assertRaises(RuntimeError):
                sweep.restore_private_dlls(new,plan)
            with self.assertRaises(RuntimeError):
                sweep.archived_dll_plan(old,{'missing.exe':digest},{})


if __name__=='__main__':
    unittest.main(verbosity=2)
