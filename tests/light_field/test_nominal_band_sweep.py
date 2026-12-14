"""CPU-only tests: no Falcor import, GPU, renders or persistent benchmark artifacts."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import nominal_band_sweep as s


class SweepTests(unittest.TestCase):
    def test_grid_and_units(self):
        bands=s.grid()
        self.assertEqual(len(bands),252)
        self.assertEqual(len({b.id for b in bands}),252)
        self.assertEqual({b.variant for b in bands},{'m0-small','m0-stream','m4-stream'})
        self.assertEqual(np.float32(1/3)*np.float32(3),1)
        self.assertEqual(len(s.HOLDOUT),8)
        self.assertFalse(set(s.SEEDS)&set(s.HOLDOUT))
        for args in [(17,1,1),(1,21,1),(1,1,float('nan')),(1,1,-1),(1.5,1,1),(1,1,1,2)]:
            with self.assertRaises(ValueError):s.Band(*args)

    def test_metrics_match_direct_formula(self):
        rng=np.random.default_rng(43)
        ref=rng.random((23,17,3),dtype=np.float64)
        img=rng.random((23,17,4),dtype=np.float32)
        delta=img[...,:3].astype('f8')-ref; rel=delta/(ref+.01*ref.mean())
        expected=[np.sqrt(np.mean(delta*delta)),np.sqrt(np.mean(rel*rel)),np.mean(abs(rel))]
        for block in (1,7,128):
            actual=s.score(img,ref,block)
            np.testing.assert_allclose([actual[k] for k in s.METRICS],expected,rtol=1e-14)
        self.assertEqual(s.score(img,ref,1)['rgbSHA256'],s.score(img,ref,128)['rgbSHA256'])
        img[...,3]=np.nan  # Alpha is not a physical-channel estimate.
        self.assertEqual(s.score(img,ref)['rgbSHA256'],s.score(img[...,:3],ref)['rgbSHA256'])
        img[0,0,0]=np.nan
        with self.assertRaises(ValueError):s.score(img,ref)

    def test_database_resume_and_provenance(self):
        with tempfile.TemporaryDirectory(prefix='nominal-sweep-test-',dir=Path(__file__).parent) as d:
            path=Path(d)/'results.sqlite';db=s.Store(path,'manifest-a')
            row=dict(phase='screen-quality',seed=3,metrics={'RMSE':1.2})
            db.put('a',row);db.put('a',row)
            with self.assertRaises(ValueError):db.put('a',dict(row,seed=4))
            db.close();db=s.Store(path,'manifest-a')
            self.assertEqual(db.get('a'),row);self.assertIsNone(db.get('b'))
            # Simulate a worker dying before transaction commit.
            db.db.execute('INSERT INTO results VALUES (?,?)',('partial','{}'));db.close()
            db=s.Store(path,'manifest-a');self.assertIsNone(db.get('partial'));db.close()
            with self.assertRaises(ValueError):s.Store(path,'manifest-b')

    def test_jobs_and_retention(self):
        with tempfile.TemporaryDirectory(prefix='nominal-sweep-test-',dir=Path(__file__).parent) as d:
            p=Path(d)
            s.write(p/'plan.json',dict(bands=[s.asdict(b) for b in s.grid()],screenSeeds=s.SEEDS,
                holdoutSeeds=s.HOLDOUT,screenTiming=dict(warmup=8,trials=8,repetitions=1),
                confirmTiming=dict(warmup=24,trials=16,repetitions=3)))
            jobs=s.jobs_for(p,'screen');self.assertEqual(len(jobs),756)
            self.assertEqual(len({j['id'] for j in jobs}),len(jobs))
            finalists=[b.id for b in s.grid()[:10]]
            self.assertEqual(len(s.jobs_for(p,'confirm',finalists)),110)
            self.assertEqual(len(s.jobs_for(p,'capture',finalists)),20)
            with self.assertRaises(ValueError):s.jobs_for(p,'capture',[b.id for b in s.grid()[:11]])
            with self.assertRaises(ValueError):s.jobs_for(p,'confirm',['nonexistent'])
            self.assertEqual(len(s.jobs_for(p,'validate')),7)

    def test_population_histogram_against_literal_oracle(self):
        rng=np.random.default_rng(47);views=rng.integers(0,66,(9,27),dtype=np.uint8)
        vr=(0,1,4,16);yr=(0,1,4);rs=(1/3,2/3,1,4)
        for target in (0,13,121,242):
            y,n=divmod(target,27)
            for h in (-128.,-1/3,0.,1/3,128.):
                g=np.array([np.nextafter(np.float32(n),np.float32(np.inf)),y,0,h/3],dtype='f4')
                actual=s.population_cube(views,target,g,vr,yr,rs)
                for i,v in enumerate(vr):
                    for j,ry in enumerate(yr):
                        for k,r in enumerate(rs):
                            expected=0
                            for row in range(max(0,y-ry),min(9,y+ry+1)):
                                for col in range(27):
                                    dv=int(views[row,col])-int(views[y,n])
                                    residual=np.float32(np.float32(np.float32(col)-g[0])-np.float32(np.float32(3)*g[3]*np.float32(dv)))
                                    expected+=int(row*27+col!=target and abs(dv)<=v and abs(residual)<=np.float32(3)*np.float32(r))
                            self.assertEqual(actual[i,j,k],expected)


if __name__=='__main__':unittest.main()
