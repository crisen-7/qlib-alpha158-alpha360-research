"""Verify disjoint parallel feature writes exactly reproduce the serial reference."""
import json,numpy as np
import build_features
from common import ROOT,write,sha

if __name__=='__main__':
    build_features.DATA=ROOT/'tests/data';build_features.CACHE=ROOT/'tests/parallel_cache'
    build_features.main()
    reference=np.load(ROOT/'tests/cache/alpha158.npy')
    actual=np.load(ROOT/'tests/parallel_cache/alpha158.npy')
    np.testing.assert_allclose(actual,reference,rtol=0,atol=0,equal_nan=True)
    p=ROOT/'tests/validation.json';result=json.loads(p.read_text())
    result['parallel_features_exact']=True;result['builder_sha256']=sha(ROOT/'build_features.py');write(p,result)
    print('PARALLEL FEATURES EXACTLY MATCH SERIAL REFERENCE')
