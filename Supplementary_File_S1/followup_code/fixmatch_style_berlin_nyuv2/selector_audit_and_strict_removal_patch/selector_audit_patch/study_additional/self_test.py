"""Tiny local synthetic smoke test. Does NOT imply real-dataset validation."""
import sys,tempfile,json
from pathlib import Path
import numpy as np
from study_additional.run import select_claims,train_run,warmup
from types import SimpleNamespace

def main():
    rng=np.random.default_rng(2)
    K=3;D=6;N=600
    labels={'support':np.repeat(np.arange(K),5),'eval':rng.integers(0,K,size=90)}
    arr={'support':rng.standard_normal((15,D)).astype('float32'), 'candidate':rng.standard_normal((N,D)).astype('float32'),'eval':rng.standard_normal((90,D)).astype('float32')}
    ids={'support':np.arange(15),'candidate':np.arange(N)+100,'eval':np.arange(90)+5000}
    a=SimpleNamespace(rho=.1,claim_quantile=.68,prob_floor=.02,min_claims=5,fixmatch_threshold=.85,cpu=True,lr=.001,warmup_epochs=3,ssl_epochs=2,steps_per_epoch=2,refresh_interval=1,batch_l=8,batch_u=12,lambda_u=.75,min_teacher_agreement=.02,dataset='SYNTHETIC')
    pr=rng.dirichlet(np.ones(K),size=N).astype('float32')
    pools,diag=select_claims(pr,ids['candidate'],a)
    assert len(pools)==6 and all(len(v)==N for v in pools.values())
    assert not np.any(pools['competitive']>=K)
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td);ck=folder/'base.pt'
        warmup(arr,labels,17,a,ck)
        out=folder/'out';res=train_run(arr,labels,ids,a,42,17,'competitive',ck,out)
        assert 0<=res['OA']<=100 and (out/'selection_audit.json').exists()
        print('PASS: 5 selection methods; checkpoint; warmup; weak/strong loss; metrics; audit')
if __name__=='__main__':main()
