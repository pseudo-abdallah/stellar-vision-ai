"""Validation-only integrity and saved-model reproduction checks."""
import numpy as np
from astrolearn import (load_data,generate_scene,re_evaluate,match_detections,
                        summarize,set_seed,ROOT)

def main():
    set_seed()
    d=load_data()
    assert d['images'].shape == (2000,128,128)
    assert d['centres'].shape == (2000,40,2)
    assert len(set(map(int,d['seeds']))) == 2000
    assert all(10 <= int(n) <=40 for n in d['counts'])
    # Reconstruct first training and validation fields from recorded generator seeds.
    # Do not inspect/evaluate held-out test image content at this checkpoint.
    for idx in (0,1399,1400,1699):
        img,coords,params,bg=generate_scene(d['seeds'][idx])
        assert np.array_equal(np.round(img*255).astype('uint8'),d['images'][idx])
        n=int(d['counts'][idx])
        assert np.allclose(coords,d['centres'][idx,:n])
        assert np.allclose(params,d['parameters'][idx,:n])
    # Hand-checkable one-to-one centre matching within 3 pixels.
    gt=np.array([[10.,10.],[20.,20.]],dtype='float32')
    pred=np.array([[11.,10.],[11.5,10.],[24.,20.]],dtype='float32')
    tp,fp,fn,_=match_detections(pred,gt)
    assert (tp,fp,fn)==(1,2,1)
    base,model=re_evaluate()
    print('PASS: shapes, seeds, generation, matching and saved model; test untouched')
    print('Baseline F1',round(base['f1'],6),'CNN F1',round(model['f1'],6))

if __name__=='__main__':main()
