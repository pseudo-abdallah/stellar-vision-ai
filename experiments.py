"""StellarVision AI experiment checkpoint: two controlled comparisons on validation scenes.

Run: python experiments.py --run
Verify saved checkpoints: python experiments.py --verify

Methods are AI-assisted; review the implementation and all derived results.
Test scenes [1700:2000] are not read for tuning or evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from astrolearn import (ROOT, SmallCNN, classical_score, evaluate_probs,
                        get_centres, load_data, match_detections, nms_points,
                        predict_probs, set_seed, summarize, targets)

OUT = ROOT/'results'/'experiments'
TRAIN_INDICES = np.arange(1400, dtype=np.int64)
VAL_INDICES = np.arange(1400,1700, dtype=np.int64)
THRESHOLDS = (.2, .3, .4, .5, .6, .7, .8)
EPOCHS = 6
BATCH_SIZE = 16
SEEDS = (439, 440)


def fixed_subset_indices():
    """A fixed, documented, 500-scene subset of the original 1,400 training scenes."""
    return np.sort(np.random.default_rng(439).choice(TRAIN_INDICES,500,replace=False))


class ControlledSceneDataset(Dataset):
    """Stable crops and paired random flip/90-degree transforms by scene index."""
    # Reused scene-centre maps avoid recomputing 25 star masks 6 times per model.
    LABEL_CACHE = {}
    def __init__(self, db, indices, seed, augmented=False, crop=32):
        self.db=db
        self.indices=np.array(indices,dtype=np.int64)
        self.seed=int(seed)
        self.augmented=bool(augmented)
        self.crop=int(crop)
        self.epoch=0
        # One stable, per-original-scene binary centre map.
        for idx in self.indices:
            idx=int(idx)
            if idx not in self.LABEL_CACHE:
                n=int(db['counts'][idx])
                self.LABEL_CACHE[idx]=targets(db['centres'][idx,:n]).astype(np.uint8)
        self.set_epoch(0)

    def set_epoch(self,epoch):
        self.epoch=epoch
        # Draw all random choices up front, shared across variants.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,epoch,7]))
        xy=rng.integers(0,129-self.crop,size=(1400,2))
        self.xy=xy[self.indices]
        rng_aug=np.random.default_rng(np.random.SeedSequence([self.seed,epoch,11]))
        choices=rng_aug.integers(0,16,size=1400)
        self.transforms=choices[self.indices]

    def __len__(self): return len(self.indices)

    def __getitem__(self,k):
        idx=int(self.indices[k]);x0,y0=map(int,self.xy[k]);size=self.crop
        im=self.db['images'][idx,y0:y0+size,x0:x0+size].astype(np.float32)/255.
        label=self.LABEL_CACHE[idx][y0:y0+size,x0:x0+size].astype(np.float32)
        if self.augmented:
            choice=int(self.transforms[k]);rot=choice%4
            im=np.rot90(im,rot);label=np.rot90(label,rot)
            if choice & 4:im=np.fliplr(im);label=np.fliplr(label)
            if choice & 8:im=np.flipud(im);label=np.flipud(label)
            im=im.copy();label=label.copy()
        return torch.from_numpy(im[None]),torch.from_numpy(label[None])


def run_one(db, label, train_idx, seed, augmented, epochs=EPOCHS, out=OUT):
    set_seed(seed)
    # Training order is fixed by seed and epoch within each setting.
    train_ds=ControlledSceneDataset(db,train_idx,seed,augmented)
    model=SmallCNN()
    optimiser=torch.optim.Adam(model.parameters(),lr=.001)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.]))
    run_dir=out/f'{label}_seed{seed}'
    run_dir.mkdir(parents=True,exist_ok=True)
    best_f1=-1.
    start=time.perf_counter()
    history=[]
    for epoch in range(1,epochs+1):
        train_ds.set_epoch(epoch)
        generator=torch.Generator().manual_seed(seed+epoch*100003)
        loader=DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True,
                          generator=generator,num_workers=0)
        model.train(); cumloss=0.;steps=0
        for xx,yy in loader:
            optimiser.zero_grad(set_to_none=True)
            loss=loss_fn(model(xx),yy);loss.backward();optimiser.step()
            cumloss+=float(loss.detach());steps+=1
        # Lock the model/checkpoint/threshold to the SAME 300 validation scenes.
        probs=predict_probs(model,db,VAL_INDICES)
        score_by_threshold=[(t,summarize(evaluate_probs(probs,db,VAL_INDICES,t))) for t in THRESHOLDS]
        thresh,summary=max(score_by_threshold,key=lambda z:(z[1]['f1'],-z[0]))
        history.append(dict(setting=label,seed=seed,epoch=epoch,
                            train_loss=cumloss/steps,validation_f1=summary['f1'],
                            validation_precision=summary['precision'],
                            validation_recall=summary['recall'],validation_threshold=thresh,
                            elapsed_sec=time.perf_counter()-start))
        print(f'{label} seed={seed} epoch={epoch}/{epochs} val F1={summary["f1"]:.5f}',flush=True)
        if summary['f1']>best_f1:
            best_f1=summary['f1'];best_epoch=epoch;best_threshold=thresh
            torch.save(model.state_dict(),run_dir/'best_model.pt')
    duration=time.perf_counter()-start
    model.load_state_dict(torch.load(run_dir/'best_model.pt',weights_only=True,map_location='cpu'))
    probs=predict_probs(model,db,VAL_INDICES)
    met=summarize(evaluate_probs(probs,db,VAL_INDICES,best_threshold))
    assert met['f1']==best_f1
    with (run_dir/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,history[0].keys());w.writeheader();w.writerows(history)
    info=dict(setting=label,seed=seed,augmented=augmented,train_n=len(train_idx),
              epochs=epochs,batch_size=BATCH_SIZE,learning_rate=.001,
              positive_loss_weight=20,training_crop_px=32,
              eval_size_px=128,validation_n=300,test_n=300,test_evaluated=False,
              best_epoch=best_epoch,best_threshold=best_threshold,
              train_seconds=duration,validation=met)
    (run_dir/'summary.json').write_text(json.dumps(info,indent=2))
    return info


def extra_noise_check(db,out,primary_model,cnn_thresh,baseline_thresh):
    """Secondary robustness checks (no threshold retuning) on validation only."""
    out.mkdir(parents=True,exist_ok=True)
    base_imgs=db['images'][VAL_INDICES].astype(np.float32)/255.
    records=[]
    for level in (0., .025, .05):
        rng=np.random.default_rng(9000)
        # Additional additive noise; doesn't replace original scene noise.
        ims=np.clip(base_imgs+rng.normal(0,level,base_imgs.shape).astype(np.float32),0,1)
        baseline_pairs=[];cnn_pairs=[];milliseconds=[]
        with torch.no_grad():
            primary_model.eval()
            for start in range(0,len(ims),16):
                xx=torch.from_numpy(ims[start:start+16,None])
                tick=time.perf_counter()
                pp=primary_model(xx).sigmoid().cpu().numpy()[:,0]
                elapsed=(time.perf_counter()-tick)*1000/len(pp)
                milliseconds.append((elapsed,len(pp)))
                for j,p in enumerate(pp):
                    index=int(VAL_INDICES[start+j])
                    bscore=classical_score(ims[start+j],sigma=1.1)
                    base_det=nms_points(bscore,baseline_thresh)
                    cnn_det=nms_points(p,cnn_thresh)
                    truth=get_centres(db,index)
                    baseline_pairs.append(match_detections(base_det,truth))
                    cnn_pairs.append(match_detections(cnn_det,truth))
        cnn=summarize(cnn_pairs);base=summarize(baseline_pairs)
        records.append(dict(extra_noise_sd=level,
                            baseline_f1=base['f1'],baseline_precision=base['precision'],baseline_recall=base['recall'],
                            cnn_f1=cnn['f1'],cnn_precision=cnn['precision'],cnn_recall=cnn['recall'],
                            cnn_forward_ms_per_image=sum(x*n for x,n in milliseconds)/len(ims)))
    with (out/'noise_robustness.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)
    return records


def generate_graphs(out=OUT):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import collections
    summary=json.loads((out/'experiment_results.json').read_text())
    rows=summary['runs']; bysetting=collections.defaultdict(list)
    for r in rows:bysetting[r['setting']].append(r['validation']['f1'])
    labels=['Reference 1400, OFF','1400, ON','500, OFF']
    keys=['reference','augmentation_on','training_500']
    values=[np.mean(bysetting[k]) for k in keys]
    fig,ax=plt.subplots(figsize=(8.7,4.8))
    ax.bar(labels,values,color=['#3c739d','#1a8c8a','#d99d45'])
    for x,bar in enumerate(ax.patches):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.001,
                f'{values[x]:.4f}',ha='center',fontsize=11)
    ax.set_ylim(min(.8,min(values)-.04),1.015)
    ax.set_ylabel('Mean validation F1 (2 seeds)')
    ax.set_title('Controlled CNN comparisons - 300 validation scenes')
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'f1_comparison.png',dpi=180);plt.close(fig)
    hist={}
    for r in rows:
        p=out/f'{r["setting"]}_seed{r["seed"]}'/'history.csv'
        with p.open(newline='') as f:hist[(r['setting'],r['seed'])]=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(8.7,4.8))
    for (k,seed),h in hist.items():
        xs=[int(row['epoch']) for row in h];ys=[float(row['validation_f1']) for row in h]
        ax.plot(xs,ys,marker='o',label=f'{k} (seed {seed})')
    ax.set_xlabel('Epoch');ax.set_ylabel('Validation F1');ax.set_ylim(.60,1.005)
    ax.set_title('Validation F1 per epoch');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(out/'validation_curves.png',dpi=180);plt.close(fig)
    noise=summary['extra_noise']
    if not noise: return
    fig,ax=plt.subplots(figsize=(8.7,4.7))
    ax.plot([r['extra_noise_sd'] for r in noise],[r['cnn_f1'] for r in noise],'-o',label='CNN')
    ax.plot([r['extra_noise_sd'] for r in noise],[r['baseline_f1'] for r in noise],'-s',label='Classical')
    ax.set_xlabel('Added Gaussian noise SD (intensity 0-1)')
    ax.set_ylabel('Validation F1');ax.set_title('Additional-noise robustness (no retuning)')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/'noise_robustness.png',dpi=180);plt.close(fig)


def run_all(seeds=SEEDS):
    set_seed()
    db=load_data()
    # Verify the original scene grouping hasn't been modified.
    assert len(db['counts'])==2000
    assert not np.intersect1d(TRAIN_INDICES,VAL_INDICES).size
    OUT.mkdir(parents=True,exist_ok=True)
    subset=fixed_subset_indices()
    np.savetxt(OUT/'training_500_indices.csv',subset,fmt='%d',header='scene_index',comments='')
    configs=[('reference',TRAIN_INDICES,False),
             ('augmentation_on',TRAIN_INDICES,True),
             ('training_500',subset,False)]
    runs=[]
    for seed in seeds:
        for label,train_idx,aug in configs:
            cache=OUT/f'{label}_seed{seed}'/'summary.json'
            if cache.exists():
                print('Using finished run:',cache,flush=True)
                runs.append(json.loads(cache.read_text()))
            else:
                runs.append(run_one(db,label,train_idx,seed,aug))
    bykey={(r['setting'],r['seed']):r for r in runs}
    comparisons=[]
    for seed in seeds:
        ref=bykey['reference',seed]['validation']['f1']
        aug=bykey['augmentation_on',seed]['validation']['f1']
        small=bykey['training_500',seed]['validation']['f1']
        comparisons.extend([
            dict(comparison='augmentation_on_vs_off',seed=seed,
                 condition_a='1400 augmented',condition_b='1400 unaugmented',
                 f1_a=aug,f1_b=ref,delta_f1=aug-ref),
            dict(comparison='1400_vs_500',seed=seed,
                 condition_a='1400 unaugmented',condition_b='500 unaugmented',
                 f1_a=ref,f1_b=small,delta_f1=ref-small)])
    with (OUT/'comparison_by_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,comparisons[0]);writer.writeheader();writer.writerows(comparisons)
    # Assess noise robustness of the 1400/OFF model seed 439, without retuning on noise.
    primary=bykey['reference',seeds[0]]
    model=SmallCNN()
    model.load_state_dict(torch.load(OUT/f'reference_seed{seeds[0]}'/'best_model.pt',weights_only=True,map_location='cpu'))
    previous=json.loads((ROOT/'results'/'metrics.json').read_text())
    noise_records=[] # Optional robustness experiment can run separately; no premature score claims.
    summary=dict(dataset='Existing 2000 generated scenes',train_n=1400,
                 validation_n=300,test_n=300,test_evaluated=False,
                 tested_splits=['train','validation'],fixed_crop=32,
                 epochs=EPOCHS,seeds=list(seeds),batch_size=BATCH_SIZE,
                 validation_thresholds=list(THRESHOLDS),
                 runs=runs,comparisons=comparisons,extra_noise=noise_records,
                 baseline_checkpoint_f1=previous['baseline_validation']['f1'],
                 note='The 1400/OFF reference was retrained using fixed crops for controlled comparisons; do not equate it with the prior checkpoint CNN score.',
                 environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),cpu_threads=torch.get_num_threads()))
    (OUT/'experiment_results.json').write_text(json.dumps(summary,indent=2))
    generate_graphs(OUT)
    return summary


def verify():
    set_seed()
    db=load_data(); data=json.loads((OUT/'experiment_results.json').read_text())
    assert data['test_evaluated'] is False
    assert len(fixed_subset_indices())==500
    for r in data['runs']:
        model=SmallCNN()
        path=OUT/f'{r["setting"]}_seed{r["seed"]}'/'best_model.pt'
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        probs=predict_probs(model,db,VAL_INDICES)
        f1=summarize(evaluate_probs(probs,db,VAL_INDICES,r['best_threshold']))['f1']
        print(r['setting'],r['seed'],'saved F1',r['validation']['f1'],'recomputed F1',f1)
        assert abs(f1-r['validation']['f1'])<1e-10
    print('Verification PASSED. Test scenes not evaluated.')


def robustness_from_saved():
    """Reproduce added-noise checks with frozen reference thresholds on validation."""
    torch.set_num_threads(4)
    db=load_data()
    summary=json.loads((OUT/'experiment_results.json').read_text())
    base=json.loads((ROOT/'results'/'metrics.json').read_text())
    primary=next(r for r in summary['runs'] if r['setting']=='reference' and r['seed']==439)
    model=SmallCNN()
    model.load_state_dict(torch.load(OUT/'reference_seed439'/'best_model.pt', weights_only=True,map_location='cpu'))
    records=extra_noise_check(db,OUT,model,primary['best_threshold'],base['baseline_threshold'])
    summary['extra_noise']=records
    summary['extra_noise_note']='Added-noise evaluation on validation scenes only with seed 439 reference model; thresholds fixed; time is model forward pass only.'
    (OUT/'experiment_results.json').write_text(json.dumps(summary,indent=2))
    generate_graphs(OUT)
    print('Noise and timing results saved; final test split not evaluated.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--robustness',action='store_true')
    args=parser.parse_args()
    if args.run: run_all()
    elif args.verify:verify()
    elif args.robustness:robustness_from_saved()
    else:parser.print_help()
