"""Synthetic-star baseline checkpoint for CpE439 StellarVision AI.

Only validation scenes are used for checkpoint/model/threshold choices.
The 300 test scenes are generated but NEVER evaluated by this code.
AI-assisted implementation: the team should review and attribute it as required.
"""
import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial.distance import cdist
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'simulated_star_fields.npz'
SEED = 439
H = W = 128
SPLITS = [('train', 1400), ('validation', 300), ('test', 300)]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def generate_scene(seed):
    """Gaussian star profiles with specified background and noise range."""
    rng = np.random.default_rng(int(seed))
    count = int(rng.integers(10, 41))
    centres = []
    for _ in range(count):
        for _attempt in range(1000):
            x, y = rng.uniform(5, 122, 2)
            if all((x-cx)**2+(y-cy)**2 >= 6.0**2 for cx, cy in centres):
                centres.append((x,y))
                break
        else:
            raise RuntimeError('Could not place a non-overlapping star')
    bg = float(rng.uniform(.02, .10))
    sd = float(rng.uniform(.01, .05))
    image = np.full((H,W), bg, dtype=np.float32)
    params = []
    for x, y in centres:
        amp = float(rng.uniform(.2, .8))
        sig = float(rng.uniform(1., 2.))
        params.append((amp,sig))
        r = int(np.ceil(4*sig))
        xmin, xmax = max(0,int(x)-r), min(W,int(x)+r+2)
        ymin, ymax = max(0,int(y)-r), min(H,int(y)+r+2)
        gx = np.arange(xmin,xmax,dtype=np.float32)
        gy = np.arange(ymin,ymax,dtype=np.float32)
        image[ymin:ymax,xmin:xmax] += amp*np.exp(-((gx[None,:]-x)**2+(gy[:,None]-y)**2)/(2*sig*sig))
    image = np.clip(image+rng.normal(0,sd,(H,W)).astype(np.float32), 0,1)
    return image, np.asarray(centres,dtype=np.float32), np.asarray(params,dtype=np.float32), (bg,sd)


def generate_data(out=DATA_PATH):
    out = Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    # Disjoint, reproducible scene seeds; grouping unit: original star layout.
    scene_seeds = np.random.default_rng(SEED).choice(2**31-1, 2000, replace=False)
    images = np.empty((2000,H,W),dtype=np.uint8)
    centres = np.full((2000,40,2),-1,dtype=np.float32)
    parameters = np.zeros((2000,40,2),dtype=np.float32)
    backgrounds = np.zeros((2000,2),dtype=np.float32)
    counts = np.zeros(2000,dtype=np.int16)
    for i, scene_seed in enumerate(scene_seeds):
        img, pos, par, bg = generate_scene(scene_seed)
        images[i] = np.round(img*255).astype(np.uint8) # compact, lossless at stored precision
        counts[i] = len(pos)
        centres[i,:len(pos)] = pos
        parameters[i,:len(pos)] = par
        backgrounds[i] = bg
    np.savez_compressed(out, images=images, centres=centres,
                        parameters=parameters, backgrounds=backgrounds,
                        counts=counts, seeds=scene_seeds)
    with (out.parent/'split_manifest.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['scene_id','seed','split','star_count'])
        for i in range(2000):
            w.writerow([f'scene_{i:04d}',int(scene_seeds[i]), split_of(i),int(counts[i])])
    return out


def split_of(i):
    return 'train' if i<1400 else 'validation' if i<1700 else 'test'


def load_data():
    if not DATA_PATH.exists():
        print('Generating deterministic synthetic star fields...')
        generate_data()
    # Eagerly load compressed arrays once; repeated npz indexing is very slow.
    with np.load(DATA_PATH) as z:
        return {key:z[key] for key in z.files}


def targets(centres):
    """Radius-2 binary centre heatmap for BCE training."""
    img=np.zeros((H,W),np.float32)
    for x,y in centres:
        xi,yi = int(round(x)),int(round(y))
        for oy in range(-2,3):
            for ox in range(-2,3):
                if ox*ox+oy*oy<=4 and 0<=xi+ox<W and 0<=yi+oy<H:
                    img[yi+oy,xi+ox]=1
    return img


class SceneDataset(Dataset):
    def __init__(self,db,indices,crop_size=None):
        self.db=db
        self.indices=np.asarray(indices)
        self.crop_size=crop_size
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        idx=int(self.indices[i]); n=int(self.db['counts'][idx])
        im=np.asarray(self.db['images'][idx],dtype=np.float32)/255.
        c=self.db['centres'][idx,:n]
        label=targets(c)
        # Random crops from every training scene speed up this CPU-only pilot.
        # Fully convolutional CNN still evaluates complete 128 x 128 fields.
        if self.crop_size is not None:
            size=self.crop_size
            x0=int(np.random.randint(0,W-size+1));y0=int(np.random.randint(0,H-size+1))
            im=im[y0:y0+size,x0:x0+size].copy()
            label=label[y0:y0+size,x0:x0+size].copy()
        return torch.from_numpy(im[None]),torch.from_numpy(label[None])


class SmallCNN(nn.Module):
    """Three 3x3 convolutions with 16/32/16 channels + a 1x1 centre-map head."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),
                               nn.Conv2d(16,32,3,padding=1),nn.ReLU(),
                               nn.Conv2d(32,16,3,padding=1),nn.ReLU(),
                               nn.Conv2d(16,1,1))
    def forward(self,x): return self.net(x)


def nms_points(score,threshold,radius=3):
    """Local-max candidates and greedy centre spacing, in descending confidence."""
    maxima=(score==maximum_filter(score,size=2*radius+1,mode='nearest')) & (score>=threshold)
    # ignore edges, which contain no generated sources
    maxima[:3,:]=False; maxima[-3:,:]=False
    maxima[:,:3]=False; maxima[:,-3:]=False
    ys,xs=np.nonzero(maxima)
    order=np.argsort(-score[ys,xs],kind='stable')
    points=[]
    for j in order:
        x,y=float(xs[j]),float(ys[j])
        if all((x-a)**2+(y-b)**2>=radius**2 for a,b in points):
            points.append((x,y))
    return np.asarray(points,dtype=np.float32).reshape(-1,2)


def classical_score(im,sigma=1.0):
    smooth=gaussian_filter(im,sigma)
    # Robust background estimated per image; stars should not dominate the median.
    bg=float(np.median(im))
    resid=im-gaussian_filter(im,4)
    med=float(np.median(resid))
    sd=1.4826*float(np.median(np.abs(resid-med)))
    # Smoothing shrinks independent Gaussian noise's variance (2-D Gaussian kernel).
    noise_smoothed=sd/np.sqrt(4*np.pi*sigma*sigma)
    return (smooth-bg)/max(noise_smoothed,1e-5)


def match_detections(pred,true,tolerance=3.0):
    """One-to-one nearest-first matching; works with empty predictions."""
    if len(pred)==0: return 0,0,len(true),[]
    if len(true)==0: return 0,len(pred),0,[]
    d=cdist(pred,true)
    order=np.argsort(d,axis=None)
    used_p=set();used_t=set(); distances=[]
    for flat in order:
        p,t=np.unravel_index(flat,d.shape)
        if d[p,t]>tolerance: break
        if p not in used_p and t not in used_t:
            used_p.add(p);used_t.add(t);distances.append(float(d[p,t]))
    tp=len(distances)
    return tp,len(pred)-tp,len(true)-tp,distances


def summarize(pairs):
    tp=sum(z[0] for z in pairs);fp=sum(z[1] for z in pairs);fn=sum(z[2] for z in pairs)
    return dict(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),tp=tp,fp=fp,fn=fn,
                mean_centre_error_px=float(np.mean([d for z in pairs for d in z[3]])) if tp else None,
                n_images=len(pairs))


def get_centres(db,i):
    return db['centres'][i,:int(db['counts'][i])]


def classical_search(db,indices,out_dir):
    # Fit the classical threshold ONLY using validation images.
    scores=[classical_score(db['images'][i].astype(np.float32)/255.,sigma=1.1) for i in indices]
    settings=[]
    for t in (3.0,4.0,5.0,6.0,7.0,8.0):
        pairs=[match_detections(nms_points(sc,t),get_centres(db,i)) for sc,i in zip(scores,indices)]
        settings.append((t,summarize(pairs)))
    best=max(settings,key=lambda item: (item[1]['f1'],-item[0]))
    with (out_dir/'baseline_threshold_search.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['noise_threshold','precision','recall','f1','tp','fp','fn'])
        for t,met in settings:
            w.writerow([t,met['precision'],met['recall'],met['f1'],met['tp'],met['fp'],met['fn']])
    return best[0],best[1],scores


@torch.no_grad()
def predict_probs(model,db,indices,batch_size=16):
    model.eval()
    arr=np.asarray(db['images'][indices],dtype=np.float32)/255.
    out=[]
    for j in range(0,len(indices),batch_size):
        inp=torch.from_numpy(arr[j:j+batch_size,None])
        out.append(model(inp).sigmoid().cpu().numpy()[:,0])
    return np.concatenate(out)


def evaluate_probs(probs,db,indices,threshold):
    return [match_detections(nms_points(p,threshold),get_centres(db,i)) for p,i in zip(probs,indices)]


def train_and_evaluate(db,out_dir,epochs=5):
    set_seed()
    train_ds=SceneDataset(db,list(range(1400)),crop_size=32)
    train_loader=DataLoader(train_ds,batch_size=16,shuffle=True,num_workers=0)
    model=SmallCNN()
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.]))
    validation_indices=np.arange(1400,1700)
    history=[];best_f1=-1;best_threshold=None;best_epoch=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total=0;steps=0
        for x,y in train_loader:
            opt.zero_grad(set_to_none=True)
            loss=criterion(model(x),y)
            loss.backward(); opt.step()
            total+=float(loss.detach());steps+=1
        probs=predict_probs(model,db,validation_indices)
        options=[]
        for threshold in (.2,.3,.4,.5,.6,.7,.8):
            m=summarize(evaluate_probs(probs,db,validation_indices,threshold))
            options.append((threshold,m))
        t,met=max(options,key=lambda x:(x[1]['f1'],-x[0]))
        row=dict(epoch=epoch,train_bce=total/steps,validation_f1=met['f1'],
                 validation_precision=met['precision'],validation_recall=met['recall'],
                 validation_threshold=t,elapsed_s=time.perf_counter()-start)
        history.append(row)
        print(f"epoch {epoch}/{epochs} train BCE {row['train_bce']:.4f}, val F1 {met['f1']:.4f}, threshold {t}",flush=True)
        if met['f1']>best_f1:
            best_f1=met['f1'];best_threshold=t;best_epoch=epoch
            torch.save(model.state_dict(),out_dir/'best_model.pt')
    wall=time.perf_counter()-start
    with (out_dir/'history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys());w.writeheader();w.writerows(history)
    model.load_state_dict(torch.load(out_dir/'best_model.pt',map_location='cpu',weights_only=True))
    val_probs=predict_probs(model,db,validation_indices)
    val_pairs=evaluate_probs(val_probs,db,validation_indices,best_threshold)
    return model,val_probs,val_pairs,best_threshold,best_epoch,wall


def full_run(out_dir=ROOT/'results',epochs=6):
    set_seed()
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    db=load_data()
    st=time.perf_counter()
    indices=np.arange(1400,1700)
    threshold,baseline_val,sc=classical_search(db,indices,out_dir)
    baseline_seconds=time.perf_counter()-st
    print('Baseline validation:',baseline_val,'chosen threshold',threshold,flush=True)
    model,probs,nn_pairs,neural_thresh,best_ep,train_seconds=train_and_evaluate(db,out_dir,epochs)
    neural_val=summarize(nn_pairs)
    with torch.no_grad():
        x=torch.from_numpy(db['images'][1400:1401].astype(np.float32)/255.)[:,None]
        for _ in range(8):model(x)
        trials=[]
        for _ in range(35):
            t0=time.perf_counter();model(x);trials.append(1000*(time.perf_counter()-t0))
    metrics=dict(baseline_validation=baseline_val,cnn_validation=neural_val,
                 validation_f1_difference=neural_val['f1']-baseline_val['f1'],
                 baseline_threshold=threshold,cnn_threshold=neural_thresh,
                 best_epoch=best_ep,train_seconds=train_seconds,
                 baseline_search_seconds=baseline_seconds,
                 inference_median_ms=float(np.median(trials)),
                 inference_p95_ms=float(np.percentile(trials,95)),
                 model_parameters=sum(p.numel() for p in model.parameters()),
                 train_images=1400,validation_images=300,test_images=300,
                 test_evaluated=False,independent_training_seeds=1,seed=SEED,training_crop_size=32)
    (out_dir/'metrics.json').write_text(json.dumps(metrics,indent=2))
    (out_dir/'run_metadata.json').write_text(json.dumps(dict(python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        processor=platform.processor(),cpu_threads=torch.get_num_threads(),
        run_type='validation-only initial small CNN',dataset='generated from fixed seeds'),indent=2))
    per=[]
    for k,i in enumerate(indices):
        base=match_detections(nms_points(sc[k],threshold),get_centres(db,i))
        neural=nn_pairs[k]
        base_f1=2*base[0]/max(1,2*base[0]+base[1]+base[2])
        nn_f1=2*neural[0]/max(1,2*neural[0]+neural[1]+neural[2])
        row=dict(scene_id=f'scene_{i:04d}',scene_index=int(i),n_stars=int(db['counts'][i]),
                 baseline_tp=base[0],baseline_fp=base[1],baseline_fn=base[2],baseline_f1=base_f1,
                 cnn_tp=neural[0],cnn_fp=neural[1],cnn_fn=neural[2],cnn_f1=nn_f1,
                 f1_improvement=nn_f1-base_f1,
                 mean_star_amplitude=float(np.mean(db['parameters'][i,:int(db['counts'][i]),0])),
                 scene_noise_sd=float(db['backgrounds'][i,1]))
        per.append(row)
    with (out_dir/'validation_per_image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=per[0].keys());w.writeheader();w.writerows(per)
    np.savez_compressed(out_dir/'validation_predictions.npz',scene_indices=indices,
                        cnn_probability=probs.astype(np.float16))
    print('Final validation:',neural_val, 'training s:',train_seconds,flush=True)
    return metrics


def re_evaluate():
    set_seed()
    db=load_data()
    cfg=json.loads((ROOT/'results'/'metrics.json').read_text())
    model=SmallCNN()
    model.load_state_dict(torch.load(ROOT/'results'/'best_model.pt',map_location='cpu',weights_only=True))
    validx=np.arange(1400,1700)
    probs=predict_probs(model,db,validx)
    nn=summarize(evaluate_probs(probs,db,validx,cfg['cnn_threshold']))
    scores=[classical_score(db['images'][i].astype(np.float32)/255.,sigma=1.1) for i in validx]
    base=summarize([match_detections(nms_points(sc,cfg['baseline_threshold']),get_centres(db,i)) for sc,i in zip(scores,validx)])
    print('Saved model CNN validation F1:',nn['f1'])
    print('Classical baseline validation F1:',base['f1'])
    assert abs(nn['f1']-cfg['cnn_validation']['f1'])<1e-10
    assert abs(base['f1']-cfg['baseline_validation']['f1'])<1e-10
    return base,nn


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generate',action='store_true')
    p.add_argument('--train',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--epochs',type=int,default=6)
    args=p.parse_args()
    if args.generate: generate_data();print('Generated',DATA_PATH)
    if args.train: full_run(epochs=args.epochs)
    if args.verify: re_evaluate()
    if not (args.generate or args.train or args.verify):p.print_help()
