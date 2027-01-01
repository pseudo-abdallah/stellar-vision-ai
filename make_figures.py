"""Generate visual examples only from validation images (never test)."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astrolearn import ROOT,load_data,SmallCNN,predict_probs,classical_score,nms_points,get_centres,set_seed
import torch
O=ROOT/'results'

def draw():
    set_seed()
    db=load_data()
    met=json.loads((O/'metrics.json').read_text())
    hist=list(csv.DictReader((O/'history.csv').open()))
    e=np.array([int(r['epoch']) for r in hist]);loss=np.array([float(r['train_bce']) for r in hist]);f1=np.array([float(r['validation_f1']) for r in hist])
    fig,ax=plt.subplots(figsize=(7.6,2.9))
    a=ax;a.plot(e,loss,marker='o',label='Train BCE (32px crops)');a.set_xlabel('Epoch');a.set_ylabel('Train BCE');a.grid(alpha=.2)
    a2=ax.twinx();a2.plot(e,f1,marker='s',linestyle='--',color='#b05130',label='Validation centre F1');a2.set_ylabel('Validation F1');a2.set_ylim(.982,1.0)
    lines=a.get_lines()+a2.get_lines();a.legend(lines,[l.get_label() for l in lines],loc='center right',fontsize=8)
    fig.tight_layout();fig.savefig(O/'learning_curves.png',dpi=180);plt.close(fig)
    per=list(csv.DictReader((O/'validation_per_image.csv').open()))
    # Representative cases from fixed numerical rules; unique indices where possible.
    cases=[]
    choices=[('Baseline missed stars',lambda r:float(r['baseline_fn'])),
             ('CNN false positives',lambda r:float(r['cnn_fp'])),
             ('CNN missed stars',lambda r:float(r['cnn_fn'])),
             ('Largest CNN F1 gain',lambda r:float(r['f1_improvement']))]
    for title,key in choices:
        elig=[r for r in per if int(r['scene_index']) not in [x[1] for x in cases]]
        r=max(elig,key=lambda z:(key(z),-int(z['scene_index'])))
        cases.append((title,int(r['scene_index']),r))
    model=SmallCNN();model.load_state_dict(torch.load(O/'best_model.pt',map_location='cpu',weights_only=True))
    fig,axes=plt.subplots(4,3,figsize=(9,10.2),constrained_layout=True)
    for row,(label,i,r) in enumerate(cases):
        img=db['images'][i].astype(np.float32)/255.
        gt=get_centres(db,i)
        baseline=nms_points(classical_score(img,1.1),met['baseline_threshold'])
        prob=predict_probs(model,db,np.asarray([i]))[0]
        nn=nms_points(prob,met['cnn_threshold'])
        for col,(pts,method) in enumerate([(None,'Original & truth'),(baseline,'Gaussian peak baseline'),(nn,'Small CNN')]):
            ax=axes[row,col];ax.imshow(img,cmap='gray',vmin=0,vmax=1)
            ax.scatter(gt[:,0],gt[:,1],marker='o',s=30,facecolors='none',edgecolors='#40ed98',lw=.85)
            if pts is not None and len(pts):ax.scatter(pts[:,0],pts[:,1],s=18,marker='x',c='#ff5f60',lw=.85)
            ax.set_title(method,fontsize=9);ax.axis('off')
        axes[row,0].set_ylabel(label+'\n'+r['scene_id'],fontsize=9)
        axes[row,1].set_xlabel('F1='+format(float(r['baseline_f1']),'.3f'),fontsize=8)
        axes[row,2].set_xlabel('F1='+format(float(r['cnn_f1']),'.3f'),fontsize=8)
    fig.suptitle('Validation scenes  |  green rings = known stars; red crosses = detections',fontsize=11)
    fig.savefig(O/'validation_examples.png',dpi=165,bbox_inches='tight');plt.close(fig)
    (O/'example_selection.json').write_text(json.dumps([dict(category=c[0],scene_id=c[2]['scene_id'],
        baseline_f1=float(c[2]['baseline_f1']),cnn_f1=float(c[2]['cnn_f1']),
        baseline_fn=int(c[2]['baseline_fn']),cnn_fp=int(c[2]['cnn_fp']),cnn_fn=int(c[2]['cnn_fn'])) for c in cases],indent=2))
    print('Wrote learning_curves.png and validation_examples.png')

if __name__=='__main__':draw()
