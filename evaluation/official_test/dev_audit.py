"""Development-only scoring and aggregate diagnostics."""
import csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CLASSES = ('affected_individuals','infrastructure_and_utility_damage','not_humanitarian',
           'other_relevant_information','rescue_volunteering_or_donation_effort')
BUDGETS = (10,20,40,50,60,70)
CHECKPOINT = '421a117a0ba2c0c49b7e339b0284a7c3f9c37c2f08593873cebab70e3a2322fc'
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
def read_rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
def softmax(x):
    exp = np.exp(x - x.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1,keepdims=True)
def ece(prob, y):
    bins = np.searchsorted(np.linspace(0,1,16)[1:-1],prob,side='left')
    return sum(abs(y[bins==i].sum()-prob[bins==i].sum()) for i in range(15))/len(y)
def cls(p, y):
    q=p.argmax(1)
    result={}
    for i,c in enumerate(CLASSES):
        expected=y==i; predicted=q==i
        tp=int((expected&predicted).sum()); fp=int((~expected&predicted).sum())
        n=int(expected.sum())
        result[c]={'support':n,'tp':tp,'fp':fp,'fn':n-tp,'precision':tp/max(1,tp+fp),
                   'recall':tp/max(1,n),'f1':2*tp/max(1,n+tp+fp),
                   'ovr_ece':float(ece(p[:,i],expected)),
                   'ovr_brier':float(np.square(p[:,i]-expected).mean())}
    return dict(macro_f1=float(np.mean([r['f1'] for r in result.values()])),
                ece=float(ece(p.max(1),q==y)),classes=result)
def scores(t,i,a):
    mid=(t+i)/2
    js=np.zeros(len(t))
    for p in (t,i):
        ratio=np.divide(p,mid,out=np.ones_like(mid),where=(p>0)&(mid>0))
        js+=.5*(p*np.log2(ratio)).sum(1)
    return {'learned':np.exp(-np.logaddexp(0,a)), 'label_derived':1-(t*i).sum(1),
            'jensen_shannon':js,'total_variation':.5*np.abs(t-i).sum(1)}
def ranking(s,y,tweet,image):
    order=np.lexsort((image,tweet,-s))
    totals=np.cumsum(y[order]); stop=np.r_[np.flatnonzero(np.diff(s[order])),len(y)-1]
    t=totals[stop]; f=stop+1-t; pos=int(t[-1]); neg=len(y)-pos
    ap=float((np.diff(np.r_[0,t])*t/(stop+1)).sum()/pos) if pos else None
    auc=float((np.diff(np.r_[0,f])*(t+np.r_[0,t[:-1]])/2).sum()/(pos*neg)) if pos and neg else None
    budget={str(b):{'reviewed':len(y)*b//100,'hits':int(totals[len(y)*b//100-1]) if len(y)*b//100 else 0} for b in BUDGETS}
    alert=s>.5
    tp=int((alert&y).sum())
    return dict(ap=ap,auroc=auc,budgets=budget,alerts=int(alert.sum()),threshold_precision=tp/max(1,int(alert.sum())),threshold_recall=tp/max(1,pos),threshold_f1=2*tp/max(1,int(alert.sum())+pos)),totals
def prepare():
    prefix='./routing/runs/control_seed43'
    with zipfile.ZipFile(ROOT/'analysis_small.zip') as z:
        p=z.read('./routing/data/preflight.json'); pre=json.loads(p)
        train=z.read('./routing/data/train.csv'); dev=z.read('./routing/data/val.csv')
        assert sha(train)==pre['data']['prepared_sha256']['train']
        assert sha(dev)==pre['data']['prepared_sha256']['val']
        fit=z.read(prefix+'/training.json'); val=json.loads(z.read(prefix+'/validation/manifest.json'))
        assert json.loads(fit)['checkpoint_sha256']==val['checkpoint_sha256']==CHECKPOINT
        assert json.loads(fit)['preflight_sha256']==sha(p)
        assert val['training_manifest_sha256']==sha(fit)
        raw=z.read(prefix+'/validation/pred_val_clean.npz')
        assert sha(raw)==val['predictions']['clean']
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            data=dict(a)
    return pre,read_rows(train),read_rows(dev),data

def figure(curves,n,positives):
    colors=['#2861a5','#bd3c21','#1c8052','#7851a1']
    names=list(curves)
    markup=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="470" viewBox="0 0 760 470">',
      '<rect width="760" height="470" fill="white"/>','<g font-family="Arial" font-size="13" fill="#161616">',
      '<text x="30" y="30" font-size="19">Disagreements found at fixed development review workload</text>']
    for b in range(0,101,20):
        x=68+b*6.4
        markup.append(f'<text x="{x}" y="389" text-anchor="middle">{b}%</text>')
    for k in range(0,1201,200):
        y=366-304*k/positives
        markup.append(f'<path d="M68 {y:.1f}H708" stroke="#ddd"/><text x="60" y="{y+4:.1f}" text-anchor="end">{k}</text>')
    markup.append('<path d="M68 366L708 62" stroke="#777" stroke-dasharray="5 4"/><text x="28" y="448">Dashed: expected random review. Development only.</text>')
    for j,name in enumerate(names):
        y=np.r_[0,curves[name]]
        coords=' '.join(f'{68+640*k/n:.2f},{366-304*y[k]/positives:.2f}' for k in range(0,n+1,4))
        markup.append(f'<polyline points="{coords}" stroke="{colors[j]}" stroke-width="2" fill="none"/>')
        markup.append(f'<text x="{35+180*j}" y="419" fill="{colors[j]}">{name.replace("_"," ")}</text>')
    (OUT/'review_budget.svg').write_text('\n'.join(markup+['</g></svg>']))

def main():
    pre,train,dev,a=prepare()
    assert a['checkpoint_sha256'].item()==CHECKPOINT and a['class_order'].tolist()==list(CLASSES)
    ids=list(zip(a['tweet_id'],a['image_id']))
    assert ids==[(r['tweet_id'],r['image_id']) for r in dev] and len(set(ids))==len(dev)
    assert not set(a['tweet_id']) & {r['tweet_id'] for r in train}
    t,i=(softmax(a[k]) for k in ('text','image'))
    yt,yi=a['y_text_label'],a['y_image_label']
    for h,y in (('text',yt),('image',yi)):
        assert list(y)==[CLASSES.index(r[h+'_label']) for r in dev]
    y=yt!=yi
    assert np.array_equal(y,a['y_agree']==0)
    s=scores(t,i,a['agree'])
    images=pre['data']['image_sha256']
    training_hashes={images[r['image_path']] for r in train}
    overlaps=np.array([images[r['image_path']] in training_hashes for r in dev])
    assert {key for key,flag in zip(ids,overlaps) if flag}==set(map(tuple,pre['data']['exact_overlap']['validation_ids']))
    report={}
    curves={}
    for name,mask in [('full',np.ones(len(dev),bool)),('exclude_exact_overlap',~overlaps)]:
        result={'n':int(mask.sum()),'disagreements':int(y[mask].sum()),'text':cls(t[mask],yt[mask]),'image':cls(i[mask],yi[mask]),'scores':{}}
        for k,v in s.items():
            result['scores'][k],curve=ranking(v[mask],y[mask],a['tweet_id'][mask],a['image_id'][mask])
            if name=='full':
                curves[k]=curve
        report[name]=result
    q=i.argmax(1); pq=i.max(1)
    high=(q==0)&(pq>.8)
    report['rare_high_confidence']={'n':int(high.sum()),'correct':int((high&(yi==0)).sum()),'mean_conf':float(pq[high].mean())}
    report['rare_calibration_bins']=[{'upper':float(hi),'n':int(mask.sum()),'positive':int((mask&(yi==0)).sum()),
      'mean_probability':float(i[mask,0].mean()) if mask.any() else None}
      for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:])
      if (mask:=(i[:,0]>lo)&(i[:,0]<=hi)).any()]
    (OUT/'development_metrics.json').write_text(json.dumps(report,indent=2))
    figure(curves,len(dev),int(y.sum()))
    for head,probs,labels,other,other_labels in (("image",i,yi,t,yt),("text",t,yt,i,yi)):
        predicted=probs.argmax(1)
        with (OUT/f'affected_{head}_false_negatives.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['tweet_id','image_id','predicted_class','other_predicted_class','other_true_class','conflict','exact_overlap','affected_probability','predicted_class_probability','label_warning'])
            for j in np.flatnonzero((labels==0)&(predicted!=0)):
                w.writerow([*ids[j],CLASSES[predicted[j]],CLASSES[other[j].argmax()],CLASSES[other_labels[j]],int(y[j]),int(overlaps[j]),float(probs[j,0]),float(probs[j,predicted[j]]),float(s['label_derived'][j])])

if __name__=='__main__':
    main()
