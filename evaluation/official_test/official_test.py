"""Run only once after the team authorizes a frozen official test on clean inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

from dev_audit import CHECKPOINT, CLASSES, cls, ranking, read_rows, sha, softmax

MERGE = {'injured_or_dead_people':'affected_individuals',
         'missing_or_found_people':'affected_individuals',
         'vehicle_damage':'infrastructure_and_utility_damage'}
CODE = ('official_test.py','dev_audit.py')
APP = ('__init__.py','config.py','inference.py','manifest.json','model.py','preprocessing.py','scoring.py')
POLICY = 'seed43-epoch4-complete-label-derived-clean-fp32-cpu-v1'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def resolve_annotations(ordered, files):
    """Join on official event, tweet and exact image path before model initialization."""
    identities = [
        (str(row['event_name']), str(row['tweet_id']), str(row['image_path']))
        for row in ordered
    ]
    wanted = set(identities)
    matches = {key: [] for key in wanted}
    for path in files:
        event = path.name.removesuffix('_final_data.tsv')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='	'):
                key = (event, row['tweet_id'], row['image_path'])
                if key in matches:
                    matches[key].append(row)
    resolved = []
    for official, key in zip(ordered, identities):
        official_id = str(official['image_id'])
        candidates = matches[key]
        if len(candidates) != 1:
            problem = 'missing' if not candidates else 'ambiguous'
            raise ValueError(f'{problem.capitalize()} annotation for official image {official_id}, key={key!r}')
        annotation = candidates[0]
        canonical_id = annotation['image_id']
        if official_id != canonical_id:
            # The split can name the image for the retweet while referring to
            # the original file. Require both naming conventions and the
            # exact shared path, never a suffix-only or tweet-only fallback.
            prefix = key[1] + '_'
            slot = official_id.removeprefix(prefix)
            if (not official_id.startswith(prefix) or not slot.isascii() or not slot.isdecimal()
                    or not canonical_id or Path(key[2]).stem != canonical_id):
                raise ValueError(f'Unverified image alias {official_id} -> {canonical_id}, key={key!r}')
        resolved.append(annotation)
    return resolved


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('approval','dataset','bundle','analysis-zip','output'):
        parser.add_argument('--'+option,type=Path,required=True)
    parser.add_argument('--confirm-frozen-official-test',action='store_true',required=True)
    a=parser.parse_args()
    receipt=json.loads(a.approval.read_text(encoding='utf-8-sig'))
    if (receipt.get('authorized') is not True or not receipt.get('authorized_by') or
            receipt.get('policy')!=POLICY or receipt.get('checkpoint_sha256')!=CHECKPOINT):
        raise SystemExit('Invalid approval or frozen policy')
    import crisisalign
    package=Path(crisisalign.__file__).resolve().parent
    this=Path(__file__).resolve().parent
    frozen={f'audit/{n}':digest(this/n) for n in CODE}
    frozen.update({f'package/{n}':digest(package/n) for n in APP})
    if receipt.get('source_sha256')!=frozen:
        raise SystemExit('Frozen evaluation or package source changed')
    from importlib.metadata import version
    runtime={k:version(k) for k in ('torch','torchvision','transformers','tokenizers','numpy','ftfy','pillow')}
    if receipt.get('versions')!=runtime:
        raise SystemExit('Runtime differs from approval receipt')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from crisisalign.config import MANIFEST
    from crisisalign.inference import CrisisAlign
    from crisisalign.preprocessing import caption
    import numpy as np
    import torch
    torch.set_num_threads(4)
    with zipfile.ZipFile(a.analysis_zip) as z:
        raw=z.read('./routing/data/preflight.json')
        if sha(raw)!=MANIFEST['receipts_sha256']['preflight']:
            raise ValueError('Invalid routing preflight')
        pre=json.loads(raw)
        split_data={s:z.read(f'./routing/data/{s}.csv') for s in ('train','val')}
    for s,b in split_data.items():
        if sha(b)!=pre['data']['prepared_sha256'][s]:
            raise ValueError('Prepared data mismatch')
    train=read_rows(split_data['train']); dev=read_rows(split_data['val'])
    training_hashes={pre['data']['image_sha256'][r['image_path']] for r in train}
    training_ids={r['tweet_id'] for r in train+dev}
    training_image_ids={r['image_id'] for r in train+dev}
    root=a.dataset.resolve()
    output=a.output.resolve()
    if output==this.parent or not output.is_relative_to(this.parent) or output.is_relative_to(root):
        raise ValueError('Use a fresh output directory under final-analysis, outside the dataset')
    output.mkdir(exist_ok=False)
    (output/'approval.json').write_bytes(a.approval.read_bytes())
    (output/'RUN_STARTED').touch()
    official=root/'humanitarian/test.json'
    if digest(official)!=receipt.get('official_test_json_sha256'):
        raise ValueError('Official split file does not match approved hash')
    ordered=json.loads(official.read_text(encoding='utf-8-sig'))
    if len(ordered)!=2237:
        raise ValueError('Unexpected official test support')
    wanted={}
    for r in ordered:
        tweet,image=str(r['tweet_id']),str(r['image_id'])
        if not tweet or not image or image in wanted or tweet in training_ids or image in training_image_ids:
            raise ValueError('Repeated test image or overlapping train/dev identity')
        wanted[image]=tweet
    events=pre['data']['raw_split_and_annotation_sha256']
    files=sorted((root/'files_individual_events').glob('*.tsv'))
    if {p.relative_to(root).as_posix() for p in files}!={k for k in events if k.startswith('files_individual_events/')}:
        raise ValueError('Unexpected event annotation file list')
    for path in files:
        if digest(path)!=events[path.relative_to(root).as_posix()]:
            raise ValueError('Annotation bytes changed')
    annotations=resolve_annotations(ordered, files)
    if any(ann['text_human'] not in CLASSES and ann['text_human'] not in MERGE or
           ann['image_human'] not in CLASSES and ann['image_human'] not in MERGE for ann in annotations):
        raise ValueError('Unexpected humanitarian class in official annotations')
    model=CrisisAlign(a.bundle,device='cpu')
    tweet_ids=[]; image_ids=[]; yt=[]; yi=[]; hashes=[]; logits={k:[] for k in ('text','image','agree')}
    with torch.inference_mode():
        for r,ann in zip(ordered,annotations):
            i=str(r['image_id']); t=str(r['tweet_id'])
            path=(root/ann['image_path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Image path escapes dataset')
            hashes.append(digest(path))
            # caption applies the producer cleaner and placeholder mapping. In prepared
            # mode the second, idempotent placeholder pass preserves present-empty text.
            batch=model.preprocess(caption(ann['tweet_text']),path,prepared=True)
            for k,v in model.model(batch).items():
                logits[k].append(v[0].cpu().numpy())
            tweet_ids.append(t); image_ids.append(i)
            yt.append(CLASSES.index(MERGE.get(ann['text_human'],ann['text_human'])))
            yi.append(CLASSES.index(MERGE.get(ann['image_human'],ann['image_human'])))
    arrays={k:np.asarray(v) for k,v in logits.items()}
    ids,images,yt,yi=map(np.asarray,(tweet_ids,image_ids,yt,yi))
    pt,pi=softmax(arrays['text']),softmax(arrays['image'])
    scores=1-(pt*pi).sum(1)
    overlap=np.isin(hashes,list(training_hashes)); truth=yt!=yi
    np.savez_compressed(output/'official_test_predictions.npz',tweet_id=ids,image_id=images,
                        text_target=yt,image_target=yi,image_sha256=hashes,exact_train_overlap=overlap,
                        score=scores,checkpoint_sha256=CHECKPOINT,class_order=CLASSES,**arrays)
    report={}
    for name,m in [('full',np.ones(len(ids),bool)),('exclude_exact_train_overlap',~overlap)]:
        if not m.any():
            raise ValueError('Empty evaluation subset')
        ranks,_=ranking(scores[m],truth[m],ids[m],images[m])
        pos=int(truth[m].sum())
        for b in ranks['budgets'].values():
            b.update(precision=b['hits']/max(1,b['reviewed']),recall=b['hits']/max(1,pos))
        report[name]={'n':int(m.sum()),'disagreements':pos,'text':cls(pt[m],yt[m]),
                      'image':cls(pi[m],yi[m]),'label_derived':ranks}
    result=output/'metrics.json'
    result.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (output/'summary.md').open('w',encoding='utf-8') as f:
        f.write('# Frozen official test\n\n| Population | N | Text F1 | Image F1 | AP | AUROC | Image ECE | Critical F1 | Hits at 60% |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n')
        def fmt(v):
            return 'NA' if v is None else f'{v:.4f}'
        for k,r in report.items():
            s=r['label_derived']; i=r['image']
            values=[k,r['n'],fmt(r['text']['macro_f1']),fmt(i['macro_f1']),fmt(s['ap']),fmt(s['auroc']),fmt(i['ece']),fmt(i['classes'][CLASSES[0]]['f1']),s['budgets']['60']['hits']]
            f.write('| '+' | '.join(map(str,values))+' |\n')
    fingerprints={p.name:digest(p) for p in output.iterdir() if p.is_file()}
    (output/'run_manifest.json').write_text(json.dumps({'policy':POLICY,'checkpoint_sha256':CHECKPOINT,
         'official_test_json_sha256':receipt['official_test_json_sha256'],'source_sha256':frozen,
         'versions':runtime,'outputs':fingerprints,'cpu_threads':4,'status':'complete'},indent=2))

if __name__=='__main__':
    main()
