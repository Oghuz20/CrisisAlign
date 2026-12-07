"""Export paper tables from one completed frozen run, without inference."""
import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

from official_test import CHECKPOINT, CLASSES, POLICY, digest


def csv_file(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg(path, width, height, title, content):
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<rect width="100%" height="100%" fill="white"/>'
        f'<g font-family="Arial" font-size="13"><text x="18" y="25" font-size="18">{title}</text>'
        f'{"".join(content)}</g></svg>', encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--development-metrics', type=Path, required=True)
    args = cli.parse_args()
    run = args.run.resolve()
    receipt = json.loads((run/'run_manifest.json').read_text(encoding='utf-8-sig'))
    if (receipt['status'],receipt['checkpoint_sha256'],receipt['policy']) != ('complete',CHECKPOINT,POLICY):
        raise ValueError('Expected a completed, frozen seed-43 test run')
    for name in ('metrics.json','official_test_predictions.npz'):
        if digest(run/name) != receipt['outputs'][name]:
            raise ValueError(f'Run artifact hash mismatch: {name}')
    results = json.loads((run/'metrics.json').read_text())
    dev = json.loads(args.development_metrics.read_text(encoding='utf-8-sig'))['full']
    output = run/'paper'
    output.mkdir(exist_ok=False)
    with np.load(run/'official_test_predictions.npz',allow_pickle=False) as arr:
        if arr['checkpoint_sha256'].item()!=CHECKPOINT or tuple(arr['class_order'])!=CLASSES:
            raise ValueError('Prediction identity differs from the frozen run')
        overlap = arr['exact_train_overlap']
        n_shared = int(overlap.sum())
        unique = int(np.unique(arr['image_sha256'][overlap]).size)
        if len(overlap)!=results['full']['n'] or int((~overlap).sum())!=results['exclude_exact_train_overlap']['n']:
            raise ValueError('Overlap support differs from report')
        panels=[]
        for panel,head in enumerate(('text','image')):
            counts = np.zeros((5,5),dtype=int)
            np.add.at(counts,(arr[head+'_target'],arr[head].argmax(1)),1)
            x = 36 + 330*panel
            panels.append(f'<text x="{x}" y="53">{head.title()} head: row actual, column predicted</text>')
            for i in range(5):
                panels.append(f'<text x="{x-17}" y="{98+37*i}">{i+1}</text><text x="{x+11+49*i}" y="76">{i+1}</text>')
                for j in range(5):
                    value=counts[i,j]
                    tone=round(248-170*value/max(1,counts.max()))
                    panels.append(f'<rect x="{x+49*j}" y="{80+37*i}" width="48" height="36" fill="rgb({tone},{tone},250)"/><text x="{x+6+49*j}" y="{102+37*i}">{value}</text>')
        for k,label in enumerate(CLASSES,1):
            panels.append(f'<text x="18" y="{273+16*k}">{k}. {html.escape(label.replace("_"," "))}</text>')
        svg(output/'confusion_matrix.svg',680,371,'Official test ? full split confusion counts',panels)

    by_class=[]; budgets=[]
    for name,row in results.items():
        for head in ('text','image'):
            for label in CLASSES:
                by_class.append(dict(subset=name,modality=head,label=label,**row[head]['classes'][label]))
        for percent,b in row['label_derived']['budgets'].items():
            budgets.append(dict(subset=name,budget_percent=percent,**b,
                expected_random_hits=b['reviewed']*row['disagreements']/row['n'],
                expected_random_recall=b['reviewed']/row['n']))
    csv_file(output/'official_test_per_class.csv',by_class)
    csv_file(output/'official_test_review_budget.csv',budgets)
    results['overlap']={'pairs':n_shared,'unique_image_sha256':unique,'near_duplicates':'not assessed'}
    (output/'official_test_metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    (output/'official_test_overlap.md').write_text(
        f'# Test overlap sensitivity\n\nExact train-image matches: **{n_shared} test pairs**, **{unique} unique image digests**. '
        'Full test is primary; see the metrics and per-class tables for the secondary excluded subset. '
        'Near duplicates were not assessed.\n',encoding='utf-8')

    def values(r,s):
        return [r['n'],r['text']['macro_f1'],r['image']['macro_f1'],r['text']['ece'],r['image']['ece'],
                r['image']['classes'][CLASSES[0]]['f1'],s['ap'],s['auroc'],s['budgets']['60']['hits']]
    rows=[('Development (selection population)',values(dev,dev['scores']['label_derived']))]
    rows.extend((name,values(results[name],results[name]['label_derived'])) for name in ('full','exclude_exact_train_overlap'))
    table=['| Population | N | Text F1 | Image F1 | Text ECE | Image ECE | Affected image F1 | AP | AUROC | 60% hits |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,vals in rows:
        table.append('| '+' | '.join([name,*['NA' if v is None else f'{v:.4f}' if isinstance(v,float) else str(v) for v in vals]])+' |')
    (output/'official_test_summary.md').write_text('# Frozen official test and development comparison\n\n'+'\n'.join(table)+'\n',encoding='utf-8')
    bars=[]
    for i,(title,k) in enumerate([('Text F1',1),('Image F1',2),('Affected image F1',5),('Disagreement AP',6),('Disagreement AUROC',7)]):
        y=59+57*i
        bars.append(f'<text x="16" y="{y+19}">{title}</text>')
        for j,name in enumerate(('Development','Official test')):
            val=rows[j][1][k]
            if val is not None:
                bars.append(f'<rect x="164" y="{y+18*j}" width="{val*360:.2f}" height="15" fill="{["#377eb8","#e26d35"][j]}"/><text x="{170+val*360:.2f}" y="{y+12+18*j}">{val:.3f}</text>')
    bars.append('<text x="165" y="355" fill="#377eb8">Development (selection)</text><text x="352" y="355" fill="#b24b20">Official test (full)</text>')
    svg(output/'validation_vs_test.svg',615,371,'Frozen seed-43 checkpoint ? development vs official test',bars)
    (output/'official_test_manifest.json').write_text(json.dumps({
        'checkpoint_sha256':CHECKPOINT,'policy':POLICY,'run_manifest_sha256':digest(run/'run_manifest.json'),
        'development_metrics_sha256':digest(args.development_metrics),'export_source_sha256':digest(Path(__file__)),
        'files':{p.name:digest(p) for p in output.iterdir()}},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
