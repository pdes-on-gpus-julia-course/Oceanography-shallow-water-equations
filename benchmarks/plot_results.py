"""Build a reproducible figure collection from a declarative dataset/plot manifest.

All rendering and statistics use plot.py; this entry point contains no
presentation-specific plotting code. Paths in a configuration are relative
to that configuration, so users can supply their own collection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from plot import dataset, render, select, reproducibility_metadata
COLLECTION_FORMATS = ('pdf', 'png')


def build(config_path, output, groups=None, selected=None, formats=COLLECTION_FORMATS, replace=False):
    config_path=Path(config_path).resolve()
    config=json.loads(config_path.read_text(encoding='utf-8-sig'))
    if config.get('version')!=1:raise ValueError('Unsupported figure collection version')
    base=config_path.parent;cache={};entries=[];ids=set()
    recipes=config['figures']
    unknown=set(selected or [])-{r['id'] for r in recipes}
    if unknown:raise ValueError('Unknown figure IDs: '+', '.join(sorted(unknown)))
    for recipe in recipes:
        name=recipe['id']
        if name in ids or not re.fullmatch('[a-z0-9_]+',name):raise ValueError('Invalid or repeated figure ID '+name)
        ids.add(name)
        if groups and recipe.get('group','analysis') not in groups:continue
        if selected and name not in selected:continue
        rows=[]
        for key in recipe.get('datasets',[]):
            if key not in cache:
                spec=config['datasets'][key]
                cache[key]=dataset(spec.get('label',key),base/spec['path'],spec.get('nodes'))
            rows+=cache[key]
        chosen=select(rows,recipe.get('filters',{}))
        destination=Path(output)
        metadata=render(chosen,[recipe['plot']],destination,formats,replace,references=rows,
                        timeline=base/recipe['timeline'] if recipe.get('timeline') else None,
                        grids=recipe.get('filters',{}).get('grids'),single_name=name)
        for info in metadata:
            info.update(id=name,question=recipe['question'],note=recipe.get('note',''),filters=recipe.get('filters',{}))
            entries.append(info)
    if not entries:raise ValueError('No collection figures selected')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reproducibility=reproducibility_metadata()
    reproducibility['code_sha256'][Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (output/'figures.json').write_text(json.dumps(dict(config=str(config_path),config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),reproducibility=reproducibility,figures=entries),indent=2)+'\n',encoding='utf8')
    lines=['# Benchmark figures','','Each figure has a vector PDF and a PNG preview by default. Regeneration writes source',
           'paths, SHA-256 hashes, selectors and plotted statistics to the generated',
           '`figures.json` (ignored by Git). No datasets or',
           'independent passes are pooled. The default page size is 7.2 x 4.5 inches.','',
           '| Figure | What it shows |','| --- | --- |']
    for info in entries:
        link=next((p for p in info['files'] if p.endswith('.pdf')),info['files'][0])
        label = info['id'].replace('_', ' ').replace('cpu', 'CPU').replace('gpu', 'GPU').replace('mpi', 'MPI')
        caption = ' '.join(filter(None, (info['question'], info['note'])))
        lines.append(f'| [{label}]({link}) | {caption} |')
    lines+=['','Runtime is the median of measured repetitions; bands show inclusive IQRs.',
            'Normalized bands hold the measured reference median fixed. Hiding bands use',
            'OFF/ON IQR corner bounds. These are descriptive ranges, not confidence intervals.',
            'One-worker points on hiding-ON curves use the measured hiding-OFF reference.',
            'Cell-update throughput includes the whole timed timestep. No memory-traffic or',
            'floating-point operation measurements exist to justify GB/s or FLOP/s plots.',
            'Nsight traces are qualitative concurrency evidence; profiled durations are',
            'excluded from production speedups.']
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return entries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('figures.json'))
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'figures')
    parser.add_argument('--group',nargs='+',choices=('core','analysis'))
    parser.add_argument('--select',nargs='+',metavar='FIGURE_ID')
    parser.add_argument('--formats',nargs='+',choices=('pdf','png','svg'),default=list(COLLECTION_FORMATS))
    parser.add_argument('--replace',action='store_true')
    args=parser.parse_args()
    try:
        entries=build(args.config,args.out,args.group,args.select,args.formats,args.replace)
        print('Saved {} figures in {}'.format(len(entries),args.out))
    except (ValueError,OSError,KeyError) as error:parser.exit(1,'Error: {}\n'.format(error))

if __name__=='__main__':main()
