"""General benchmark analysis and vector-first plotting; raw CSVs are validated before use."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from plot_style import COLORS, DEFAULT_FORMATS, configure_style, new_figure, save_figure
import matplotlib.pyplot as plt
from benchmark_data import load, physics_key, series_key, serial_comparisons, solver_name, SOLVERS

LABELS = {'serial':'Serial', 'base':'Base', 'v1':'v1', 'cpu_v2':'CPU v2', 'gpu_v2':'GPU v2', 'v2':'xPU v2'}
EXPERIMENTS = ('size','strong_threads','strong_mpi','weak_threads','weak_mpi')
STANDARD = ['size','size_throughput'] + [e+s for e in EXPERIMENTS if e!='size' for s in (('','_runtime','_efficiency','_throughput') if e.startswith('strong') else ('','_runtime','_throughput'))]
EXTRA = ('weak_threads_efficiency','weak_mpi_efficiency','hiding','variability','baseline','placement','hybrid','timeline','serial_speedup_threads','serial_speedup_mpi')
ALIASES = {'all':STANDARD, 'strong':['strong_threads','strong_mpi'], 'weak':['weak_threads','weak_mpi'],
           'runtime':['size','strong_threads_runtime','strong_mpi_runtime','weak_threads_runtime','weak_mpi_runtime'],
           'efficiency':[e+'_efficiency' for e in EXPERIMENTS if e!='size'],
           'throughput':['size_throughput']+[e+'_throughput' for e in EXPERIMENTS if e!='size'],
           'serial':['serial_speedup_threads','serial_speedup_mpi']}
PLOT_NAMES = tuple(STANDARD) + EXTRA
MARKERS = ('o','s','^','D','v','P')


def dataset(label, path, nodes=None):
    path = Path(path)
    if path.name.startswith('profiled_') or (path.parent/'PROFILED').exists():
        raise ValueError('Instrumented samples cannot support benchmark performance plots: '+str(path))
    rows = load(path)
    return [dict(r, dataset=label, source=str(path), nodes=nodes) for r in rows]


def _key(r, axis='ranks', ignore_dataset=False, ignore_threads=False):
    return (() if ignore_dataset else (r['dataset'],)) + series_key(r) + (() if axis=='threads' or ignore_threads else (r['threads'],))


def _reference(row, all_rows, axis):
    candidates = [r for r in all_rows if r['experiment']==row['experiment'] and r[axis]==1
                  and _key(dict(r,hide_communication=False),axis)==_key(dict(row,hide_communication=False),axis)
                  and ((r['base_nx'],r['base_ny'])==(row['base_nx'],row['base_ny']) if row['experiment'].startswith('weak') else (r['nx'],r['ny'])==(row['nx'],row['ny']))
                  and not r['hide_communication']]
    if len(candidates)!=1:
        raise ValueError('Need one matching one-worker OFF reference for {} / {} / {}'.format(row['dataset'],row['solver'],row['experiment']))
    return candidates[0]


def _label(r, datasets, hidden=True, threads=False):
    parts = [LABELS[r['solver']]]
    if hidden and r['solver']!='serial': parts.append('ON' if r['hide_communication'] else 'OFF')
    if threads: parts.append('{} threads/rank'.format(r['threads']))
    if len(datasets)>1: parts.append(r['dataset'])
    return ', '.join(parts)


def _grid(r, weak=False):
    return (r['base_nx'],r['base_ny']) if weak else (r['nx'],r['ny'])


def _metric(row, metric, all_rows, axis):
    t,lo,hi = [1000*row[k]/row['steps'] for k in ('median_s','q25_s','q75_s')]
    if metric=='runtime':return t,lo,hi
    if metric=='variability':
        value=100*(hi-lo)/t;return value,value,value
    if metric=='throughput':
        cells=row['nx']*row['ny']/1000
        return cells/t,cells/hi,cells/lo
    ref=_reference(row,all_rows,axis)['median_s']
    scale=100/row[axis] if metric=='efficiency' and row['experiment'].startswith('strong') else 100 if metric=='efficiency' else 1
    if row[axis]==1:return scale,scale,scale
    return scale*ref/row['median_s'],scale*ref/row['q75_s'],scale*ref/row['q25_s']


def _finish(ax, title, xlabel, ylabel, x, logx=True, logy=False):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    if logx:ax.set_xscale('log',base=2)
    ax.set_xticks(sorted(set(x)));ax.set_xticklabels([str(v) for v in sorted(set(x))])
    ordered=sorted(set(x))
    if logx and any(b/a<1.3 for a,b in zip(ordered,ordered[1:])):
        plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    if logy:ax.set_yscale('log')
    else:ax.set_ylim(bottom=0)
    ax.grid(axis='both',which='major')
    handles,labels=ax.get_legend_handles_labels()
    if handles:ax.legend(ncol=2 if len(handles)>4 else 1,loc='best')


def figures(rows, names, references=None):
    """Yield (descriptive stem, figure, audit metadata) with one fixed-size page per comparison."""
    references = rows if references is None else references
    for name in names:
        if name=='timeline':continue
        if name.startswith('serial_speedup'):
            mode=name.rsplit('_',1)[1]
            selected=[]
            for label in sorted({r['dataset'] for r in rows}):
                values=[r for r in rows if r['dataset']==label]
                serial=[r for r in references if r['solver']=='serial']
                unique={}
                for r in serial:
                    k=(r['nx'],r['ny'],physics_key(r))
                    if k in unique and unique[k]['median_s']!=r['median_s']:raise ValueError('Ambiguous serial reference')
                    unique[k]=r
                for r in serial_comparisons(values+list(unique.values()),mode):
                    reference=unique[(r['nx'],r['ny'],physics_key(r))]
                    selected.append(dict(r,dataset=label,serial_reference=reference,
                        additional_sources=r.get('additional_sources',[])+[reference['source']]))
            rows_for_plot=selected;experiment='strong_'+mode;metric='serial';axis='threads' if mode=='threads' else 'ranks'
        elif name in ('baseline','hiding','variability','placement','hybrid'):
            experiment='strong_mpi' if any(r['experiment']=='strong_mpi' for r in rows) else 'strong_threads'
            rows_for_plot=[r for r in rows if r['experiment']==experiment]
            if name=='baseline':rows_for_plot=[r for r in rows if r['experiment'] in ('size','strong_mpi') and r['ranks']==r['threads']==1 and not r['hide_communication'] and r['solver']!='serial']
            if name=='hiding':rows_for_plot=[r for r in rows_for_plot if not r['hide_communication'] and (r['ranks'] if experiment.endswith('mpi') else r['threads'])>1]
            metric=name;axis='threads' if name=='hybrid' or experiment.endswith('threads') else 'ranks'
        else:
            experiment=next((e for e in EXPERIMENTS if name==e or name.startswith(e+'_')),None)
            if experiment is None:raise ValueError('Unknown plot '+name)
            metric=(name[len(experiment)+1:] if name!=experiment else 'efficiency' if experiment.startswith('weak') else 'speedup' if experiment.startswith('strong') else 'runtime')
            rows_for_plot=[r for r in rows if r['experiment']==experiment]
            axis='nx' if experiment=='size' else 'threads' if experiment.endswith('threads') else 'ranks'
        if not rows_for_plot:continue
        weak=experiment.startswith('weak') and name not in ('baseline','placement','hybrid')
        panels=defaultdict(list)
        for r in rows_for_plot:
            grid=None if experiment=='size' and metric not in ('baseline','placement','hybrid') else _grid(r,weak)
            resource=(r['ranks'],r['threads']) if name=='placement' else (r['ranks']*r['threads'],) if name=='hybrid' else ()
            panels[(r['backend'],physics_key(r),grid,resource)].append(r)
        for panel,values in sorted(panels.items(),key=lambda p:str(p[0])):
            backend,physics,grid,resource=panel
            groups=defaultdict(list)
            for r in values:groups[_key(r,axis,ignore_dataset=name=='placement',ignore_threads=name=='hybrid')].append(r)
            fig,ax=new_figure();plotted=[];xs=[];bounds=[];derived=[]
            layout_threads=sorted({r['threads'] for r in values})
            size_grids=sorted({_grid(r) for r in values},key=lambda g:(g[0]*g[1],g))
            rectangular=experiment=='size' and any(a!=b for a,b in size_grids)
            dataset_names=sorted({r['dataset'] for r in values}) if name!='placement' else ['placement']
            thread_counts={r['threads'] for r in values}
            try:
                for key,points in sorted(groups.items(),key=lambda p:str(p[0])):
                    r=points[0]
                    # An ON curve starts at the measured one-worker OFF reference:
                    # communication hiding has no meaning with only one worker.
                    if metric!='serial' and experiment.startswith(('strong','weak')) and name not in ('baseline','hiding','variability','placement','hybrid'):
                        if r['hide_communication']:
                            try:points=points+[_reference(r,references,axis)]
                            except ValueError:pass
                        elif len(points)==1 and points[0][axis]==1 and any(
                                p['hide_communication'] and _key(dict(p,hide_communication=False),axis)==key
                                for p in values):
                            continue
                    if name=='baseline':
                        xmap={'size':0,'strong_mpi':1};points=sorted(points,key=lambda p:xmap[p['experiment']])
                        x=[xmap[p['experiment']] for p in points]
                    elif name=='hybrid':
                        points=sorted(points,key=lambda p:p['threads']);x=[layout_threads.index(p['threads']) for p in points]
                    elif name=='placement':
                        if any(p.get('nodes') is None for p in points):raise ValueError('Placement requires explicit node counts for every dataset')
                        points=sorted(points,key=lambda p:p['nodes']);x=[p['nodes'] for p in points]
                    elif rectangular:
                        points=sorted(points,key=lambda p:size_grids.index(_grid(p)));x=[size_grids.index(_grid(p)) for p in points]
                    else:
                        points=sorted(points,key=lambda p:p[axis]);x=[p[axis] for p in points]
                    if len(set(x))!=len(x):raise ValueError('Duplicate coordinates in a series; keep independent runs as named datasets')
                    vals=[];valid=[];valid_x=[];paired=[]
                    for p,coordinate in zip(points,x):
                        if name=='hiding':
                            pairs=[q for q in references if q['experiment']==p['experiment'] and q['hide_communication'] and _key(dict(q,hide_communication=False),axis)==_key(p,axis) and _grid(q)==_grid(p) and q[axis]==p[axis]]
                            if len(pairs)!=1:continue
                            on=pairs[0];v=(100*(1-on['median_s']/p['median_s']),100*(1-on['q75_s']/p['q25_s']),100*(1-on['q25_s']/p['q75_s']))
                            paired.append(on)
                        elif metric=='serial':v=(p['speedup'],p['speedup_low'],p['speedup_high'])
                        else:
                            try:v=_metric(p,'runtime' if name in ('baseline','placement','hybrid') else metric,references,axis)
                            except ValueError:continue
                        valid.append(p);valid_x.append(coordinate);vals.append(v)
                    if not valid:continue
                    marker=MARKERS[dataset_names.index(r['dataset'])%len(MARKERS)] if name!='placement' else 'o'
                    color=COLORS[r['solver']];style='--' if r['hide_communication'] else '-'
                    label=_label(r,dataset_names,hidden=name!='hiding' and name!='baseline',threads=axis!='threads' and len(thread_counts)>1 and name!='hybrid')
                    y,lo,hi=zip(*vals)
                    ax.plot(valid_x,y,linestyle='none' if name=='baseline' else style,marker=marker,color=color,label=label)
                    if name=='baseline':ax.errorbar(valid_x,y,yerr=[[a-b for a,b in zip(y,lo)],[b-a for a,b in zip(y,hi)]],fmt='none',ecolor=color,capsize=2,lw=0.8)
                    elif name!='variability':ax.fill_between(valid_x,lo,hi,color=color,alpha=0.12,linewidth=0)
                    xs+=valid_x;plotted+=valid+paired;bounds+=list(lo)+list(hi)
                    derived.append(dict(label=label,x=valid_x,value=list(y),lower=list(lo),upper=list(hi)))
                if not plotted:plt.close(fig);continue
                title=backend.upper()+('' if grid is None else ' | {} x {}'.format(*grid))
                if weak:title+=' cells/'+('GPU' if backend=='gpu' else 'rank' if axis=='ranks' else 'thread')
                if backend=='cpu' and axis=='ranks' and len(thread_counts)==1 and name not in ('placement','hybrid','baseline'):
                    title+=', {} threads/rank'.format(next(iter(thread_counts)))
                labels={'runtime':'Time per step [ms]','speedup':'Speedup','efficiency':'Parallel efficiency [%]','throughput':'Cell updates [million/s]','variability':'Relative IQR [%]','serial':'Speedup over serial','baseline':'Time per step [ms]','placement':'Time per step [ms]','hybrid':'Time per step [ms]','hiding':'Runtime reduction [%]'}
                xlabel='Grid width' if axis=='nx' else 'CPU threads' if axis=='threads' else 'GPUs' if backend=='gpu' else 'MPI ranks'
                logy=metric in ('runtime','throughput','placement','hybrid') and name!='baseline' and min(bounds)>0 and max(bounds)/min(bounds)>=10
                _finish(ax,title,xlabel,labels[metric],xs,logx=name not in ('baseline','hybrid') and not rectangular,logy=logy)
                if rectangular:
                    ax.set_xticks(range(len(size_grids)));ax.set_xticklabels(['{} x {}'.format(*g) for g in size_grids],rotation=30,ha='right');ax.set_xlabel('Grid dimensions')
                if name=='baseline':ax.set(xticks=[0,1],xticklabels=['Size sweep','Strong scaling'],xlabel='',xlim=(-0.25,1.25))
                if name=='hybrid':
                    ax.set_xticks(range(len(layout_threads)));ax.set_xticklabels(['{} x {}'.format(resource[0]//t,t) for t in layout_threads]);ax.set_xlabel('MPI ranks x threads ({} CPU cores)'.format(resource[0]))
                if name=='placement':ax.set_xlabel('Compute nodes ({} ranks, {} threads/rank)'.format(*resource))
                if metric=='efficiency':ax.axhline(100,color='0.45',ls=':',lw=1)
                if metric=='speedup':
                    ax.plot([min(xs),max(xs)],[min(xs),max(xs)],color='0.45',ls=':',lw=1)
                    ax.set_ylim(top=max(ax.get_ylim()[1],max(xs)*1.04))
                if metric=='serial':ax.axhline(1,color='0.45',ls=':',lw=1)
                if name=='hiding':
                    ax.axhline(0,color='0.45',ls=':',lw=1)
                    pad=max(1,(max(bounds)-min(bounds))*.08)
                    ax.set_ylim(min(0,min(bounds))-pad,max(0,max(bounds))+pad)
                suffix=backend+('' if grid is None else '_{}x{}'.format(*grid))
                if resource:suffix+='_'+'_'.join(map(str,resource))
                sources={p['source'] for p in plotted}
                for p in plotted:sources.update(p.get('additional_sources',[]))
                yield name+'_'+suffix,fig,dict(plot=name,backend=backend,grid=grid,physics_protocol=list(physics),sources=sorted(sources),statistics='Medians and inclusive IQR; fixed measured reference for normalized bands. Hiding bands use IQR corner bounds, not confidence intervals. One-worker points on ON curves are OFF references. Each dataset stays separate.',series=derived,rows=plotted)
            except Exception:
                plt.close(fig);raise


def timeline_figures(path, grids=None):
    """Plot square-grid cycle tables, keeping ranks and hiding modes separate."""
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    groups = sorted({(int(r['nx']), int(r['rank'])) for r in rows})
    for nx, rank in groups:
        if grids and (nx, nx) not in [tuple(g) for g in grids]:
            continue
        case_rows = [r for r in rows if int(r['nx']) == nx and int(r['rank']) == rank]
        if {r['hiding'].lower() for r in case_rows} != {'false', 'true'}:
            raise ValueError('A timeline comparison requires both hiding modes')
        fig, axes = new_figure(nrows=2, sharex=True)
        limit = max(float(r['cycle_duration_ms']) for r in case_rows)
        lanes = [('GPU main', 'Main', 3, COLORS['base']),
                 ('GPU boundary', 'Boundary', 2, '#E69F00'),
                 ('GPU interior', 'Interior', 1, COLORS['cpu_v2']),
                 ('MPI halo calls', 'MPI halo', 0, '#b44747')]
        for ax, hidden in zip(axes, (False, True)):
            selected = [r for r in case_rows if r['hiding'].lower() == str(hidden).lower()]
            for lane, label, y, color in lanes:
                spans = [(float(r['start_ms']), float(r['duration_ms']))
                         for r in selected if r['lane'] == lane]
                ax.broken_barh(spans, (y-.28, .56), facecolors=color)
            ax.set(yticks=[p[2] for p in lanes], yticklabels=[p[1] for p in lanes],
                   ylim=(-.5, 3.5), xlim=(0, limit*1.02),
                   title='Hiding ON' if hidden else 'Hiding OFF')
            ax.tick_params(labelsize=9)
            ax.grid(axis='x')
        axes[-1].set_xlabel('Time within profiled cycle [ms]')
        fig.suptitle('{} x {}, rank {}'.format(nx, nx, rank), fontsize=11)
        yield 'timeline_{}x{}_rank{}'.format(nx, nx, rank), fig, dict(
            plot='timeline', grid=[nx, nx], rank=rank, sources=[str(path)],
            note='Case-median representative cycles. Host MPI-call overlap; '
                 'profiling perturbs runtime; driver/tracing compatibility warnings apply.')


def render(rows, names, output, formats=DEFAULT_FORMATS, replace=False, prefix='', references=None, timeline=None, grids=None, single_name=None):
    configure_style();output=Path(output);metadata=[];used=set()
    jobs=figures(rows,names,references)
    if 'timeline' in names:
        if timeline is None:raise ValueError('Timeline CSV required')
        import itertools
        jobs=itertools.chain(jobs,timeline_figures(timeline,grids))
    for stem,fig,info in jobs:
        stem=single_name or prefix+stem
        if stem in used:plt.close(fig);raise ValueError('Multiple physics/protocol groups would overwrite '+stem+'; filter the campaign')
        used.add(stem)
        if any((output/(stem+'.'+ext)).exists() for ext in formats) and not replace:plt.close(fig);raise ValueError('Output exists; use --replace: '+stem)
        save_figure(fig,output,stem,formats);info['files']=[stem+'.'+ext for ext in formats]
        for source in info['sources']:info.setdefault('source_sha256',{})[source]=hashlib.sha256(Path(source).read_bytes()).hexdigest()
        metadata.append(info)
    if not metadata:raise ValueError('No applicable figures: check plot types, filters and reference measurements')
    output.mkdir(parents=True,exist_ok=True)
    return metadata


def select(rows, options):
    result=rows
    for key in ('solver','backend','ranks','threads','experiment'):
        values=options.get(key)
        if values:result=[r for r in result if r[key] in values]
    for key,fields in [('grids',('nx','ny')),('base_grids',('base_nx','base_ny'))]:
        values=options.get(key)
        if values:result=[r for r in result if tuple(r[f] for f in fields) in [tuple(v) for v in values]]
    hide=options.get('hiding')
    if hide is not None:result=[r for r in result if r['hide_communication']==hide or r['ranks']==1]
    return result


def grid_arg(s):
    parts=s.lower().split('x')
    if len(parts) not in (1,2) or any(not p.isdigit() or int(p)<1 for p in parts):
        raise argparse.ArgumentTypeError('Expected positive N or NxM')
    return (int(parts[0]),int(parts[-1]))


def reproducibility_metadata():
    import matplotlib
    files=[Path(__file__),Path(__file__).with_name('benchmark_data.py'),Path(__file__).resolve().parents[2]/'scripts/plot_style.py']
    return dict(python=platform.python_version(),matplotlib=matplotlib.__version__,
                code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',type=Path)
    parser.add_argument('--also',nargs='+',type=Path,default=[])
    parser.add_argument('--dataset',action='append',default=[],metavar='LABEL=CSV',help='Independent dataset; repeat to compare passes without pooling')
    parser.add_argument('--nodes',nargs='+',default=[],metavar='LABEL=N',help='Explicit placement metadata for named datasets')
    parser.add_argument('--serial-csv',type=Path,help='Explicit measured serial references')
    parser.add_argument('--plots',nargs='+',choices=PLOT_NAMES+tuple(ALIASES),default=['all'])
    parser.add_argument('--solvers',nargs='+',type=solver_name,choices=SOLVERS)
    parser.add_argument('--backend',choices=('cpu','gpu','both'),default='both')
    parser.add_argument('--grids',nargs='+',type=grid_arg)
    parser.add_argument('--base-grids',nargs='+',type=grid_arg)
    parser.add_argument('--ranks',nargs='+',type=int)
    parser.add_argument('--threads',nargs='+',type=int)
    parser.add_argument('--threads-per-rank',type=int)
    parser.add_argument('--experiments',nargs='+',choices=EXPERIMENTS)
    parser.add_argument('--hide-communication',choices=('off','on','both'),default='both')
    parser.add_argument('--timeline',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--formats',nargs='+',choices=('pdf','png','svg'),default=list(DEFAULT_FORMATS))
    parser.add_argument('--replace',action='store_true')
    parser.add_argument('--check-only',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.check_only:return
    try:
        rows=[]
        if args.csv:
            for path in [args.csv]+args.also:
                if path.name.startswith('profiled_') or (path.parent/'PROFILED').exists():raise ValueError('Profiled samples are excluded from performance analysis')
            rows=[dict(r,dataset='run',source=str(args.csv),additional_sources=[str(p) for p in args.also],nodes=None) for r in load([args.csv]+args.also)]
        elif args.also:raise ValueError('--also requires the positional CSV')
        nodes=dict(v.split('=',1) for v in args.nodes)
        labels={'run'} if rows else set()
        for spec in args.dataset:
            label,path=spec.split('=',1)
            if label in labels:raise ValueError('Duplicate dataset label '+label)
            labels.add(label);rows+=dataset(label,path,int(nodes[label]) if label in nodes else None)
        refs=rows+(dataset('serial reference',args.serial_csv) if args.serial_csv else [])
        chosen=select(rows,dict(solver=args.solvers,backend=None if args.backend=='both' else [args.backend],grids=args.grids,base_grids=args.base_grids,ranks=args.ranks,threads=[args.threads_per_rank] if args.threads_per_rank else args.threads,experiment=args.experiments,hiding=None if args.hide_communication=='both' else args.hide_communication=='on'))
        names=list(dict.fromkeys(p for name in args.plots for p in ALIASES.get(name,[name])))
        output=args.out or (args.csv.parent/'plots' if args.csv else Path('figures'))
        meta=render(chosen,names,output,args.formats,args.replace,references=refs,timeline=args.timeline,grids=args.grids)
        (output/'figures.json').write_text(json.dumps(dict(reproducibility=reproducibility_metadata(),figures=meta),indent=2)+'\n',encoding='utf8')
        print('Saved {} figures in {}'.format(len(meta),output))
    except (ValueError,OSError,KeyError) as error:parser.exit(1,'Error: {}\n'.format(error))

if __name__=='__main__':main()
