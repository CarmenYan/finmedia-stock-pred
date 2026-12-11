"""Descriptive EDA of the frozen shared AAPL/JNJ dataset. No model fitting."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN = '20261206_neutral_no_news'
EDA_RUN = '20261206_neutral_no_news'
SYMBOLS = ['AAPL', 'JNJ']
FEATURES = ['close_lag_1', 'close_lag_2', 'close_lag_3', 'negative', 'neutral', 'positive']
COLORS = {'AAPL': '#237d7d', 'JNJ': '#bf7a4c'}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def analyze(root, output_dir, figure_dir, *, run_dir=None):
    root, output_dir, figure_dir = map(Path, [root, output_dir, figure_dir])
    root = root.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    run = root / 'results' / 'rf_lr_8020_joyce' / RUN if run_dir is None else (root / run_dir).resolve()
    run_reference = run.relative_to(root) if run.is_relative_to(root) else Path('run') / run.name
    plan_path = run / 'plan.json'
    plan = json.loads(plan_path.read_text())
    news_columns = FEATURES[3:]
    encoding = plan.get('no_news_encoding', {'mode': 'zero', 'columns': news_columns, 'values': [0, 0, 0]})
    if encoding['columns'] != news_columns or encoding['values'] not in ([0, 0, 0], [0, 1, 0]):
        raise ValueError('Unknown empty-news encoding in the RF/LR plan.')
    source_path = root / plan['feature_file']
    assert digest(source_path) == plan['feature_file_sha256'], 'Shared data changed since the RF/LR run.'
    hashes = {str(source_path.relative_to(root)): digest(source_path), str(run_reference / 'plan.json'): digest(plan_path)}
    for part, wanted in plan['data_hashes'].items():
        path = run / part
        assert digest(path) == wanted, f'Frozen partition changed: {part}'
        hashes[str(run_reference / part)] = wanted
    meta_path = root / 'data/processed/preprocessing_summary.json'
    metadata = json.loads(meta_path.read_text())
    hashes[str(meta_path.relative_to(root))] = digest(meta_path)
    full = pd.read_parquet(source_path).sort_values(['symbol', 'date']).copy()
    assert set(full['symbol']) == set(SYMBOLS)
    assert not full.duplicated(['symbol', 'date']).any()
    full['next_close'] = full.groupby('symbol')['close'].shift(-1)
    full['next_return'] = full['next_close'].div(full['close']).sub(1)
    known = full['target'].notna()
    assert (full.loc[known, 'next_return'].gt(0).astype(int).to_numpy() == full.loc[known, 'target'].to_numpy()).all()
    eligible = full.loc[full['model_eligible']].copy()
    assert eligible.groupby('symbol').size().to_dict() == {'AAPL': 1702, 'JNJ': 1702}
    assert np.isfinite(eligible[FEATURES].to_numpy()).all()
    assert eligible['no_news'].eq(eligible['news_count'].eq(0).astype(int)).all()
    assert eligible.loc[eligible['no_news'].eq(1), ['negative','neutral','positive']].eq(0).all().all()
    sums = eligible.loc[eligible['no_news'].eq(0), ['negative','neutral','positive']].sum(axis=1)
    assert np.allclose(sums, 1, atol=2e-6)
    dev_frozen = pd.read_parquet(run / 'data/development.parquet')
    dev = full.merge(dev_frozen[['symbol','date']], on=['symbol','date'], how='inner', validate='one_to_one')
    dev.loc[dev['no_news'].eq(1), news_columns] = encoding['values']
    check = dev.merge(dev_frozen, on=['symbol','date'], suffixes=('_derived','_frozen'), validate='one_to_one')
    for c in FEATURES + ['target']:
        assert np.array_equal(check[c+'_derived'].to_numpy(), check[c+'_frozen'].to_numpy()), c
    assert dev.groupby('symbol').size().to_dict() == {'AAPL': 1360, 'JNJ': 1360}
    assert dev['date'].min() == pd.Timestamp('2020-01-07')
    assert dev['date'].max() == pd.Timestamp('2025-06-04')
    assert dev['label_time'].max() < pd.Timestamp('2025-06-06 21:00:00Z')
    assert dev['next_return'].notna().all()
    dev['net_sentiment'] = dev['positive'] - dev['negative']
    dev['sentiment_group'] = dev[['negative','neutral','positive']].idxmax(axis=1)
    dev.loc[dev['no_news'].eq(1), 'sentiment_group'] = 'no retrieved news'

    quality = []
    for symbol, x in full.groupby('symbol', sort=True):
        model = x.loc[x['model_eligible']]
        quality.append({'symbol':symbol, 'source_price_rows':len(x), 'eligible_model_rows':len(model),
            'lag_warmup_rows':int(x[FEATURES[:3]].isna().any(axis=1).sum()),
            'missing_next_label_rows':int(x['target'].isna().sum()),
            'outside_common_news_window':int((~x['common_news_window']).sum()),
            'excluded_rows_union':int((~x['model_eligible']).sum()),
            'eligible_missing_feature_values':int(model[FEATURES].isna().sum().sum()),
            'duplicate_symbol_dates':int(x.duplicated(['symbol','date']).sum()),
            'model_start':str(model['date'].min().date()), 'model_end':str(model['date'].max().date())})
    quality = pd.DataFrame(quality)
    target = dev.groupby('symbol')['target'].agg(n='size',up_days='sum').reset_index()
    target['nonup_days'] = target['n'] - target['up_days']
    target['up_pct'] = target['up_days'].div(target['n'])*100
    target['nonup_pct'] = 100-target['up_pct']
    returns = dev.groupby('symbol')['next_return'].agg(n='size', mean='mean', median='median', std='std', minimum='min', maximum='max').reset_index()
    for q in [.01,.05,.25,.75,.95,.99]:
        returns[f'q{q:.2f}'] = returns['symbol'].map(dev.groupby('symbol')['next_return'].quantile(q))
    coverage_rows=[]
    for scope, data in [('development',dev),('eligible_archive',eligible)]:
        for symbol,x in data.groupby('symbol'):
            coverage_rows.append({'scope':scope,'symbol':symbol,'windows':len(x),'assigned_ticker_news_records':int(x['news_count'].sum()),
                'windows_with_news':int(x['news_count'].gt(0).sum()),'zero_record_windows':int(x['news_count'].eq(0).sum()),
                'news_coverage_pct':float(x['news_count'].gt(0).mean()*100), 'zero_record_pct':float(x['news_count'].eq(0).mean()*100),
                'mean_records_per_window':float(x['news_count'].mean()),'median_records_per_window':float(x['news_count'].median()),
                'max_records_per_window':int(x['news_count'].max()),'start':str(x['date'].min().date()),'end':str(x['date'].max().date())})
    coverage=pd.DataFrame(coverage_rows)
    annual=eligible.assign(year=eligible['date'].dt.year).groupby(['symbol','year']).agg(
        windows=('date','size'), assigned_ticker_news_records=('news_count','sum'),
        windows_with_news=('news_count',lambda s:int(s.gt(0).sum()))).reset_index()
    annual['coverage_pct']=annual['windows_with_news']/annual['windows']*100
    relation=[]
    for symbol,x in dev.groupby('symbol'):
        news=x.loc[x['news_count'].gt(0)]
        relation.append({'symbol':symbol,'news_windows':len(news),
            'pearson_net_sentiment_next_return':float(news['net_sentiment'].corr(news['next_return'])),
            'spearman_net_sentiment_next_return':float(news['net_sentiment'].corr(news['next_return'],method='spearman')),
            'pearson_news_count_absolute_next_return':float(x['news_count'].corr(x['next_return'].abs()))})
    relation=pd.DataFrame(relation)
    groups=dev.groupby(['symbol','sentiment_group']).agg(n=('date','size'),up_days=('target','sum'),
        mean_next_return=('next_return','mean'),median_next_return=('next_return','median'),std_next_return=('next_return','std')).reset_index()
    groups['up_pct']=groups['up_days']/groups['n']*100
    correlation=pd.concat({s:x[FEATURES].corr() for s,x in dev.groupby('symbol')}, names=['symbol','feature'])
    tables={'data_quality':quality,'development_target_balance':target,'development_return_summary':returns,
        'news_coverage':coverage,'news_coverage_by_year':annual,'development_associations':relation,
        'development_sentiment_groups':groups,'development_feature_correlations':correlation.reset_index()}
    for name,frame in tables.items(): frame.to_csv(output_dir/f'{name}.csv',index=False)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':14,'axes.labelsize':12,
        'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    figures={}
    def save(fig, name):
        path=figure_dir/f'{name}.png'
        fig.savefig(path,dpi=300,bbox_inches='tight')
        plt.close(fig)
        figures[name]=path
    fig,ax=plt.subplots(figsize=(11,4.8))
    for symbol,x in dev.groupby('symbol'):
        ax.plot(x['date'],x['close']/x['close'].iloc[0]*100,label=symbol,color=COLORS[symbol],linewidth=1.4)
    ax.set(title='Archived closing prices, development period',ylabel='Close indexed to 100 on Jan 7, 2020',xlabel='Trading date')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout();save(fig,'01_development_indexed_prices')
    edges=np.linspace(dev['next_return'].min()*100,dev['next_return'].max()*100,51)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharex=True,sharey=True)
    for ax,symbol in zip(axes,SYMBOLS):
        x=dev.loc[dev['symbol'].eq(symbol),'next_return']*100
        ax.hist(x,bins=edges,color=COLORS[symbol],alpha=.85,weights=np.ones(len(x))/len(x)*100)
        ax.axvline(0,color='#555555',linewidth=.8);ax.set(title=symbol,xlabel='Next trading close-to-close return (%)');ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Development dates (%)');fig.suptitle('Development return distributions, 1,360 dates per stock');fig.tight_layout();save(fig,'02_development_returns')
    fig,ax=plt.subplots(figsize=(10,4.6)); y=np.arange(2)
    non=target.set_index('symbol').loc[SYMBOLS,'nonup_pct'].to_numpy();up=100-non
    ax.barh(y,non,color='#8e9ca1',label='Lower or unchanged (0)');ax.barh(y,up,left=non,color='#237d7d',label='Higher (1)')
    for k,s in enumerate(SYMBOLS):
        row=target.set_index('symbol').loc[s]
        ax.text(non[k]/2,k,f"{int(row['nonup_days'])}\n{non[k]:.2f}%",ha='center',va='center',color='white',fontsize=13)
        ax.text(non[k]+up[k]/2,k,f"{int(row['up_days'])}\n{up[k]:.2f}%",ha='center',va='center',color='white',fontsize=13)
    ax.set(yticks=y,yticklabels=SYMBOLS,xlim=(0,100),xlabel='Development dates (%)',title='Next-day target balance in development')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False);fig.tight_layout();save(fig,'03_development_target_balance')
    fig,ax=plt.subplots(figsize=(11,4.7))
    for s,x in annual.groupby('symbol'):
        ax.plot(x['year'],x['coverage_pct'],marker='o',linewidth=2.2,color=COLORS[s],label=s)
    ax.set(xticks=sorted(annual['year'].unique()),xticklabels=[str(y)+('*' if y==2026 else '') for y in sorted(annual['year'].unique())],
        ylim=(0,105),ylabel='Windows with retrieved news (%)',xlabel='Year',title='Retrieved news coverage across eligible archive windows')
    ax.grid(axis='y',alpha=.2);ax.legend(frameon=False)
    fig.text(.12,.005,'1,702 windows per stock. 2020 starts January 7. 2026* ends October 14.\nRates describe this archive, not all market news.',fontsize=11)
    fig.tight_layout(rect=(0,.09,1,1));save(fig,'04_archive_news_coverage')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for ax,s in zip(axes,SYMBOLS):
        x=dev.loc[dev['symbol'].eq(s),'news_count'];bins=[-.5,.5,1.5,3.5,9.5,29.5,99.5,max(100.5,float(x.max())+.5)]
        counts=np.histogram(x,bins=bins)[0]/len(x)*100
        ax.bar(np.arange(7),counts,color=COLORS[s]);ax.set(title=s,xticks=np.arange(7),xticklabels=['0','1','2–3','4–9','10–29','30–99','100+'],xlabel='Retrieved records per window')
    axes[0].set_ylabel('Development windows (%)');fig.suptitle('News frequency in development');fig.tight_layout();save(fig,'05_development_news_counts')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharex=True,sharey=True)
    for ax,s in zip(axes,SYMBOLS):
        x=dev.loc[dev['symbol'].eq(s)&dev['news_count'].gt(0),'net_sentiment']
        ax.hist(x,bins=np.linspace(-1,1,26),weights=np.ones(len(x))/len(x)*100,color=COLORS[s]);ax.set(title=f'{s}, n={len(x):,}',xlabel='Mean positive probability − mean negative probability')
    axes[0].set_ylabel('News windows (%)');fig.suptitle('Daily FinBERT score, development news windows only');fig.tight_layout();save(fig,'06_development_net_sentiment')
    order=['negative','neutral','positive','no retrieved news']
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.1),sharey=True)
    for ax,s in zip(axes,SYMBOLS):
        x=dev.loc[dev['symbol'].eq(s)]; labels=[]
        for k,g in enumerate(order):
            values=x.loc[x['sentiment_group'].eq(g),'next_return']*100;labels.append(g.replace('no retrieved news','No retrieved\nnews')+f'\n(n={len(values)})')
            if len(values)>1:
                ax.boxplot([values],positions=[k],widths=.6,showfliers=True,patch_artist=True,
                    boxprops={'facecolor':COLORS[s],'alpha':.55},medianprops={'color':'#172d36','linewidth':1.5},
                    flierprops={'markersize':2,'markeredgecolor':COLORS[s],'alpha':.5})
            elif len(values)==1: ax.plot(k,values.iloc[0],'o',color=COLORS[s],markersize=6)
        ax.axhline(0,color='#555555',linestyle='--',linewidth=.8);ax.set(title=s,xticks=np.arange(4),xticklabels=labels,xlabel='Largest daily mean FinBERT probability')
    axes[0].set_ylabel('Next trading close-to-close return (%)');fig.suptitle('Sentiment groups and next-day returns in development')
    fig.text(.1,.005,'Box: quartiles and median. Whiskers: 1.5 IQR. Points: outliers. AAPL no-news has one observation.',fontsize=10.5)
    fig.tight_layout(rect=(0,.055,1,1));save(fig,'07_development_sentiment_returns')
    fig,axes=plt.subplots(1,2,figsize=(12.5,5.5))
    names=['Lag 1','Lag 2','Lag 3','Negative','Neutral','Positive']
    for ax,s in zip(axes,SYMBOLS):
        corr=dev.loc[dev['symbol'].eq(s),FEATURES].corr().to_numpy();im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)
        ax.set(title=s,xticks=np.arange(6),yticks=np.arange(6),xticklabels=names,yticklabels=names);ax.tick_params(axis='x',rotation=45)
        for i in range(6):
            for k in range(6): ax.text(k,i,f'{corr[i,k]:.2f}',ha='center',va='center',fontsize=10,color='white' if abs(corr[i,k])>.6 else '#152b35')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.8,label='Pearson correlation');fig.suptitle('Feature dependence in development')
    fig.subplots_adjust(bottom=.2,top=.88,wspace=.36,right=.86);save(fig,'08_development_feature_dependence')
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[1,1.05]})
    ax=axes[0]
    for k,s in enumerate(SYMBOLS):
        row=target.set_index('symbol').loc[s];a=float(row['nonup_pct']);b=float(row['up_pct'])
        ax.barh(k,a,color='#8e9ca1');ax.barh(k,b,left=a,color='#237d7d');ax.text(a/2,k,f'{a:.2f}%',ha='center',va='center',color='white',fontsize=15);ax.text(a+b/2,k,f'{b:.2f}%',ha='center',va='center',color='white',fontsize=15)
    ax.set(yticks=[0,1],yticklabels=SYMBOLS,xlim=(0,100),xlabel='Dates (%)',title='Target balance');ax.tick_params(labelsize=14)
    ax.text(.5,-.24,'Gray: lower or unchanged   Teal: higher',ha='center',transform=ax.transAxes,fontsize=12)
    ax=axes[1]
    for k,s in enumerate(SYMBOLS):
        values=dev.loc[dev['symbol'].eq(s),'next_return']*100
        ax.boxplot([values],positions=[k],widths=.55,patch_artist=True,boxprops={'facecolor':COLORS[s],'alpha':.7},medianprops={'color':'#152b35'},flierprops={'markersize':3,'markeredgecolor':COLORS[s],'alpha':.5})
    ax.axhline(0,color='#555555',linestyle='--',linewidth=.8);ax.set(xticks=[0,1],xticklabels=SYMBOLS,ylabel='Next-day return (%)',title='Daily return distributions');ax.tick_params(labelsize=14)
    fig.suptitle('Development data: 1,360 dates per stock',fontsize=17);fig.tight_layout(rect=(0,.03,1,1));save(fig,'09_recap_development')

    summary={'scope':'Final unified AAPL/JNJ snapshot, matched to frozen 341-date RF/LR run. Outcome-linked EDA uses development rows only.',
        'development_start':str(dev['date'].min().date()),'development_end':str(dev['date'].max().date()),
        'model_dates_per_stock':1702,'development_dates_per_stock':1360,
        'news_record_unit':'Assigned ticker-news records per trading-cutoff window, not globally unique articles.',
        'sentiment':'Observed-news sentiment averages article probabilities. The shared snapshot stores three zeros for empty windows. The RF/LR input view applies the encoding from the run plan.',
        'no_news_encoding':encoding,
        'cutoff':'17:00 America/New_York; previous cutoff exclusive, current cutoff inclusive. Weekend news moves to next trading window.',
        'limitations':['Archive completeness is unverified. A zero count does not prove that no news existed.',
            'Legacy FinBERT article association and historical revisions are not fully verified.',
            'Descriptive correlations and overlapping groups do not establish causal effects, statistical significance, or a forecasting limit.',
            'This EDA follows earlier test exposure. It makes no changes to saved RF/LR models, hyperparameters, thresholds or scores.'],
        'input_hashes':hashes,'analysis_script_sha256':digest(__file__),'python':platform.python_version(),'packages':{'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__},
        'tables':{k:json.loads(v.to_json(orient='records',date_format='iso')) for k,v in tables.items() if k!='development_feature_correlations'},
        'figure_names':list(figures)}
    (output_dir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    from PIL import Image
    figure_checks=[]
    for name,path in figures.items():
        with Image.open(path) as im: figure_checks.append({'name':name,'pixels':list(im.size),'dpi':list(im.info.get('dpi',[])),'sha256':digest(path)})
    (output_dir/'figure_checks.json').write_text(json.dumps(figure_checks,indent=2))
    (output_dir/'manifest.json').write_text(json.dumps({'input_hashes':hashes,'outputs':{str(p.name):digest(p) for p in output_dir.glob('*.csv')},'model_fit_calls':0,'test_outcome_analyses':0},indent=2))
    assert digest(source_path)==plan['feature_file_sha256']
    return {'full':full,'eligible':eligible,'development':dev,'tables':tables,'figures':figures,'summary':summary}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--figure-dir',type=Path,required=True)
    parser.add_argument('--run-dir', type=Path, help='Read partitions from a new RF/LR run.')
    args=parser.parse_args()
    result=analyze(args.project_root,args.output_dir,args.figure_dir,run_dir=args.run_dir)
    print(json.dumps({'stocks':SYMBOLS,'model_dates_per_stock':1702,'development_dates_per_stock':1360,'figures':len(result['figures']),'model_fit_calls':0}))
