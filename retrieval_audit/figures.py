"""Generate plots from non-identifying counts. Usage: python -B figures.py output-directory"""
import sys,csv,statistics as stats
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
H=Path(__file__).resolve().parent
dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
ink='#182D3D';muted='#4A6472';grid='#D8E1E3';colors=['#145784','#AC4727']
mpl.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.edgecolor':grid,'axes.labelcolor':muted,'axes.titlepad':8,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.titleweight':'bold','axes.titlesize':10,'text.color':ink,'xtick.color':muted,'ytick.color':ink,'pdf.fonttype':42,'axes.linewidth':.8})
def data(name):
    with (H/'tables'/(name+'.csv')).open(encoding='utf-8-sig') as f:return [r for r in csv.DictReader(f) if r['encoder']=='mp' and r['model']=='7B']
def save(fig,i):
    fig.savefig(dest/('Fig%d.pdf'%i),bbox_inches='tight',pad_inches=.03,metadata={'Author':None,'Creator':'Matplotlib','CreationDate':None})
    plt.close(fig)
def legend(fig,marker,anchor):
    items=[Line2D([],[],color=c,marker=m,ms=6,lw=0 if marker else 2.3,label=s) for c,m,s in zip(colors,('o','D') if marker else ('',''),('Full query','Body only'))]
    fig.legend(handles=items,loc='lower center',frameon=False,ncol=2,bbox_to_anchor=anchor)
def fig1():
    import gzip,json
    pools=[[],[]]
    for s in range(12):
        root=H/'trial'/'outputs'
        a,b=[json.loads(gzip.decompress((root/(g+'_T%d.json.gz'%s)).read_bytes())) for g in ('mp','writer')]
        for i,(h,_) in enumerate(b['base']):
            if i>=200 and h!=b['gold'][i]:continue
            pools[int(i>=200)].append([a['routes'][mode][i][1][0] for mode in ['full','body']])
    fig,axs=plt.subplots(1,2,figsize=(7.14,3.15),sharey=True)
    fig.subplots_adjust(left=.085,right=.982,bottom=.27,top=.88,wspace=.18)
    for j,(ax,rows) in enumerate(zip(axs,pools)):
        ax.set_title(['a   Update probes','b   Previously correct answers'][j],loc='left')
        ax.set_xlim(.35,1.0);ax.set_ylim(-1,105)
        ax.set_xticks([.4,.5,.6,.7,.8,.9,1.0])
        ax.set_yticks(range(0,101,20));ax.tick_params(length=0,pad=4)
        ax.set_axisbelow(True);ax.grid(axis='y',color=grid,lw=.6)
        ax.axvspan(.754,.800,color='#F0DFBF',alpha=.85,lw=0,zorder=1)
        for i,c in enumerate(colors):
            x=sorted(q[i] for q in rows)
            ax.step([0]+x+[1.001],[100]+[100*(len(rows)-k)/len(rows) for k in range(len(rows))]+[0],where='pre',color=c,lw=1.8,zorder=3)
        ax.set_xlabel('Minimum similarity for admission')
    axs[0].set_ylabel('Requests admitted (%)')
    legend(fig,False,(.52,-.03));save(fig,1)
def fig2():
    fig,axs=plt.subplots(1,2,figsize=(7.10,3.90))
    fig.subplots_adjust(left=.085,right=.964,top=.90,bottom=.23,wspace=.17)
    rows=data('paired')
    for j,ax in enumerate(axs):
        rr=[r for r in rows if r['task']==('D' if j else 'A')]
        assert len(rr)==12
        xy=[[100*int(r['change_'+v])/int(r['n']) for v in ('full','body')] for r in rr]
        xy.append(list(map(stats.mean,zip(*xy))))
        ax.set_title(['a   Change in update accuracy','b   Additional damage'][j],loc='left')
        ax.axhspan(11.66,12.75,color='#EAF1F2',lw=0)
        ax.set_yticks(range(13),[r['stream'] for r in rr]+['Mean'] if j==0 else ['']*13)
        for i,xx in enumerate(xy):
            ax.plot(xx,[i,i],color=muted if i==12 else '#91A6AE',lw=1.6 if i==12 else 1.0,zorder=2)
            for l,(v,c,m) in enumerate(zip(xx,colors,['o','D'])):
                ax.scatter(v,i,s=((88 if l==0 else 18) if xx[0]==xx[1] else (40 if l==0 else 26))*(1.3 if i==12 else 1),marker=m,c=c,edgecolor='white',linewidth=.5,zorder=3)
        ax.set_ylim(12.8,-.6);ax.tick_params(length=0,pad=4)
        ax.set_axisbelow(True);ax.grid(axis='x',color=grid,lw=.6)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel('Percentage points')
    legend(fig,True,(.52,-.005));save(fig,2)
if __name__=='__main__':fig1();fig2()
