from schedule import *
def main():
 rows=[]; waves=[];savings=[];matches=[]
 for f,k in jobs_all():
  fn=name(f,k);z=dict(np.load(Path('cache',fn)));r=z['r0'];t=z['truth'];y=z['inst'];n=len(t)
  group='main' if f in families else ('varying' if f in ['tilt','bent'] else 'flat')
  h=[group,f,k];sel,wave=plan(z,k)
  useful=(t!=r)&(t==z['r1']);risk=(t==r)&(t!=z['r1'])
  for i in range(wave.max()+1):
   q=wave==i
   waves.append(h+[i,int(q.sum()),int(useful[q].sum()),int(risk[q].sum()),int((t[q]==2).sum()),int((t[q]==1).sum()),int((t[q]==3).sum())])
  path=Path('pred',fn)
  if not path.exists():continue
  p=dict(np.load(path));assert np.array_equal(p['wave'],wave)
  i=np.repeat(np.arange(n),16);j=z['near'].ravel();mixed=t[i]!=t[j];same=y[i]==y[j]
  for tag,q in sel.items():
   assert np.array_equal(p[tag+'_sel'],q)
   v=p[tag+'_dim'];lab=p[tag+'_lab'];c=metrics(lab,y,v,t)
   a=lab[i]==lab[j];raw=np.where(q,z['r1'],r)
   extra=q&~sel['first'];w=tag if not tag.startswith('random') else 'random'
   rows.append(h+[w,tag,n,q.sum(),extra.sum(),z['nrays'][q].sum(),z['steps'][q].sum(),z['ms'][q].sum(),float(p[tag+'_ms']),c['dim_macro_f1'],c['ari_foreground'],c['line_iou'],a[mixed].mean() if mixed.any() else np.nan,a[same].mean(),(v!=t).sum(),(raw!=t).sum(),(t==2).sum(),((v==2)&(t==2)).sum(),((v!=1)&(t==1)).sum(),((v!=3)&(t==3)).sum(),((v==t)&(p['first_dim']!=t)).sum(),((v!=t)&(p['first_dim']==t)).sum(),(v!=p['all_dim']).sum(),(lab!=p['all_lab']).sum(),int(np.array_equal(v,p['all_dim']) and np.array_equal(lab,p['all_lab'])),(useful&extra).sum(),(risk&extra).sum()])
  for tag in ['active','all']:
   lp=Path('live',tag+'_'+fn)
   if lp.exists():
    u=dict(np.load(lp)); assert np.array_equal(u['lab'],p[tag+'_lab']) and np.array_equal(u['dim'],p[tag+'_dim'])
    matches.append(h+[tag])
 df=pd.DataFrame(rows,columns='group family seed method run n origins extra rays steps trace_ms final_ms F1 ARI lineIoU merge retained errors raw_errors n2 correct2 wrong1 wrong3 fixed_vs_first lost_vs_first dim_diff_all lab_diff_all exact_all extra_fixed_raw extra_lost_raw'.split())
 df.to_csv('per_run.csv',index=False)
 w=pd.DataFrame(waves,columns='group family seed wave n good bad n2 n1 n3'.split());w.to_csv('waves.csv',index=False)
 w.groupby(['family','wave'])[['n','good','bad','n2','n1','n3']].sum().to_csv('wave_totals.csv')
 keys=['group','family','seed','method'];cases=df.groupby(keys)[list(df.columns[5:])].mean().reset_index();cases.to_csv('cases.csv',index=False)
 for title,cols in [('families',['family','method']),('groups',['group','method']),('overall',['method'])]:
  g=cases.groupby(cols);avg=['F1','ARI','lineIoU','merge','retained']
  b=g[avg].mean().join(g[[name for name in cases.columns[4:] if name not in avg]].sum());b['scenes']=g.size();b['recall2']=b.correct2/b.n2;b['share']=b.origins/b.n;b.to_csv(title+'.csv')
 print('scene files',len(df)//12,'live',len(matches))
 print(pd.read_csv('families.csv').query("method in ['frozen','first','active','all','random','scale','boundary']")[['family','method','origins','correct2','errors','wrong3','F1','ARI','merge','exact_all']].round(4).to_string(index=False))
if __name__=='__main__':main()
