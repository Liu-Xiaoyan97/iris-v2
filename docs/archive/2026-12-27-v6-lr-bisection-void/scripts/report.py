"""从每个试验的原始训练和评测记录做独立复算，不导入训练代码。"""
import csv,hashlib,json,math,statistics,sys
from pathlib import Path
from copy import deepcopy
from statistics import mean
ROOT=Path(__file__).resolve().parent
D=ROOT/'evidence'
def read(path):
    return json.loads(path.read_text())
def records(folder):
    return [json.loads(i) for i in (folder/'rank0.jsonl').read_text().splitlines() if i]
def no_change(p):
    out=deepcopy(p)
    for key in ('steps','peak_lr','parameters','initial_sha256','prefix_manifest','input_tokens','supervised_tokens','optimizer_state_count'):
        out.pop(key)
    for key in ('n_layer','num_hidden_layers','transformers_version'):
        out['config'].pop(key)
    out['optimizer'].pop('learning_rate')
    return out
def sha(b): return hashlib.sha256(b).hexdigest()
def prefix(n):
    f,r=divmod(n*256,1000)
    entries=[f'train/part-{i:06d}.parquet:1000' for i in range(f)]+[f'train/part-{f:06d}.parquet:{r}']
    return sha('\n'.join(entries).encode())
def intidx(row):
    h,e,c,p=row
    return (4*h+2*e+2*c+6*p-500)/9
def metric(name):
    folder=D/name
    historical=read(D/'gen7/run.json')['policy']
    old=records(D/'gen7')
    run=read(folder/'run.json')
    p=run['policy']
    steps=p['steps']
    lr=p['peak_lr']
    assert historical['peak_lr']==0.002 and p['warmup_steps']==25
    assert no_change(p)==no_change(historical),name
    assert p['optimizer']['learning_rate']==lr
    if steps<=954: assert p['prefix_manifest']==prefix(steps)
    else:
        proof=read(ROOT/('verified-1b.json' if steps==3815 else 'verified-3b.json'))
        assert p['prefix_manifest']==proof['budgets'][str(steps)]['prefix_manifest']
        assert proof['duplicate_count']==0 and not any(proof['eval_matches'].values())
    ref=read(D/('lr20' if steps==220 else 'gen7')/'run.json')['policy']
    for k in ('initial_sha256','parameters','optimizer_state_count'):
        assert p[k]==ref[k],k
    assert p['config']['n_layer']==p['config']['num_hidden_layers']==(12 if steps==220 else 34)
    assert p['input_tokens']==steps*256*1024 and p['supervised_tokens']==steps*256*1023
    assert not run['resume'] and run['start_step']==0
    r=records(folder)
    assert len(r)==steps and read(folder/'result.json')['last']==r[-1]
    low=.03*lr
    ema=None
    for j,row in enumerate(r):
        n=row['raw_grad_norm']
        ema=n if j==0 else .9*ema+.1*n
        clip=5.0 if j<25 else max(1.,min(5.,2*ema))
        lrj=low+(lr-low)*(j+1)/25 if j<25 else low+.5*(lr-low)*(1+math.cos((j-25)/(steps-25)*math.pi))
        assert row['clip_threshold']==clip and row['grad_norm_ema']==ema,(name,j+1)
        assert math.isclose(row['lr'],lrj,rel_tol=2e-14) and row['group_lrs']==[2*row['lr'],2*row['lr'],row['lr'],row['lr']]
        assert row['rank_global_start']==j*256 and row['rank_global_end_exclusive']==(j+1)*256
        assert row['step']==row['optimizer_successful_steps']==j+1 and row['micro_plan']==[32]*8
        assert row['input_tokens']==(j+1)*262144 and row['global_valid_tokens']==256*1023
        assert all(row[k] for k in ('grads_finite','parameters_finite','optimizer_finite','sampled_parameter_updated'))
        assert not row['optimizer_step_skipped'] and math.isfinite(row['loss'])
        assert row['precision']=='bf16_amp' and row['loss_scale']==1 and all(row[k]=='torch.float32' for k in ('weight_dtype','gradient_dtype','optimizer_state_dtype'))
        if j<len(old): assert row['rank_input_sha256']==old[j]['rank_input_sha256'],j
    def digest(field):
        return sha('\n'.join(str(t[field]) for t in r).encode())
    peak=max(r,key=lambda x:x['raw_grad_norm'])
    result=read(folder/'result.json')
    m=dict(name=name,host=int((folder/'host').read_text()),steps=steps,lr=lr,params=p['parameters'],
        last20=mean(t['loss'] for t in r[-20:]),norm_max=peak['raw_grad_norm'],peak_step=peak['step'],
        clipped_25=sum(t['raw_grad_norm']>t['clip_threshold'] for t in r[:25]),clipped=sum(t['raw_grad_norm']>t['clip_threshold'] for t in r),
        clip_errors=0,seconds=result['elapsed_s'],tok_s=result['tokens_per_s'],peak_gib=max(t['allocated_peak_GiB'] for t in r),
        init=p['initial_sha256'],manifest=p['prefix_manifest'],inputs=digest('rank_input_sha256'),loss_digest=digest('loss'),
        clip_digest=digest('clip_threshold'),grad_digest=digest('raw_grad_norm'))
    for ds,label,units,targets,bs in [('wikitext','wiki',241335,272031,4),('slim','slim',2046000,2046000,4),('lambada','lamb',5153,6573,32)]:
        v=read(folder/(ds+'-eval.json'))
        assert (v['denominator'],v['targets'],v['batch_size'],v['parameters'])==(units,targets,bs,p['parameters'])
        assert v['protocol']==read(D/'gen7'/(ds+'-eval.json'))['protocol'],ds
        assert math.isclose(math.exp(-math.fsum(v['log_likelihood'])/units),v['ppl'],rel_tol=1e-9)
        m[label]=v['ppl']
        if ds=='lambada':
            assert sum(v['correct'])==v['correct_count']
            m['lamb_acc']=v['acc_pct']
        elif ds=='slim':
            assert len(v['log_likelihood'])==2000 and set(v['counts'])=={1023}
            m['nll']=-math.fsum(v['log_likelihood'])/units
    mri=read(folder/'deep-mri.json')
    assert mri['params']==p['parameters']
    dp=mri['depth_profile']
    assert len(dp)==p['config']['n_layer']
    m.update(needle=mri['needle']['d~2020']['acc'],margin=mri['needle']['d~2020']['margin'],overwrite=mri['wiki']['overwrite']['acc'],
             rms_lo=min(x['h_out_rms'] for x in dp),rms_hi=max(x['h_out_rms'] for x in dp))
    for k in ('res_xm','res_xf','res_ffn','res_hist','res_out'):
        m[k]=mri['scalar_summary'][k]['mean']
        assert abs(m[k]-mean(s[k] for s in dp))<=.00011
    files=[f for f in folder.rglob('results_*.json') if read(f)['config']['model_dtype']=='torch.bfloat16']
    assert len(files)==1,(name,files)
    q=read(files[0]); cols=['hellaswag','arc_easy','arc_challenge','piqa']
    assert [q['n-samples'][k]['effective'] for k in cols]==[10042,2376,1172,1838]
    assert set(q['n-shot'].values())=={0} and str(q['config']['batch_size'])=='32' and q['config']['model_dtype']=='torch.bfloat16'
    assert q['config']['model_num_parameters']==m['params']
    for key in ['acc_norm','acc']:
        scores=[100*q['results'][k][key+',none'] for k in cols]
        m.update({f'{k}_{key}':v for k,v in zip(cols,scores)})
        m['index_'+key]=intidx(scores)
    return m

if __name__=='__main__':
    names=sys.argv[1:] or sorted([f.name for f in D.iterdir() if any(read(x)['config']['model_dtype']=='torch.bfloat16' for x in f.rglob('results_*.json'))])
    ms=[metric(n) for n in names]
    ms.sort(key=lambda m:(m['steps'],m['lr'],m['name']))
    for t in ms:
        print(t['name'],*(f"{k}={t[k]:.5g}" for k in ('lr','last20','norm_max','clipped','wiki','slim','lamb','lamb_acc','needle','index_acc_norm','index_acc')),t['loss_digest'][:10])
        assert len({m['inputs'] for m in ms if m['steps']==t['steps']})==1
    if not sys.argv[1:]:
        with (ROOT/'metrics.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=ms[0].keys(),lineterminator='\n')
            wr.writeheader();wr.writerows(ms)
