"""只读复算进度及异常，阈值仅供观测。"""
import hashlib,json,math,statistics,sys
from pathlib import Path
def show(d):
    p=json.loads((d/'run.json').read_text())['policy']
    assert p['warmup_steps']==25 and p['optimizer']['weight_decay']==.1 and p['seed']==2027
    assert p['hidden_lr_multiplier']==2 and p['min_lr_ratio']==.03 and p['effective_batch']==256
    assert p['source']['training/engine.py']=='19df701d6d88e4d225523958f53579dcb5232950f315dd8621fd321eb4bd01ea'
    trace=(d/'rank0.jsonl').read_bytes()
    rs=[json.loads(i) for i in trace.splitlines(keepends=True) if i.endswith(b'\n')]
    if not rs:
        print(d.name,'预热准备');return
    spike=[];jump=[];ema=None;digest=hashlib.sha256()
    for j,r in enumerate(rs):
        g=r['raw_grad_norm']
        ema=g if j==0 else .9*ema+.1*g
        clip=5.0 if j<25 else min(5.,max(1.,2*ema))
        assert ema==r['grad_norm_ema'] and clip==r['clip_threshold'],(d.name,j,'ema or clip')
        assert r['step']==j+1 and r['rank_global_start']==j*256 and r['rank_global_end_exclusive']==(j+1)*256
        assert all(r[k] for k in ('grads_finite','parameters_finite','optimizer_finite','sampled_parameter_updated'))
        assert r['optimizer_successful_steps']==r['step'] and not r['optimizer_step_skipped'] and math.isfinite(r['loss'])
        digest.update(bytes.fromhex(r['rank_input_sha256']))
        if j>=25 and g>=3*ema:spike.append(j+1)
        if j>=25 and r['loss']>=.5+statistics.median(t['loss'] for t in rs[j-20:j]):jump.append(j+1)
    def describe(values):return str(len(values))+'@'+','.join(map(str,values[-4:]))
    peak=max(rs,key=lambda row:row['raw_grad_norm'])
    n=len(rs);speed=n*262144/sum(r['seconds'] for r in rs)
    print(d.name,f"{n}/{p['steps']} LR={p['peak_lr']:.6g} L20={statistics.mean(t['loss'] for t in rs[-20:]):.5f} max={peak['raw_grad_norm']:.4f}@{peak['step']} clip={sum(t['raw_grad_norm']>t['clip_threshold'] for t in rs)} spikes={describe(spike)} jumps={describe(jump)} tok/s={speed:.0f} ETA={(p['steps']-n)*262144/speed/60:.1f}min inputs={digest.hexdigest()[:12]}")
if __name__=='__main__':
    for n in sys.argv[1:]:show(Path(__file__).resolve().parent/n)
