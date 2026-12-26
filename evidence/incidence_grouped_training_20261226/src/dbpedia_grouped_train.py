#!/usr/bin/env python3
import argparse, hashlib, json, os, re, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

def word_tokens(text): return TOKEN_RE.findall(text.lower())
def document_keys(words, order=4):
    words=np.asarray(words,dtype='<u4'); parts=[]
    for n in range(1,min(order,len(words))+1):
        p=np.zeros((len(words)-n+1,order),dtype='<u4')
        for j in range(n): p[:,j]=words[j:j+len(p)]
        parts.append(p)
    return np.concatenate(parts) if parts else np.empty((0,order),dtype='<u4')
def key_view(keys): return np.ascontiguousarray(keys,dtype='<u4').view(np.dtype('V'+str(4*keys.shape[1]))).reshape(-1)
def sha(path):
    h=hashlib.sha256();
    with open(path,'rb') as f:
      for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read_data(root):
    tr=pd.read_parquet(root/'train.parquet'); te=pd.read_parquet(root/'test.parquet')
    train_text=(tr['title'].astype(str)+' '+tr['content'].astype(str)).tolist()
    test_text=(te['title'].astype(str)+' '+te['content'].astype(str)).tolist()
    return train_text,np.asarray(tr['label'],dtype=np.int64),test_text,np.asarray(te['label'],dtype=np.int64)
def prepare(root,out,workers=1):
    out.mkdir(parents=True,exist_ok=True)
    train_text,labels,test_text,test_labels=read_data(root)
    parsed=[word_tokens(x) for x in train_text]
    rng=np.random.default_rng(42); val=np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels==k))[:4000] for k in range(14)])); train=np.setdiff1d(np.arange(len(labels)),val)
    vocab=sorted({w for i in train for w in parsed[int(i)]}); lookup={w:i+1 for i,w in enumerate(vocab)}
    print(json.dumps({'vocab':len(vocab),'train_docs':len(train),'val_docs':len(val)}),flush=True)
    encoded=[]; lengths=[]
    for j,i in enumerate(train):
        w=[lookup.get(x, (1<<32)-1) for x in parsed[int(i)]]; k=document_keys(w,4); encoded.append(k); lengths.append(len(k))
        if j%50000==0: print(json.dumps({'phase':'encode','docs':j}),flush=True)
    offsets=np.r_[0,np.cumsum(lengths,dtype=np.int64)]; keys=np.concatenate(encoded)
    registry,inv,counts=np.unique(key_view(keys),return_inverse=True,return_counts=True)
    rows=len(registry)+1; ids=inv.astype(np.int64)+1
    np.save(out/'train_ids.npy',ids); np.save(out/'train_offsets.npy',offsets); np.save(out/'train_labels.npy',labels[train])
    # val offsets and test IDs are written separately
    val_lengths=[]; val_parts=[]
    for i in val:
        k=document_keys([lookup.get(x,(1<<32)-1) for x in parsed[int(i)]],4); val_parts.append(k); val_lengths.append(len(k))
    voff=np.r_[0,np.cumsum(val_lengths,dtype=np.int64)]; vkeys=np.concatenate(val_parts) if val_parts else np.empty((0,4),dtype=np.uint32)
    def exact_ids(k):
        q=key_view(k); pos=np.searchsorted(registry,q); ok=pos<len(registry); cand=np.minimum(pos,len(registry)-1); ok &= registry[cand]==q; return np.where(ok,pos+1,0).astype(np.int64)
    vids=np.concatenate([exact_ids(k) for k in val_parts]) if val_parts else np.empty(0,dtype=np.int64)
    np.save(out/'val_ids.npy',vids); np.save(out/'val_offsets.npy',voff); np.save(out/'val_labels.npy',labels[val])
    test_parsed=[word_tokens(x) for x in test_text]; test_parts=[]; test_lengths=[]
    for d in test_parsed:
        k=document_keys([lookup.get(x,(1<<32)-1) for x in d],4); test_parts.append(k); test_lengths.append(len(k))
    toff=np.r_[0,np.cumsum(test_lengths,dtype=np.int64)]; tids=np.concatenate([exact_ids(k) for k in test_parts]) if test_parts else np.empty(0,dtype=np.int64)
    np.save(out/'test_ids.npy',tids); np.save(out/'test_offsets.npy',toff); np.save(out/'test_labels.npy',test_labels)
    np.save(out/'registry.npy',registry); np.save(out/'counts.npy',counts.astype(np.int64))
    meta={'rows':rows,'groups':None,'train_docs':len(train),'val_docs':len(val),'test_docs':len(test_text),'occurrences':len(ids),'train_sha':sha(root/'train.parquet'),'test_sha':sha(root/'test.parquet')}
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'phase':'prepared','rows':rows,'occurrences':len(ids)}),flush=True)

def build_groups(out):
    ids=np.load(out/'train_ids.npy',mmap_mode='r'); off=np.load(out/'train_offsets.npy',mmap_mode='r'); rows=int(json.loads((out/'meta.json').read_text())['rows'])
    h1=np.full(rows,np.uint64(0x243f6a8885a308d3),dtype=np.uint64); h2=np.full(rows,np.uint64(0x13198a2e03707344),dtype=np.uint64)
    # row zero kept separate. Update two independent rolling commutative hashes over (doc,count).
    for di in range(len(off)-1):
        a=np.asarray(ids[off[di]:off[di+1]],dtype=np.int64)
        if len(a)==0: continue
        u,c=np.unique(a,return_counts=True); u=u.astype(np.uint64); c=c.astype(np.uint64)
        z = (np.uint64(di+1)*np.uint64(0x9e3779b97f4a7c15)) ^ (c*np.uint64(0xbf58476d1ce4e5b9))
        h1[u] = h1[u] ^ (z + np.uint64(0x9e3779b97f4a7c15) + (h1[u]<<np.uint64(6)) + (h1[u]>>np.uint64(2)))
        w=z ^ (z>>np.uint64(30)); w*=np.uint64(0xbf58476d1ce4e5b9); w^=w>>np.uint64(27); w*=np.uint64(0x94d049bb133111eb); w^=w>>np.uint64(31)
        h2[u] = h2[u] ^ w
        if di%50000==0: print(json.dumps({'phase':'group_hash','doc':di}),flush=True)
    # structured sort by both hashes, reserve group 0 for OOV
    arr=np.empty(rows-1,dtype=[('a','<u8'),('b','<u8'),('r','<u4')]); arr['a']=h1[1:]; arr['b']=h2[1:]; arr['r']=np.arange(1,rows,dtype=np.uint32)
    order=np.argsort(arr,order=('a','b'),kind='mergesort'); s=arr[order]; new=np.empty(rows-1,dtype=np.int64); new[order]=np.cumsum(np.r_[True,(s['a'][1:]!=s['a'][:-1]) | (s['b'][1:]!=s['b'][:-1])])-1+1
    group_of=np.empty(rows,dtype=np.int64); group_of[0]=0; group_of[1:]=new; groups=int(new.max())+1
    sizes=np.bincount(group_of,minlength=groups); np.save(out/'group_of.npy',group_of); np.save(out/'group_sizes.npy',sizes)
    meta=json.loads((out/'meta.json').read_text()); meta.update({'groups':groups,'redundant_rows':rows-1-groups,'redundancy_fraction':(rows-1-groups)/(rows-1)}); (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n'); print(json.dumps({'phase':'grouped','groups':groups,'redundancy_fraction':meta['redundancy_fraction']}),flush=True)

def batch(ids,off,docs,mapping=None):
    parts=[ids[off[i]:off[i+1]] for i in docs]; flat=np.concatenate(parts).astype(np.int64,copy=False); 
    if mapping is not None: flat=mapping[flat]
    offsets=np.r_[0,np.cumsum([len(x) for x in parts],dtype=np.int64)]
    return flat,offsets

def eval_model(emb,head,ids,off,labels,device,mapping=None):
    emb.eval(); head.eval(); corr=0; n=0; loss=0.0
    with torch.no_grad():
      for b in range(0,len(labels),512):
        docs=np.arange(b,min(b+512,len(labels))); flat,ofs=batch(ids,off,docs,mapping)
        logits=head(emb(torch.from_numpy(flat).to(device),torch.from_numpy(ofs).to(device))); y=torch.from_numpy(labels[docs]).to(device)
        loss+=float(F.cross_entropy(logits,y,reduction='sum')); corr+=int((logits.argmax(1)==y).sum()); n+=len(docs)
    return {'accuracy':corr/n,'cross_entropy':loss/n,'documents':n}

def train_one(out,variant,seed=3,epochs=10,lr=10.,batch_size=512,device_id=0):
    meta=json.loads((out/'meta.json').read_text()); rows=meta['rows']; group_of=np.load(out/'group_of.npy',mmap_mode='r') if variant=='grouped' else None; nrows=meta['groups'] if variant=='grouped' else rows
    ids=np.load(out/'train_ids.npy',mmap_mode='r'); off=np.load(out/'train_offsets.npy',mmap_mode='r'); labels=np.load(out/'train_labels.npy'); vids=np.load(out/'val_ids.npy',mmap_mode='r'); voff=np.load(out/'val_offsets.npy',mmap_mode='r'); vlabels=np.load(out/'val_labels.npy'); tids=np.load(out/'test_ids.npy',mmap_mode='r'); toff=np.load(out/'test_offsets.npy',mmap_mode='r'); tlabels=np.load(out/'test_labels.npy')
    device=torch.device('cuda:'+str(device_id)); torch.manual_seed(seed); np.random.seed(seed); torch.use_deterministic_algorithms(False)
    emb=nn.EmbeddingBag(nrows,128,mode='mean',sparse=True,include_last_offset=True,padding_idx=0,device=device); head=nn.Linear(128,14,device=device)
    with torch.no_grad(): emb.weight.zero_(); gen=torch.Generator(device=device).manual_seed(seed+100003); nn.init.normal_(head.weight,std=.1,generator=gen); head.bias.zero_()
    opt=torch.optim.SGD([*emb.parameters(),*head.parameters()],lr=lr); gs=torch.from_numpy(np.load(out/'group_sizes.npy')).to(device).float() if variant=='grouped' else None
    # Measure the actual training footprint.  The previous script reloaded the
    # best checkpoint directly onto the GPU after training, so the reported
    # peak included a transient checkpoint copy.  Reset after model/optimizer
    # construction and never reload a GPU checkpoint for the final evaluation.
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    report={'variant':variant,'rows':nrows,'groups':meta['groups'],'seed':seed,'lr':lr,'epochs':epochs,'batch_size':batch_size,'status':'running','peak_measurement':'reset after model and optimizer initialization; excludes checkpoint reload'}; started=time.perf_counter(); rng=np.random.default_rng(seed); batches=(len(labels)+batch_size-1)//batch_size; best=None
    for ep in range(epochs):
      perm=rng.permutation(len(labels)); losses=[]; t0=time.perf_counter()
      for step,b in enumerate(range(0,len(perm),batch_size)):
        docs=perm[b:b+batch_size]; flat,ofs=batch(ids,off,docs,group_of if variant=='grouped' else None); x=torch.from_numpy(flat).to(device); o=torch.from_numpy(ofs).to(device); y=torch.from_numpy(labels[docs]).to(device)
        current_lr = lr*(1-(ep*batches+step)/(epochs*batches)); opt.param_groups[0]['lr']=current_lr; loss=F.cross_entropy(head(emb(x,o)),y); opt.zero_grad(set_to_none=True); loss.backward()
        if variant=='grouped':
          g=emb.weight.grad.coalesce(); idx=g.indices()[0]; vals=g.values()/gs[idx,None]; emb.weight.grad=torch.sparse_coo_tensor(g.indices(),vals,g.shape,device=device)
        opt.step(); losses.append(float(loss.detach()))
        if step%200==0: print(json.dumps({'variant':variant,'epoch':ep+1,'step':step,'loss':losses[-1]}),flush=True)
      val=eval_model(emb,head,vids,voff,vlabels,device,group_of if variant=='grouped' else None); report.setdefault('epochs_detail',[]).append({'epoch':ep+1,'loss':float(np.mean(losses)),'val':val,'seconds':time.perf_counter()-t0}); print(json.dumps({'variant':variant,'epoch':ep+1,'val':val}),flush=True)
      if best is None or val['cross_entropy']<best['cross_entropy']:
        best=val|{'epoch':ep+1}; torch.save({'embedding':emb.state_dict(),'head':head.state_dict()},out/f'{variant}.pt')
    # Epoch 10 is the selected final checkpoint for this fixed schedule.  Use
    # the in-memory model to avoid a second GPU-resident checkpoint copy.
    test=eval_model(emb,head,tids,toff,tlabels,device,group_of if variant=='grouped' else None); report['best']=best; report['test']=test; report['seconds']=time.perf_counter()-started; report['peak_gpu_allocated']=torch.cuda.max_memory_allocated(device); report['peak_gpu_reserved']=torch.cuda.max_memory_reserved(device); report['status']='complete'; (out/f'{variant}.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({'done':variant,**test,'seconds':report['seconds'],'peak_gpu_allocated':report['peak_gpu_allocated']}),flush=True)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('phase',choices=['prepare','groups','train']); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--variant',choices=['exact','grouped']); a=ap.parse_args();
 if a.phase=='prepare': prepare(a.root,a.out)
 elif a.phase=='groups': build_groups(a.out)
 else: train_one(a.out,a.variant)
if __name__=='__main__': main()
