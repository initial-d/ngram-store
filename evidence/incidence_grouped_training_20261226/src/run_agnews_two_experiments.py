#!/usr/bin/env python3
"""AG News ablations for incidence sharing and low-frequency pruning.

This is a paper-side experiment driver. It keeps the split, tokenizer, optimizer,
and evaluation protocol fixed across variants. It supports an exact row model and
an incidence-grouped model whose representative gradient is divided by group size.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import re
def ngrams(word, maximum):
    bounded='<' + word + '>'
    return [bounded[i:i+n] for i in range(len(bounded)) for n in range(2,maximum+1) if i+n <= len(bounded)]
def tokenize(text, maximum=128):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())[:maximum], False

CLASSES = 4

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def read_csv(path):
    texts=[]; labels=[]
    with Path(path).open(newline='',encoding='utf-8') as f:
        for row in csv.reader(f):
            if len(row)!=3 or row[0] not in ('1','2','3','4'):
                raise ValueError('expected AG News label,title,description CSV')
            texts.append(row[1]+' '+row[2]); labels.append(int(row[0])-1)
    return texts,np.asarray(labels,dtype=np.int64)

def split(labels):
    rng=np.random.default_rng(42)
    val=np.concatenate([rng.permutation(np.flatnonzero(labels==k))[:3000] for k in range(4)])
    val=np.sort(val)
    return np.setdiff1d(np.arange(len(labels)),val),val

def prepare(data_dir, min_count):
    texts, labels = read_csv(Path(data_dir)/'train.csv')
    train,val=split(labels)
    parsed=[tokenize(t)[0] for t in texts]
    word_counts=Counter(w for i in train for w in parsed[i])
    gram_counts=Counter()
    for i in train:
        for w in parsed[i]:
            gram_counts.update(ngrams(w,8))
    words=sorted(w for w,c in word_counts.items() if c>=min_count)
    grams=sorted(g for g,c in gram_counts.items() if c>=min_count)
    word_id={w:i for i,w in enumerate(words)}
    gram_id={g:len(words)+i for i,g in enumerate(grams)}
    bags=[]
    for w in sorted(word_counts):
        b=[]
        if w in word_id: b.append(word_id[w])
        b.extend(gram_id[g] for g in ngrams(w,8) if g in gram_id)
        bags.append(b)
    token_order=sorted(word_counts)
    token_id={w:i for i,w in enumerate(token_order)}
    token_to_bag={w:b for w,b in zip(token_order,bags)}
    docs=[[token_id[w] for w in parsed[i]] for i in train]
    val_docs=[[token_id[w] for w in parsed[i] if w in token_id] for i in val]
    # incidence signatures use document-level row multiplicity. This is the exact
    # coefficient structure of the straight-through summed word-bag training path.
    row_occ=[defaultdict(int) for _ in range(len(words)+len(grams))]
    for di,doc in enumerate(docs):
        counts=Counter()
        for ti in doc: counts.update(token_to_bag[token_order[ti]])
        for rid,c in counts.items(): row_occ[rid][di]=c
    signatures={}
    group_of=np.empty(len(row_occ),dtype=np.int64)
    group_sizes=[]
    for rid,occ in enumerate(row_occ):
        sig=tuple(sorted(occ.items()))
        g=signatures.get(sig)
        if g is None:
            g=len(group_sizes); signatures[sig]=g; group_sizes.append(0)
        group_of[rid]=g; group_sizes[g]+=1
    report={'min_count':min_count,'train_documents':len(train),'validation_documents':len(val),
            'whole_word_rows':len(words),'ngram_rows':len(grams),'rows':len(row_occ),
            'incidence_groups':len(group_sizes),'forced_redundant_rows':len(row_occ)-len(group_sizes),
            'forced_redundancy_fraction':(len(row_occ)-len(group_sizes))/max(len(row_occ),1),
            'train_csv_sha256':sha256(Path(data_dir)/'train.csv'),'test_csv_sha256':sha256(Path(data_dir)/'test.csv')}
    return dict(texts=texts,labels=labels,train=train,val=val,parsed=parsed,words=words,grams=grams,
                token_order=token_order,token_to_bag=token_to_bag,docs=docs,val_docs=val_docs,group_of=group_of,
                group_sizes=np.asarray(group_sizes,dtype=np.int64),report=report)

def batch_features(embedding, docs, token_order, token_to_bag, chosen, torch, device):
    flat_words=np.concatenate([docs[int(i)] for i in chosen])
    doc_offsets=np.r_[0,np.cumsum([len(docs[int(i)]) for i in chosen],dtype=np.int64)]
    unique,inverse=np.unique(flat_words,return_inverse=True)
    bags=[token_to_bag[token_order[int(i)]] for i in unique]
    bag_offsets=np.r_[0,np.cumsum([len(b) for b in bags],dtype=np.int64)]
    flat_bags=np.concatenate(bags) if bag_offsets[-1] else np.empty(0,np.int64)
    summed=embedding(torch.tensor(flat_bags,dtype=torch.long,device=device),torch.tensor(bag_offsets,dtype=torch.long,device=device))
    mean=summed/torch.tensor(np.maximum(np.diff(bag_offsets),1),dtype=torch.float32,device=device)[:,None]
    features=summed+(mean-summed).detach()
    hidden=F.embedding_bag(torch.tensor(inverse,dtype=torch.long,device=device),features,
                           torch.tensor(doc_offsets,dtype=torch.long,device=device),mode='mean',include_last_offset=True)
    return hidden

def evaluate(embedding, head, variant, data, indices, torch, device):
    embedding.eval(); head.eval(); losses=[]; correct=0; n=0
    with torch.no_grad():
        for start in range(0,len(indices),512):
            chosen=indices[start:start+512]
            hidden=batch_features(embedding,data['val_docs'],data['token_order'],data['token_to_bag'],chosen,torch,device)
            logits=head(hidden)
            y=torch.tensor(data['labels'][data['val'][chosen]],dtype=torch.long,device=device)
            losses.append(float(F.cross_entropy(logits,y,reduction='sum')))
            correct += int((logits.argmax(1)==y).sum()); n += len(chosen)
    return {'accuracy':correct/n,'cross_entropy':sum(losses)/n,'documents':n}

def evaluate_test(embedding, head, data_dir, data, torch, device):
    texts,labels=read_csv(Path(data_dir)/'test.csv')
    parsed=[tokenize(t)[0] for t in texts]
    token_id={w:i for i,w in enumerate(data['token_order'])}
    docs=[[token_id[w] for w in words if w in token_id] for words in parsed]
    # unknown words are omitted here only for the training-side study. Report their
    # coverage explicitly and keep the same document denominator as the source path.
    losses=[]; correct=0; n=0; covered=0
    embedding.eval(); head.eval()
    with torch.no_grad():
        for start in range(0,len(docs),512):
            chosen=list(range(start,min(len(docs),start+512)))
            hidden=batch_features(embedding,docs,data['token_order'],data['token_to_bag'],chosen,torch,device)
            logits=head(hidden)
            y=torch.tensor(labels[start:start+len(chosen)],dtype=torch.long,device=device)
            losses.append(float(F.cross_entropy(logits,y,reduction='sum')))
            correct+=int((logits.argmax(1)==y).sum()); n+=len(chosen)
            covered+=sum(bool(d) for d in docs[start:start+len(chosen)])
    return {'accuracy':correct/n,'cross_entropy':sum(losses)/n,'documents':n,'documents_with_features':covered,'feature_coverage':covered/n}

def train_one(data_dir, out, min_count, grouped, seed, epochs=8, device_name="cuda", prepared=None):
    data=prepared if prepared is not None else prepare(data_dir,min_count)
    # Each seed must receive an independent token-to-bag mapping. Grouped mode
    # rewrites this mapping, so never mutate the cached preparation in place.
    data=dict(data); data['token_to_bag']={w:list(b) for w,b in data['token_to_bag'].items()}
    device=torch.device(device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed); np.random.seed(seed)
    rows=data['rows'] if 'rows' in data else data['report']['rows']
    gcount=int(data['report']['incidence_groups'])
    nparams=gcount if grouped else rows
    emb=nn.EmbeddingBag(nparams,64,mode="sum",sparse=True,include_last_offset=True).to(device)
    head=nn.Linear(64,4).to(device)
    # Keep the classifier initialization identical across row counts and grouped/exact
    # variants. EmbeddingBag construction consumes RNG proportional to nparams.
    with torch.no_grad():
        emb.weight.zero_()
        init_gen=torch.Generator(device=device).manual_seed(seed + 0x5EED)
        head.weight.copy_(torch.randn(head.weight.shape, generator=init_gen, device=device) * 0.1)
        head.bias.zero_()
    optimizer=torch.optim.SGD([{'params':emb.parameters(),'lr':1.0},{'params':head.parameters(),'lr':1.0}])
    group_sizes=torch.tensor(data['group_sizes'],dtype=torch.float32,device=device)
    if grouped:
        old=data['token_to_bag']
        go=data['group_of']
        data['token_to_bag']={w:[int(go[r]) for r in bag] for w,bag in old.items()}
    report={**data['report'],'variant':'grouped' if grouped else 'exact','seed':seed,'device':str(device),
            'rows_trained':nparams,'grouped':grouped,'status':'running','epochs':[],
            'torch':torch.__version__,'python':sys.version,'platform':platform.platform()}
    best=None; start_time=time.perf_counter(); rng=np.random.default_rng(seed)
    for epoch in range(epochs):
        perm=rng.permutation(len(data['docs']))
        losses=[]; before=time.perf_counter()
        emb.train(); head.train()
        for s in range(0,len(perm),128):
            chosen=perm[s:s+128]
            hidden=batch_features(emb,data['docs'],data['token_order'],data['token_to_bag'],chosen,torch,device)
            y=torch.tensor(data['labels'][data['train'][chosen]],dtype=torch.long,device=device)
            loss=F.cross_entropy(head(hidden),y)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            if grouped:
                grad=emb.weight.grad.coalesce()
                idx=grad.indices()[0]
                vals=grad.values()/group_sizes[idx,None]
                emb.weight.grad=torch.sparse_coo_tensor(grad.indices(),vals,grad.shape)
            optimizer.step(); losses.append(float(loss.detach()))
        val=evaluate(emb,head,'',data,np.arange(len(data['val'])),torch,device)
        item={'epoch':epoch+1,'train_loss':float(np.mean(losses)),'validation':val,
              'seconds':time.perf_counter()-before}
        report['epochs'].append(item)
        if best is None or val['cross_entropy']<best['cross_entropy']:
            best={**val,'epoch':epoch+1}
            torch.save({'embedding':emb.state_dict(),'head':head.state_dict()},out.with_suffix('.pt'))
        print(json.dumps({'variant':report['variant'],'min_count':min_count,'seed':seed,**item}),flush=True)
    # reload best and evaluate official test
    state=torch.load(out.with_suffix('.pt'),map_location='cpu',weights_only=False)
    emb.load_state_dict(state['embedding']); head.load_state_dict(state['head'])
    report['selected']=best; report['test']=evaluate_test(emb,head,data_dir,data,torch,device)
    report['seconds']=time.perf_counter()-start_time; report['status']='passed'
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True); ap.add_argument('--min-counts',default='1,2,3,5,10')
    ap.add_argument('--seeds',default='3'); ap.add_argument('--grouped-min-count',type=int,default=1)
    ap.add_argument('--epochs',type=int,default=8); ap.add_argument('--device',default='cuda'); ap.add_argument('--mode',choices=('all','pruning','grouped'),default='all')
    cfg=ap.parse_args(); cfg.output.mkdir(parents=True,exist_ok=True)
    counts=[int(x) for x in cfg.min_counts.split(',')]; seeds=[int(x) for x in cfg.seeds.split(',')]
    jobs=[]
    if cfg.mode in ('all','pruning'):
        for c in counts:
            for s in seeds: jobs.append((c,False,s))
    if cfg.mode in ('all','grouped'):
        for s in seeds: jobs.append((cfg.grouped_min_count,True,s))
    summary={'status':'running','jobs':[],'argv':sys.argv}
    (cfg.output/'protocol.json').write_text(json.dumps({'counts':counts,'seeds':seeds,'grouped_min_count':cfg.grouped_min_count,'epochs':cfg.epochs},indent=2)+'\n')
    prepared_cache={}
    for c,g,s in jobs:
        if c not in prepared_cache:
            print(json.dumps({'prepare_min_count':c}),flush=True)
            prepared_cache[c]=prepare(cfg.data_dir,c)
        out=cfg.output / f"min{c}-{'grouped' if g else 'exact'}-seed{s}.json"
        result=train_one(cfg.data_dir,out,c,g,s,cfg.epochs,cfg.device,prepared_cache[c])
        summary['jobs'].append({'path':str(out),'variant':result['variant'],'min_count':c,'seed':s,
                                'rows':result['rows'],'groups':result['incidence_groups'],
                                'selected_accuracy':result['selected']['accuracy'],'test_accuracy':result['test']['accuracy'],
                                'test_ce':result['test']['cross_entropy'],'feature_coverage':result['test']['feature_coverage']})
        (cfg.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    summary['status']='passed'; (cfg.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__': main()
