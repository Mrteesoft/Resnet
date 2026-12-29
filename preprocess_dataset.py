import argparse, json, random
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SEED = 42

def build_loaders(root, batch_size=16):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    base = [transforms.Resize((224,224), antialias=True)]
    end = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train = transforms.Compose(base + [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(brightness=.1, contrast=.1)] + end)
    evaluation = transforms.Compose(base + end)
    sets = {s: datasets.ImageFolder(Path(root)/s, transform=train if s=='train' else evaluation) for s in ('train','val','test')}
    for ds in sets.values():
        old = ds.class_to_idx
        mapping = {old['normal']:0, old['glaucoma']:1}
        ds.samples = [(p,mapping[y]) for p,y in ds.samples]; ds.imgs=ds.samples
        ds.targets = [y for _,y in ds.samples]; ds.classes=['normal','glaucoma']; ds.class_to_idx={'normal':0,'glaucoma':1}
    counts = Counter(sets['train'].targets)
    weights = torch.tensor([len(sets['train'])/(2*counts[i]) for i in range(2)], dtype=torch.float32)
    loaders = {s:DataLoader(ds,batch_size=batch_size,shuffle=s=='train',num_workers=0,generator=torch.Generator().manual_seed(SEED)) for s,ds in sets.items()}
    return loaders, weights

def verify(root, output):
    torch.set_num_threads(2)
    loaders, weights = build_loaders(root)
    report={'seed':SEED,'image_size':[224,224],'batch_size':16,'class_mapping':{'normal':0,'glaucoma':1},'class_weights':weights.tolist(),'mean':MEAN,'std':STD,'splits':{}}
    expected={'train':{0:156,1:93},'val':{0:39,1:23},'test':{0:118,1:56}}
    for s,loader in loaders.items():
        counts=Counter(); batches=0
        for x,y in loader:
            assert x.shape[1:]==(3,224,224) and x.dtype==torch.float32 and torch.isfinite(x).all()
            counts.update(y.tolist()); batches+=1
        assert counts==expected[s], (s,counts)
        report['splits'][s]={'images':sum(counts.values()),'normal':counts[0],'glaucoma':counts[1],'batches':batches,'all_tensors_valid':True}
    for s in ('val','test'):
        ds=loaders[s].dataset
        assert torch.equal(ds[0][0],ds[0][0])
    report['evaluation_transform_deterministic_sample_check']=True
    Path(output).write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default=str(Path(__file__).parent/'prepared_dataset')); p.add_argument('--output',default=str(Path(__file__).parent/'preprocessing_report.json')); a=p.parse_args(); verify(a.root,a.output)
