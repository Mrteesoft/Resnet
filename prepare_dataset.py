import argparse, zipfile, hashlib, io, json, csv
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
from sklearn.model_selection import train_test_split

def prepare(archive, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    rows=[]; errors=[]; hashes=defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            p=Path(name)
            if 'partitioned_by_hospital' not in p.parts or p.suffix.lower() not in ('.png','.jpg','.jpeg'): continue
            part,label=p.parts[-3:-1]
            if part not in ('training_set','test_set') or label not in ('normal','glaucoma'): raise ValueError(name)
            b=z.read(name); h=hashlib.sha256(b).hexdigest()
            try:
                with Image.open(io.BytesIO(b)) as im: im.verify()
                with Image.open(io.BytesIO(b)) as im:
                    im.load(); w,height=im.size; pixel=hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
            except Exception as e: errors.append([name,str(e)]); continue
            r=dict(source=name,label=label,original_partition=part,sha256=h,pixel_sha256=pixel,width=w,height=height); rows.append(r); hashes[pixel].append(r)
        expected={('training_set','normal'):195,('training_set','glaucoma'):116,('test_set','normal'):118,('test_set','glaucoma'):56}
        actual=Counter((r['original_partition'],r['label']) for r in rows)
        duplicates=[[r['source'] for r in group] for group in hashes.values() if len(group)>1]
        if errors or actual!=expected or duplicates: raise ValueError(dict(errors=errors,counts=str(actual),duplicates=duplicates))
        pool=[r for r in rows if r['original_partition']=='training_set']; test=[r for r in rows if r['original_partition']=='test_set']
        train,val=train_test_split(pool,test_size=62,random_state=42,stratify=[r['label'] for r in pool])
        counts={}
        for split,items in [('train',train),('val',val),('test',test)]:
            counts[split]=dict(Counter(r['label'] for r in items))
            for r in items:
                dest=Path(split)/r['label']/Path(r['source']).name; r['split']=split; r['destination']=str(dest)
                target=output/dest; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(z.read(r['source']))
        with (output/'manifest.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        report=dict(total=len(rows),counts=counts,seed=42,validation_count=62,unreadable_images=errors,exact_pixel_duplicates=duplicates,unique_file_hashes=len(set(r['sha256'] for r in rows)),limitations='Exact pixel duplicate check only; near duplicates and patient identity overlap not independently verified. No clinical image quality assessment.')
        (output/'dataset_report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('archive'); p.add_argument('output'); a=p.parse_args(); prepare(a.archive,a.output)
