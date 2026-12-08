"""Fit PNGAN's missing-EXIF noise level estimator on paired SIDD training crops."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from networks.blind_noise import BlindNoiseLevel, clean_features
from train_noise_generator import atomic_save


def main(args):
    cv2.setNumThreads(0)
    sources={Path(s).stem:Path(s).parent.name.split('_')[1] for s in json.loads(args.manifest.read_text())['clean_files']}
    files=sorted((args.data/'groundtruth').glob('*.png'))
    if not files:
        raise ValueError('No paired PNG crops under {}'.format(args.data/'groundtruth'))
    def measure(path):
        with Image.open(path) as gt, Image.open(args.data/'input'/path.name) as noisy:
            a,b=[np.array(im.convert('RGB'),dtype=np.float32) for im in (gt,noisy)]
        return clean_features(a),np.square(a-b).mean()**.5,sources[path.stem.rsplit('-',1)[0]]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(measure,files))
    x,y,groups=map(np.asarray,zip(*records))
    forest=ExtraTreesRegressor(n_estimators=48,max_depth=9,min_samples_leaf=10,max_features=.8,
                               n_jobs=args.workers,random_state=722)
    target=np.log1p(y)
    scores=cross_val_predict(forest,x,target,cv=GroupKFold(len(set(groups))),groups=groups)
    errors=np.abs(np.expm1(scores)-y)
    forest.fit(x,target)
    trees=[t.tree_ for t in forest.estimators_]
    width=max(t.node_count for t in trees)
    state={}
    for name in ('left','right','feature','threshold','value'):
        arr=np.zeros((len(trees),width),dtype=np.float64 if name=='threshold' else np.float32 if name=='value' else np.int32)
        for i,t in enumerate(trees):
            vals=getattr(t,{'left':'children_left','right':'children_right'}.get(name,name)).reshape(-1)
            arr[i,:len(vals)]=vals
        state[name]=torch.from_numpy(arr)
    portable=BlindNoiseLevel(state)
    for i in np.linspace(0,len(files)-1,12).astype(int):
        with Image.open(files[i]) as im:
            actual=portable.predict(np.array(im.convert('RGB')))
        np.testing.assert_allclose(actual,np.expm1(forest.predict(x[i:i+1]))[0],rtol=1e-5)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    weights=torch.load(args.base,map_location='cpu')
    if weights.get('architecture')!='camera_smnet' or 'bayer.weight' not in weights['modelG']:
        raise ValueError('Expected a camera-conditioned PNGAN checkpoint with Bayer filters')
    weights['blind_level']=state
    atomic_save(weights,args.output)
    medians={g:np.median(y[groups!=g]) for g in set(groups)}
    split_medians=np.array([medians[g] for g in groups])
    stats=dict(patches=len(files),scenes=len(set(groups)),leave_scene_out_rms_error_dn=float(errors.mean()),
               leave_scene_out_median_baseline_error_dn=float(np.abs(y-split_medians).mean()),
               pearson=float(np.corrcoef(y,np.expm1(scores))[0,1]))
    args.output.with_name('blind-fit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    main(args)
