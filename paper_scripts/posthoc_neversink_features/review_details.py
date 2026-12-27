"""Additional saved-output checks and exact candidate TRAIN diagnostics, no inference."""
import argparse,json
from pathlib import Path
import numpy as np
from verify import stats

def main(root):
    root=Path(root);folds={};checks=0
    for fold in [2016,2017,2018]:
        preds=[]
        for seed in range(42,47):
            folder=root/f'ny_ffn_log1p_{fold}_{seed}'
            for name in ['predictions.json','train_predictions.json']:
                d=json.loads((folder/name).read_text());raw=np.array(d['raw_pred']);p=np.array(d['pred']);assert np.isfinite(raw).all() and np.array_equal(np.maximum(raw,0),p);checks+=1
            t=json.loads((folder/'train_predictions.json').read_text());o=np.array(t['obs']);preds.append(t['pred'])
        folds[str(fold)]={'ensemble_train':stats(o,np.mean(preds,axis=0)),'seed_train':[stats(o,np.array(p)) for p in preds]}
    result={'raw_clip_checks':checks,'candidate_exact_saved_train_metrics':folds,'note':'Original final TRAIN predictions/weights unavailable; logged original minibatch loss is not exact final TRAIN NSE.'}
    (root/'extra_review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);a=p.parse_args();main(a.root)
