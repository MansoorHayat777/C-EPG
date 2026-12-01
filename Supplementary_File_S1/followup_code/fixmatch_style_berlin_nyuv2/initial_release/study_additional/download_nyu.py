"""Download the author's labelled NYUv2 v2 MAT from an available public mirror.
Original dataset page: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
Mirror repo: https://huggingface.co/andrew-healey/nyuv2
"""
from pathlib import Path
import argparse, hashlib

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args()
    out=Path(a.project).resolve()/'data'/'_incoming'/'NYUv2_RGBD'
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'nyu_depth_v2_labeled.mat'
    if dest.exists() and dest.stat().st_size>1_000_000_000:
        print('Existing NYUv2 archive:',dest,'size:',dest.stat().st_size);return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit('Install huggingface_hub first: python -m pip install huggingface_hub')
    print('Downloading NYUv2 labelled RGB-D MAT (~3 GB). Resumable via Hugging Face cache.')
    path=hf_hub_download(repo_id='andrew-healey/nyuv2',filename='nyu_depth_v2_labeled.mat',local_dir=str(out))
    if Path(path).stat().st_size<1_000_000_000:raise ValueError('Downloaded file unexpectedly small')
    # Validate only the HDF5 magic and required variables; no unsupported success claim.
    import h5py
    with h5py.File(path,'r') as f:
        required=('images','depths','labels','scenes')
        if any(k not in f for k in required):raise ValueError('NYUv2 required arrays absent')
        print('Verified NYUv2 HDF5 keys:',list(required))
        print('Image shape:',f['images'].shape,'Labels:',f['labels'].shape)
    print('Ready:',path)
if __name__=='__main__':main()
