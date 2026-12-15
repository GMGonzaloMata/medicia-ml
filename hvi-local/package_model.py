"""Create the SageMaker model archive and verify every member against fixed pins."""
import argparse
import hashlib
from pathlib import Path
import tarfile
from inference import PINS, verified

def pack(artifacts, target):
    paths = [verified(artifacts,name) for name in PINS]
    notice = Path(__file__).with_name('LICENSE-ECGFounder.txt')
    with target.open('xb') as stream, tarfile.open(fileobj=stream,mode='w:gz',compresslevel=4) as archive:
        for item in [*paths,notice]:
            archive.add(item,arcname=item.name,recursive=False)
    with tarfile.open(target) as archive:
        entries=archive.getmembers()
        assert {x.name for x in entries}==set(PINS)|{notice.name} and all(x.isfile() for x in entries)
        for name,digest in PINS.items():
            with archive.extractfile(name) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    with target.open('rb') as f: print(hashlib.file_digest(f,'sha256').hexdigest())

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--artifacts',type=Path,required=True,help='Folder holding net1d.py, 12_lead_ECGFounder.pth and hvi_model.npz')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    pack(args.artifacts,args.output)
