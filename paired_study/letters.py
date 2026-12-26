"""Fixed 28x28 descriptor on NIST EMNIST Balanced. No learned statistics."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np


DIGESTS = {
    "nist_prefix.bin":"799802f59672fabff7db860ef5f850a94fdb48452b8898c9cdc71d286abcdb23",
    "nist_tail.bin":"817ecfbf1b5b205ace416de682ae226a37fc454e7a85798694d68c5c8f6f1cbb",
}


def members(directory):
    """Read ZIP members contained entirely in the first HTTP byte range."""
    chunks = []
    for p,digest in DIGESTS.items():
        data = (directory/p).read_bytes()
        if sha256(data).hexdigest()!=digest:
            raise ValueError(f"Different NIST archive bytes in {p}")
        chunks.append(data)
    prefix,tail = chunks
    offset = 561753746-len(prefix)-len(tail)
    with zipfile.ZipFile(io.BytesIO(prefix+tail)) as z:
        # The central directory is in the tail. Translate offsets across the omitted gap.
        for item in z.infolist():
            if item.filename.startswith("gzip/emnist-balanced-") and item.filename.endswith(".gz"):
                item.header_offset += offset
                # ZipFile's overlap guard is relative to the original archive.
                if hasattr(item,"_end_offset") and item._end_offset is not None:
                    item._end_offset += offset
                if not 0 <= item.header_offset < len(prefix)-item.compress_size:
                    raise ValueError("ZIP entry is outside the pinned prefix")
                yield item.filename, gzip.decompress(z.read(item))


def descriptor(x):
    """7x7 cells with 8 unsigned gradient votes plus mean intensity, fixed native orientation."""
    x = x.astype(np.float32)/255
    h,v = np.gradient(x,axis=(1,2))
    angle = np.floor((np.arctan2(h,v)/np.pi)*8+.5).astype(np.int32)%8
    mag = np.hypot(h,v)
    def cell(a):
        return a.reshape(-1,7,4,7,4).sum(axis=(2,4))
    hist = np.stack([cell((angle==k)*mag) for k in range(8)],axis=3)
    hist /= np.sqrt(.01+(hist*hist).sum(3,keepdims=True))
    return np.concatenate([hist.reshape(len(x),392),cell(x).reshape(len(x),49)/16],axis=1)


def run(directory,out):
    inputs = dict(members(directory))
    data,seen,counts = {},set(),{}
    for split,n in [("train",112800),("test",18800)]:
        path = "gzip/emnist-balanced-"+split
        x = inputs[path+"-images-idx3-ubyte.gz"]
        y = inputs[path+"-labels-idx1-ubyte.gz"]
        if (struct.unpack(">4I",x[:16])!=(2051,n,28,28)
                or struct.unpack(">2I",y[:8])!=(2049,n)):
            raise ValueError("Unexpected IDX headers")
        images = np.frombuffer(x,dtype="u1",offset=16).reshape(n,28,28)
        labels = np.frombuffer(y,dtype="u1",offset=8).reshape(n)
        ids,hashes = [],[]
        for i,row in enumerate(images):
            digest = sha256(row).hexdigest()
            if digest not in seen:
                ids.append(i)
                hashes.append(digest)
                seen.add(digest)
        a = np.concatenate([descriptor(images[ids[j:j+1024]]) for j in range(0,len(ids),1024)])
        data["x_"+split] = a
        data["y_"+split] = labels[ids].astype(np.int64)
        data["sha_"+split] = np.asarray(hashes)
        data["ids_"+split] = np.asarray([f"{split}/{i}" for i in ids])
        counts[split] = dict(rows=n,retained=len(ids),duplicates=n-len(ids))
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(out,**data)
    counts["archive_ranges"] = DIGESTS
    counts["cache_sha256"] = sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".json").write_text(json.dumps(counts,indent=2)+"\n",encoding="utf-8")
    print(counts)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,default=Path(".research/paired/input"))
    cli.add_argument("--output",type=Path,default=Path(".research/paired/features/letters.npz"))
    args = cli.parse_args()
    run(args.input,args.output)
