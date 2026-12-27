"""Rebuild all radio decisions from released score vectors and upstream recordings."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import check_radio, radio
from .common import CAL, digest


def inputs(reports):
    """Expose exactly the originally evaluated slices to the registered driver."""
    sources = {}
    slices = (("arof_7_matched",5120),("pluto_15_matched",13120))
    for tag,offset in slices:
        with np.load(reports/(tag+".npz"),allow_pickle=False) as archive:
            ids, labels, z = archive["ids"],archive["labels"],archive["source/z"]
            if not sources:
                sources = dict(cal=z[:,:CAL],test=np.full((14144,47),np.nan),
                               test_ids=np.full(14144,-1,dtype=np.int64),
                               labels=np.full(14144,255,dtype=np.uint8))
            sl = slice(offset,offset+ids.size)
            if (not np.array_equal(sources["cal"][:len(z)],z[:,:CAL]) or
                    np.any(sources["test_ids"][sl]!=-1)):
                raise ValueError("Inconsistent source slices")
            sources["test"][sl] = z[:,CAL:].reshape(-1,47)
            sources["test_ids"][sl] = ids.ravel()
            sources["labels"][sl] = labels.ravel()
    return sources


def compare(reports, out):
    """Require the same integer arrays, floating inputs and complete report content."""
    check_radio.verify(out)
    for tag in sorted(reports.glob("*.json")):
        ref, replica = tag.with_suffix(".npz"), out/(tag.stem+".npz")
        with np.load(ref,allow_pickle=False) as a, np.load(replica,allow_pickle=False) as b:
            if set(a.files)!=set(b.files):
                raise ValueError("Different archive members")
            for key in a.files:
                if not np.array_equal(a[key],b[key]) or a[key].dtype!=b[key].dtype:
                    raise ValueError(f"{tag.stem} differs in {key}")
        # A ZIP may be recompressed differently on another platform.
        expected = tag.read_text(encoding="utf-8").replace(digest(ref),digest(replica))
        if expected != (out/tag.name).read_text(encoding="utf-8"):
            raise ValueError(f"Different report for {tag.stem}")
        print("Reproduced", tag.stem, flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--reports",type=Path,default=Path(__file__).parent/"radio_results")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        check_radio.verify(args.reports)
        source = inputs(args.reports)
        radio.optical(source,args.out)
        radio.cable(source,args.out)
        compare(args.reports,args.out)
