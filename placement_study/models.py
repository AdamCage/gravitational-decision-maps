"""Export fitted models without pickle. Verify upstream sensor values and downstream decisions."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from threadpoolctl import threadpool_limits

from gdm_estimators.portable import PacketSnapshot
from gdm_estimators.roster import PERMS,STATES,LOOKUP,codes
from .controls import learn
from .study import OUT,FOLDS,load,training,lock,digest,require,write
from .risk import read


MODELS = Path(__file__).parent/"models"


def verify(root=MODELS):
    frozen = lock(OUT,seal=True)
    identity = json.loads((root/"index.json").read_bytes())
    require(identity["predictions"]==frozen,"Different research snapshot")
    total = 0
    for s,i in FOLDS:
        file = root/f"{s}_{i}.npz"
        require(identity["files"][file.name]==digest(file),"Model bytes differ")
        model = PacketSnapshot.load(file)
        data = read(OUT,s,i)
        begin = 0
        for j,size in enumerate(data["sizes"]):
            q = data["query"][begin:begin+size]
            begin += size
            for k,p in enumerate(PERMS):
                history = data["history"][j][:,p]
                predictions = model.predict(STATES,history=history)
                np.testing.assert_array_equal(predictions,data["tables"][j,0,k])
                actual = model.predict(q[:,p],history=history)
                np.testing.assert_array_equal(actual,predictions[LOOKUP[k,codes(q)]])
                total += len(q)
    print("Packet decisions matched:",total)
    return int(total)


def export(root):
    root.mkdir(exist_ok=True,parents=True)
    result = dict(predictions=lock(OUT,seal=True),files={},source={})
    with threadpool_limits(limits=1):
        for s,i in FOLDS:
            batch = load(s)
            (x,y,u,_),parts = training(batch,s,i)
            data = read(OUT,s,i)
            encoder,receiver,z = learn(x,y,u,"roster")
            np.testing.assert_array_equal(z,data["train_codes"])
            np.testing.assert_array_equal(encoder.symbols_,data["leaves"])
            np.testing.assert_array_equal(receiver.validation_accuracy_,data["cv"])
            model = PacketSnapshot.from_fitted(encoder,receiver,samples=batch["signals"].shape[2])
            file = root/f"{s}_{i}.npz"
            model.save(file)
            restored = PacketSnapshot.load(file)
            # Each site's symbols are formed from its own samples in isolation.
            signals = batch["signals"]
            actual = np.column_stack([restored.encode(a) for a in signals])
            np.testing.assert_array_equal(actual[np.isin(batch["subjects"],np.unique(u))],z)
            np.testing.assert_array_equal(actual[data["history_index"]],data["history"])
            np.testing.assert_array_equal(actual[data["index"]],data["query"])
            np.testing.assert_array_equal(actual[data["later_index"]],data["suffix"])
            np.testing.assert_array_equal(actual[np.stack([r[3] for r in parts])],data["prefix"])
            result["files"][file.name] = digest(file)
            result["source"][file.name] = dict(samples=int(model.samples),training=np.unique(u).tolist(),
                                                test=data["people"].tolist(),classes=model.classes.tolist())
            print(s,i,len(actual),"sensor triples verified")
    write(root/"index.json",result)
    verify(root)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step",choices=("export","verify","refit"))
    args = cli.parse_args()
    if args.step=="verify":
        verify()
    elif args.step=="export":
        require(not (MODELS/"index.json").exists(),"Already exported")
        export(MODELS)
    else:
        with TemporaryDirectory() as work:
            folder = Path(work)
            export(folder)
            require(digest(folder/"index.json")==digest(MODELS/"index.json"),"Replay differs")
