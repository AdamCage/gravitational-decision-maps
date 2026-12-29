"""Run a real held-out session from its two-bit codes without downloading any raw recordings."""
import argparse
from pathlib import Path
import numpy as np
from gdm_estimators.portable import PacketSnapshot

HERE = Path(__file__).parent


def demo(source="mhealth",fold=0,person_index=0):
    name = f"{source}_{fold}.npz"
    snapshot = PacketSnapshot.load(HERE/"models"/name)
    with np.load(HERE/"results"/name) as f:
        start = int(f["sizes"][:person_index].sum())
        sl = slice(start,start+int(f["sizes"][person_index]))
        # One nontrivial cyclic assignment fixed before any prediction.
        slots = [1,2,0]
        history = f["history"][person_index][:,slots]
        queries = f["query"][sl][:,slots]
        direct = snapshot.predict(queries)
        inferred = snapshot.predict(queries,history=history)
        reference = f["tables"][person_index,0,3]
        np.testing.assert_array_equal(inferred,reference[queries@np.array([16,4,1])])
        ids = f["index"][sl]
        person = int(f["people"][person_index])
    with np.load(HERE/"results"/"truth.npz") as f:
        y = f[source][ids]
    return dict(source=source,fold=fold,person=person,history=len(history),queries=len(queries),
                first_packet=queries[0].tolist(),first_prediction=int(inferred[0]),
                first_target=int(y[0]),correct_without_history=int(np.sum(y==direct)),
                correct_with_history=int(np.sum(y==inferred)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source",choices=("mhealth","dsads"),default="mhealth")
    cli.add_argument("--fold",type=int,choices=(0,1),default=0)
    args = cli.parse_args()
    print(demo(args.source,args.fold))
