"""Audit the new evidence offline from a source checkout, without training or downloads."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from threadpoolctl import threadpool_limits

from paired_study import audit as memory
from paired_study.verify_external import protocol, verify
from segment_study import run as segments
from segment_study.supplement.check import audit as enumerate_assignments
from tangent_study import run as tangents
from tangent_study.supplement.secondary import compute as secondary


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paired_study"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(value, context):
    if not value:
        raise ValueError(f"Evidence check failed for {context}")


def main():
    public = read(P/"results/release.json")
    for path, digest in public["sha256"].items():
        data = (ROOT/path).read_bytes()
        if path.endswith((".md",".json")):
            data = data.replace(b"\r\n",b"\n")
        check(sha256(data).hexdigest()==digest,path)
    print("Paired source and output digests match",public["lock"],public["evidence"],flush=True)
    evidence = []
    for source,key in (("food","npz_sha256"),("letters","cache_sha256")):
        path = P/f"results/{source}.json"
        inputs = read(P/f"results/{source}-input.json")
        check(inputs[key]==read(path)["input_sha256"],source+" feature manifest")
        evidence.append(verify(path))
    check(protocol(evidence),"registered joint accuracy, memory, clean and latency conditions")
    print("Paired external protocol passed for both corpora.",flush=True)
    memory.verify(P/"memory.json")

    for subdir in ("dev","results"):
        tangents.verify(ROOT/"tangent_study"/subdir)
        segments.verify(ROOT/"segment_study"/subdir)
    check(secondary()==read(ROOT/"tangent_study/supplement/secondary.json"),"tangent contrasts")
    replay = enumerate_assignments()
    expected = read(ROOT/"segment_study/supplement/audit.json")
    key="max_abs_marginal_error"
    check(replay.pop(key)<1e-10 and expected.pop(key)<1e-10 and replay==expected,
          "enumerated assignment marginals and contrasts")
    print("Verified archived contrasts and enumerated assignments.",flush=True)
    subprocess.run([sys.executable,"-B","-m","tools.verified_full_table","--check"],cwd=ROOT,
                   check=True,stdout=subprocess.DEVNULL)
    print("Verified full-roster decision summary and manuscript table.")
    print("No data refit or hardware timing performed.")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
