"""Measured 16-QAM from Zhao et al. Raw files and release ID are pinned.

Imports never fetch files or decode a trace. Use the fetch command once and
read RADIO_DATA.md for the two different pilot roles and the replay limits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import urlopen

import numpy as np
from scipy import signal
from threadpoolctl import threadpool_limits

REVISION = "7b5e45718f33b69cc4dbcc6a8da2567abb292f8e"
ROOT_URL = f"https://raw.githubusercontent.com/ArthurQianyiZhao/mmWave-AROF-Dataset/{REVISION}/"
CACHE = Path(".research/physical/radio")
DEMO = "Use_Cases/OFC_2026_baseline_ML_receiver/10km_16QAM_28_3.npz"
PILOT = "10km_28_3"
CAPTURES = tuple(f"{length}_{freq}_{power}" for length in ("1m", "5km", "10km")
                 for freq in (28,29,30) for power in (3,5,7))
DUPLICATES = {"10km_29_5": "10km_29_3"}
ELIGIBLE = tuple(name for name in CAPTURES if name!=PILOT and name not in DUPLICATES)
TRAIN_END = 10000
START, STOP = 10500, 99500
N_SYMBOLS = STOP-START
TX = "Tx_Waveform_and_Bits/16QAM_"
# A code word 8*b0+4*b1+2*b2+b3 uses Gray-labelled QAM on both axes.
_AXIS = np.array([-3.,-1.,3.,1.])
POINTS = ((_AXIS[:,None]-1j*_AXIS[None,:])/np.sqrt(10.)).ravel()
# SHA-256 of exact upstream bytes. Raw I/Q never enter the results.
HASHES = {
    "Use_Cases/OFC_2026_baseline_ML_receiver/10km_16QAM_28_3.npz":
        "f4c064dd9902bb7a324c90102558961cc9418d38604a8117e2187be83e160afd",
    "10km/16QAM/16QAM_28_3_i.txt": "60b632385a2bc3817abe755147bf355e63d668fbd5459f40002becb0fd509d5d",
    "10km/16QAM/16QAM_28_3_q.txt": "f394a7f4d7a53d5c0064a410a8e1c0b94760cbe703c4889b5d5d128e82d569df",
    "10km/16QAM/16QAM_28_5_i.txt": "69189b0e0772a268a3fa740061cbf9da661337101c3e4e6b1d11755e3be2bb69",
    "10km/16QAM/16QAM_28_5_q.txt": "92287439b87b89f935d4f2297972be7229fef799618ce0ac30d0b8fd4bf166b6",
    "10km/16QAM/16QAM_28_7_i.txt": "ec3f37123dc02310d476ccfcfa630aed25353caf02d809ea7bb99d7fe4fcba4d",
    "10km/16QAM/16QAM_28_7_q.txt": "b85b698e10495e83374989cf5337aa4085b9f880f7b92dc230bc8f8b189b1f05",
    "10km/16QAM/16QAM_29_3_i.txt": "d1d529ac58f7618d1a414334d381cb6d2a3a3e15bad6a12941ba4c76b3184ac7",
    "10km/16QAM/16QAM_29_3_q.txt": "4aee266265a6f6d2de353b441392b164c796676e6359c659f60f6e6dff997a41",
    "10km/16QAM/16QAM_29_5_i.txt": "d1d529ac58f7618d1a414334d381cb6d2a3a3e15bad6a12941ba4c76b3184ac7",
    "10km/16QAM/16QAM_29_5_q.txt": "4aee266265a6f6d2de353b441392b164c796676e6359c659f60f6e6dff997a41",
    "10km/16QAM/16QAM_29_7_i.txt": "473942eb1616b0864fc4b17e219c96229393a5eba1aa63848c2dde7f89cadcb4",
    "10km/16QAM/16QAM_29_7_q.txt": "c62c62ac2706dedd9e28d8adfcc422453b55d42cc7fab3b513e997ee96185c64",
    "10km/16QAM/16QAM_30_3_i.txt": "8acbb3e6250185fd9332f81308a48791df66e72933ff258ba1b5b5f8f19700ff",
    "10km/16QAM/16QAM_30_3_q.txt": "97ccd2c539e7b29fe3a557b45a3688849a23f3b67199f4237c2a5e47539510e1",
    "10km/16QAM/16QAM_30_5_i.txt": "d493cbca14c54c99784a0e28f6c2e7d6831ce21c16fde60c6266049f85428c0d",
    "10km/16QAM/16QAM_30_5_q.txt": "fac2ee203706216189de7061093dc418bfc7ab0e2c74f362dc416fe56124975b",
    "10km/16QAM/16QAM_30_7_i.txt": "9b029ebd7b956df3ba604215133e3ceb1c89666f057830e363dd35d12adb3efa",
    "10km/16QAM/16QAM_30_7_q.txt": "313bbdbd75cee66e7a29d3500a4adc41e3c0d16f31778869585e7eba442d3db8",
    "1m/16QAM/16QAM_28_3_i.txt": "d718af7aec425246a65979c64d4bc369f7c9d3fd82157a536e0e2b4eb7d278f0",
    "1m/16QAM/16QAM_28_3_q.txt": "571fd8414fc4dc9c9fa7881d4a259dde61783c1b5b7641a513120e634a861ad9",
    "1m/16QAM/16QAM_28_5_i.txt": "2dc1c793a5b87d4332f54a7ed360364a99db22bac84bae59cbcf260c5d1df26b",
    "1m/16QAM/16QAM_28_5_q.txt": "fc4057576285cc1ce0635955eddb645743716a46501385d961759e9508644649",
    "1m/16QAM/16QAM_28_7_i.txt": "d0fce69a1b385e458f2fa833686ac838b22822013bedb5ae42f71b915d21f390",
    "1m/16QAM/16QAM_28_7_q.txt": "86b5723ba795ddff631e7f608780935055d390f3a5904aa4882bdd4e42457f59",
    "1m/16QAM/16QAM_29_3_i.txt": "426d59644e740e258353624d77ce65eb59d5970520da379ec3fc20f6e7d38254",
    "1m/16QAM/16QAM_29_3_q.txt": "4a03ff6e7171c903433b595cb442846a4a8ed9219f1d07b5c8871b43a340cb83",
    "1m/16QAM/16QAM_29_5_i.txt": "1c203edc80debbe4266fae878bcce4de9335e475a445a6023960b7275a0adffd",
    "1m/16QAM/16QAM_29_5_q.txt": "6ccf30759209eca6c59f7c38474f1db3e6dba9efa0a2e2cc4201bf8437af40d7",
    "1m/16QAM/16QAM_29_7_i.txt": "ff0bb3c31b8d482a47018a4495107793f42ebd842a1d432ef1b3180b5ed89b6d",
    "1m/16QAM/16QAM_29_7_q.txt": "3aff23d72169887cb0753ca8a3aa66e0385fa09c4b69932567a2cab6076f704a",
    "1m/16QAM/16QAM_30_3_i.txt": "144ef3e64f21a8016b397596501d9f0d64c44a612d36ab3dff49d7b8a62937dc",
    "1m/16QAM/16QAM_30_3_q.txt": "9cd30ab54ef92daf161fc842f423b7c07a889ff5bcfa063bfe4052a718af028b",
    "1m/16QAM/16QAM_30_5_i.txt": "4c206a752f1c8140e993e408c6e9ecd82f3ee349771c3bc8d9ecb431439d63b9",
    "1m/16QAM/16QAM_30_5_q.txt": "babedfe65fcef085628dcd30ff4a9e212d981ece23c3d2ff389aef8463c9445a",
    "1m/16QAM/16QAM_30_7_i.txt": "3776b9c38bb336a6a74b1fbaf390c2453b8ad5c18dd88f2dda61daf19f28a7a4",
    "1m/16QAM/16QAM_30_7_q.txt": "1e3512aa9c09d6da2054d0362195dadcff883e96b952a22afc90367f65bcf23e",
    "5km/16QAM/16QAM_28_3_i.txt": "91f1c057fa8cd9a17840cbd0af7ab3bfc5ae9128f9dbcad202cc9083d3677fcd",
    "5km/16QAM/16QAM_28_3_q.txt": "93d80f0eb321701dcc5a87bccdfa7014278720735e11422ab16bff59fa30857f",
    "5km/16QAM/16QAM_28_5_i.txt": "1845250c547b4b39500fdd2d941ecd2e790952ccd71a8a83525f67a2badfc5a5",
    "5km/16QAM/16QAM_28_5_q.txt": "e628dc0ab7dcbba8174f08c600f55821b28bf32d0fc03d40061bacff4eeac53e",
    "5km/16QAM/16QAM_28_7_i.txt": "56bbf7546a3e376d899033164180d30bf5042d6390d99291faea0e06aa3c4acb",
    "5km/16QAM/16QAM_28_7_q.txt": "328f36794704197bf49db3645230f50b3a1c5658b77e69f0dd636b5749b5f76a",
    "5km/16QAM/16QAM_29_3_i.txt": "562964d4116b6e4862a07b99a2fde044172d95fc3c1c18334c9f5364251a1abf",
    "5km/16QAM/16QAM_29_3_q.txt": "5260d58883f519f7a864c3b2b7b1e5809282cebabd659d63b560114a3819ad5f",
    "5km/16QAM/16QAM_29_5_i.txt": "3f78119b4623fe31cace29551a1de0e700a9bbc0b43f36e1e58af066da16bfd5",
    "5km/16QAM/16QAM_29_5_q.txt": "d81256b35f2755084fa87dee609dfdbf29f1081f749215258916a44a4e203e67",
    "5km/16QAM/16QAM_29_7_i.txt": "e0f39f9074cf114d43c0a9af4178ff0af69cdca4b97f011048f3b4727d343c94",
    "5km/16QAM/16QAM_29_7_q.txt": "131b2f127e40eb7f0f96513244fc391b783a94855fc11a336937ee9c966ae8c3",
    "5km/16QAM/16QAM_30_3_i.txt": "7d22b15b819360237bc34b66003d37a0fc5254b68e7a70329ea41a6ca64213a6",
    "5km/16QAM/16QAM_30_3_q.txt": "80f691b1856fba5104ff3122c3ed62b81160374b6718b66072e3567533e46403",
    "5km/16QAM/16QAM_30_5_i.txt": "3f386e860d551de3d8c7cd6b3c523a2731d1ff784bd9284e8b0629249630ecc8",
    "5km/16QAM/16QAM_30_5_q.txt": "da22198ed99ceb9a047d6bef448146c57978ad0b51b09165629d18bc54b7570b",
    "5km/16QAM/16QAM_30_7_i.txt": "87cdbc5d3e1e1c870783e140a7635be02d1ebe4fe26dd2e2bd74693d28837f37",
    "5km/16QAM/16QAM_30_7_q.txt": "c02c3c09d6f167c126142d2c4d943716da217ccca8ddae18ae6d0a22b35dbe83",
    "Tx_Waveform_and_Bits/16QAM_bits.txt": "d3e6e90e643a705ab90c4b47a07be74df92bad5795e26d5aa8f948faa5d8ed39",
    "Tx_Waveform_and_Bits/16QAM_i.txt": "51b822090ecde63539222a95a405fbea1c5d29fbf2636de6961afeaad180104e",
    "Tx_Waveform_and_Bits/16QAM_q.txt": "66559844b506d80dec103d30fc59bdd45c8c2a841f910a3ff6dabc1dd9f116c8",
}


@dataclass(frozen=True)
class Capture:
    tx: np.ndarray
    rx7: np.ndarray
    rx21: np.ndarray
    metadata: dict


def _prefix(name):
    if name not in CAPTURES:
        raise ValueError(f"Unknown 16-QAM capture {name!r}")
    length,freq,power = name.split("_")
    return f"{length}/16QAM/16QAM_{freq}_{power}_"


def files(name):
    prefix = _prefix(name)
    return (TX+"bits.txt", TX+"i.txt", TX+"q.txt", prefix+"i.txt", prefix+"q.txt")


def _checked(cache, key):
    expected = HASHES[key]
    data = (Path(cache)/key).read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("Different file bytes for "+key)
    return data


def _download(cache, key):
    expected = HASHES[key]
    path = Path(cache)/key
    if path.exists():
        _checked(cache,key)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(ROOT_URL+key,timeout=120) as response:
                data = response.read(24000000)
            if sha256(data).hexdigest()!=expected:
                raise ValueError("Unexpected upstream data for "+key)
            break
        except OSError:
            if attempt==3:
                raise
            sleep(1<<attempt)
    with NamedTemporaryFile(dir=path.parent,delete=False) as handle:
        handle.write(data)
    Path(handle.name).replace(path)


def fetch(cache=CACHE, pilot_only=False, workers=3):
    keys = sorted(set(files(PILOT))|{DEMO}) if pilot_only else sorted(HASHES)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda key:_download(cache,key),keys))
    return len(keys)


def _values(data, n):
    x = np.fromstring(data,sep=" ",dtype=np.float64)
    if x.shape!=(n,) or not np.isfinite(x).all():
        raise ValueError("Invalid sample count or non-finite value")
    return x


def _wave(cache, prefix):
    return (_values(_checked(cache,prefix+"i.txt"),1000000)
            +1j*_values(_checked(cache,prefix+"q.txt"),1000000))


def _codes(bits):
    bits = np.asarray(bits)
    if bits.ndim!=1 or bits.size%4 or not np.all((bits==0)|(bits==1)):
        raise ValueError("Expected complete groups of four binary digits")
    return bits.reshape(-1,4).astype(np.uint8)@np.array([8,4,2,1],np.uint8)


def _filter():
    # Unit-energy square-root raised cosine at roll-off .2, 10 samples/symbol,
    # full span 10 symbols. The two poles ±1.25 are off the .1 sampling grid.
    t = np.arange(-50,51,dtype=float)/10
    impulse = (.8*np.sinc(.8*t)+(.8/np.pi)*np.cos(1.2*np.pi*t))/(1-(.8*t)**2)
    return impulse/np.linalg.norm(impulse)


def _synchronize(reference, received):
    # Offline, known-sequence timing. The pilot NPZ uses no extra -2 sample shift.
    if len(received)!=len(reference) or len(received)%10:
        raise ValueError("Mismatched or incomplete waveform")
    corr = signal.correlate(received,reference,method="fft",mode="full")
    delay = int(np.argmax(np.abs(corr)))-(len(reference)-1)
    aligned = np.roll(received,-delay)
    # As in the pilot NPZ, drop the filter tail and first ten symbols.
    matched = signal.upfirdn(_filter(),aligned,down=10)[10:len(received)//10]
    return delay,matched


def _symbols(cache, name):
    rx = _prefix(name)
    bits = _values(_checked(cache,TX+"bits.txt"),400000)
    delay, y = _synchronize(_wave(cache,TX),_wave(cache,rx))
    return delay, y, _codes(bits)


def _equalize(y, tx, width):
    """Fit on 9,980 full windows within the first 10,000 received symbols."""
    if width not in (7,21) or len(y)<STOP+10 or len(tx)<TRAIN_END:
        raise ValueError("Expected a complete matched waveform and a supported window")
    windows = np.lib.stride_tricks.sliding_window_view(y,width)
    def design(first,last):
        v = windows[first-width//2:last-width//2]
        return np.column_stack((v,v.conj(),np.ones(len(v))))
    x = design(10,TRAIN_END-10)
    b = POINTS[tx[10:TRAIN_END-10]]
    coef,_,rank,_ = np.linalg.lstsq(x,b,rcond=None)
    if rank!=x.shape[1] or not np.isfinite(coef).all():
        raise ArithmeticError("Receiver fit is rank deficient or non-finite")
    z = design(START,STOP)@coef
    if not np.isfinite(z).all():
        raise ArithmeticError("Non-finite receiver output")
    return np.argmin(np.abs(z[:,None]-POINTS),axis=1).astype(np.uint8)


def _decode(name, delay, y, codes):
    tx = codes[START:STOP].copy()
    rx7 = _equalize(y,codes[:TRAIN_END],7)
    rx21 = _equalize(y,codes[:TRAIN_END],21)
    # Index of first sample from the start of the receiver trace after rotation.
    seam = (-delay)%1000000 if delay else None
    meta = dict(name=name,revision=REVISION,raw_sha256={k:HASHES[k] for k in files(name)},
                duplicate_of=DUPLICATES.get(name),delay_samples=delay,rotated_rx_seam_sample=seam,
                known_symbols=TRAIN_END,fit_centers=[10,TRAIN_END-10],interval=[START,STOP],
                modulation="16QAM",symbol_rate_baud=1000000000,
                fir_taps=[7,21],sample_shift_after_alignment=0,
                stream_sha256={k:sha256(v.tobytes()).hexdigest() for k,v in
                               (("tx",tx),("rx7",rx7),("rx21",rx21))})
    return Capture(tx,rx7,rx21,meta)


def load_capture(cache, name):
    """Read one local measurement. Returns consecutive uint8 words 0..15."""
    with threadpool_limits(limits=1):
        return _decode(name,*_symbols(cache,name))


def check_pilot(cache=CACHE):
    """Rebuild only the development condition and compare with the original archive."""
    from io import BytesIO
    with threadpool_limits(limits=1):
        lag,y,codes = _symbols(cache,PILOT)
        with np.load(BytesIO(_checked(cache,DEMO)),allow_pickle=False) as z:
            expected = z["input"].ravel()
            if (lag!=int(z["delay"]) or not np.array_equal(codes,_codes(z["tx_bits"]))
                    or not np.allclose(POINTS[codes[:len(y)]],z["label"].ravel(),atol=1e-14,rtol=0.)
                    or not np.allclose(y,expected,atol=1e-13,rtol=0.)):
                raise ArithmeticError("Different pilot alignment or constellation")
        a = _decode(PILOT,lag,y,codes)
        return dict(a.metadata,max_rx_discrepancy=float(np.abs(y-expected).max()),
                    errors_7=int(np.sum(a.rx7!=a.tx)),errors_21=int(np.sum(a.rx21!=a.tx)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=("fetch","fetch-pilot","check-pilot"))
    cli.add_argument("--cache",type=Path,default=CACHE)
    args = cli.parse_args()
    if args.command=="check-pilot":
        print(json.dumps(check_pilot(args.cache),indent=2))
    else:
        print("Verified raw files",fetch(args.cache,args.command=="fetch-pilot"))
