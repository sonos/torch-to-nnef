import subprocess
import tarfile

import pytest

from torch_to_nnef import TractNNEF
from torch_to_nnef.exceptions import T2NErrorTract

DECODER = """
version 1.0;
extension tract_registry tract_core;
extension tract_registry tract_transformers;
extension tract_symbol P;
extension tract_symbol S;
graph main(pk, pv, q, k, v) -> (y, keys, values) {
 pk = external(shape=[1,2,P,64]);
 pv = external(shape=[1,2,P,64]);
 q = external(shape=[1,2,S,64]);
 k = external(shape=[1,2,S,64]);
 v = external(shape=[1,2,S,64]);
 keys = concat([pk,k], axis=2);
 values = concat([pv,v], axis=2);
 y = tract_transformers_sdpa(q,keys,values,scale=0.125,
        datum_type='f32',acc_datum_type='f32',is_causal=true);
}
"""


@pytest.mark.parametrize(
    "version,bits", [("0.23.0", None), ("0.23.5", 4), ("0.23.5", 8)]
)
def test_decoder_cache(tmp_path, version, bits):
    cli = TractNNEF(version).tract_cli
    src = tmp_path / "decoder.nnef"
    src.mkdir()
    (src / "graph.nnef").write_text(DECODER)
    out = cli.optimize_kv_cache(src, tmp_path / "cached.nnef.tar", bits=bits)
    with tarfile.open(out) as archive:
        graph = archive.extractfile("graph.nnef").read().decode()
    assert "(q, k, v) -> (y)" in graph
    assert graph.count("dyn_kv_cache(") == 2
    if bits:
        assert graph.count(f"bits = {bits},") == 2
    subprocess.run([cli.tract_path, out, "--opl", "dump"], check=True)


@pytest.mark.parametrize("version,bits", [("0.22.1", None), ("0.23.4", 4)])
def test_old_cache_target(tmp_path, version, bits):
    with pytest.raises(T2NErrorTract, match="requires tract"):
        TractNNEF(version).tract_cli.optimize_kv_cache(
            tmp_path, tmp_path / "model.nnef.tar", bits=bits
        )


def test_unmatched_cache_keeps_destination(tmp_path):
    cli = TractNNEF("0.23.11").tract_cli
    src = tmp_path / "plain.nnef"
    src.mkdir()
    (src / "graph.nnef").write_text(
        "version 1.0; graph main(x) -> (y) {"
        "x = external(shape=[1]); y = exp(x); }"
    )
    out = tmp_path / "existing.nnef.tar"
    out.write_bytes(b"original")
    with pytest.raises(T2NErrorTract, match="No matching"):
        cli.optimize_kv_cache(src, out)
    assert out.read_bytes() == b"original"
