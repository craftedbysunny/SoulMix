#!/usr/bin/env python3
"""Reproducibly export the actual pinned original models with synthetic parity.
The HTDemucs graph is the installed official forward source, unmodified except
for the already-ported original complex STFT/iSTFT boundary. No new separator,
mel detector, transition algorithm, remote audio or protected music is used.
Graph serialization SHA may vary; exact checkpoint identity and parity gate
are mandatory before a generated APK can include these assets.
"""
import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import struct
import textwrap
import types

import numpy as np
from fetch_models import CUE_REV, PROCESSOR_REV, CUE_SHA, DEMUCS_SHA, DEMUCS_NAME, sha256

UPSTREAM = "b2d4df969e4d999905145cb17bc48b137b666b8b"
EXPECTED_TABLES = "337fe0a4f491c0c215c9895ab69a85ddee96904f35acfc6462c29f69f8436de4"
EXPECTED_RHYTHM = "ac731832a9c3585e15c48b96defd3923a4f98f90f61d298460d62923302c3f16"

def assert_checkpoint(root):
    assert sha256(root / "cue-detr/model.safetensors") == CUE_SHA
    assert sha256(root / "torch/hub/checkpoints" / DEMUCS_NAME) == DEMUCS_SHA

def session(path, threads):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])

def export_cue(root, out, threads):
    import torch
    import librosa
    import scipy.signal
    import matplotlib
    from transformers import DetrImageProcessor, DetrForObjectDetection
    import onnx

    processor = DetrImageProcessor.from_pretrained(
        root / "cue-processor", local_files_only=True)
    # Avoid downloading initializer-only timm weights. The actual pinned
    # safetensors must contain every required model parameter; reject missing
    # or mismatched keys rather than substituting an untrained backbone.
    trained, diagnostics = DetrForObjectDetection.from_pretrained(
        root / "cue-detr", local_files_only=True, use_safetensors=True,
        use_pretrained_backbone=False, output_loading_info=True)
    if diagnostics.get("missing_keys") or diagnostics.get("mismatched_keys"):
        raise RuntimeError(f"Original CUE-DETR checkpoint incomplete: {diagnostics}")
    trained.eval()

    class CueExport(torch.nn.Module):
        def __init__(self, trained):
            super().__init__()
            self.model = trained
        def forward(self, pixel_values):
            result = self.model(pixel_values=pixel_values)
            return result.logits, result.pred_boxes

    model = CueExport(trained).eval()
    rng = np.random.default_rng(20261229)
    x = torch.from_numpy(rng.normal(0, .8, (1,3,128,355)).astype("float32"))
    path = out / "cue-detr-fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(model, x, str(path), opset_version=17,
                          input_names=["pixel_values"],
                          output_names=["logits","pred_boxes"],
                          do_constant_folding=True)
    onnx.checker.check_model(str(path))
    runner = session(path, threads)
    max_logit = max_box = 0.0
    for data in (x, torch.from_numpy(rng.uniform(-2,2,(1,3,128,355)).astype("float32"))):
        with torch.no_grad():
            expect = model(data)
        actual = runner.run(["logits","pred_boxes"], {"pixel_values": data.numpy()})
        logit = float(np.max(np.abs(actual[0]-expect[0].numpy())))
        box = float(np.max(np.abs(actual[1]-expect[1].numpy())))
        max_logit = max(max_logit, logit)
        max_box = max(max_box, box)
        np.testing.assert_allclose(actual[0], expect[0].numpy(), rtol=1e-4, atol=2e-4)
        np.testing.assert_allclose(actual[1], expect[1].numpy(), rtol=1e-4, atol=2e-5)
    assert max_logit <= 2e-4 and max_box <= 2e-5
    # Exact upstream mel, Hann, HF normalization and matplotlib RGB LUT
    # used by native CUE preprocessing. Explicit little-endian runtime binary.
    mel = librosa.filters.mel(sr=22050,n_fft=2048,n_mels=128,dtype=np.float32)
    hann = scipy.signal.get_window("hann",2048,fftbins=True).astype("<f4")
    mean = np.asarray(processor.image_mean,dtype="<f4")
    std = np.asarray(processor.image_std,dtype="<f4")
    lut = matplotlib.colormaps["viridis"](np.linspace(0.,1.,256),bytes=True)[:,:3]
    with (out / "cue-preprocess-tables.bin").open("wb") as f:
        f.write(b"AMCT"+struct.pack("<I",1))
        for v in (mel,hann,mean,std):
            f.write(np.asarray(v,dtype="<f4").tobytes(order="C"))
        f.write(np.ascontiguousarray(lut,np.uint8).tobytes())
    assert (out / "cue-preprocess-tables.bin").stat().st_size == 533792
    mel44 = librosa.filters.mel(sr=44100,n_fft=2048,n_mels=128,dtype=np.float32)
    np.asarray(mel44,dtype="<f4").tofile(out/"rhythm-mel-44100.bin")
    assert sha256(out/"cue-preprocess-tables.bin") == EXPECTED_TABLES, "Original cue table bytes changed"
    # CPU/libm implementations can round a mel-filter coefficient differently.
    # Keep the verified canonical original binary: compare the regenerated
    # table numerically and require its exact reference SHA before copying.
    rhythm_path = out/"rhythm-mel-44100.bin"
    if sha256(rhythm_path) != EXPECTED_RHYTHM:
        reference = Path(__file__).resolve().parents[2]/"verification"/"canonical-rhythm-mel-44100.bin"
        assert sha256(reference) == EXPECTED_RHYTHM, "Canonical rhythm table checksum mismatch"
        generated = np.fromfile(rhythm_path, dtype="<f4")
        canonical = np.fromfile(reference, dtype="<f4")
        assert generated.shape == canonical.shape == (128*1025,)
        np.testing.assert_allclose(generated, canonical, rtol=1e-5, atol=1e-8)
        rhythm_path.write_bytes(reference.read_bytes())
    assert sha256(rhythm_path) == EXPECTED_RHYTHM, "Original rhythm table bytes changed"
    report={"max_logit_abs_error":max_logit,"max_box_abs_error":max_box,
            "cue_checkpoint_sha256":CUE_SHA,"preprocess_original_bytes_exact":True}
    print(json.dumps(report),flush=True)
    del runner, model, trained
    gc.collect()
    return report

def split_official_forward(model):
    """Extract the official Demucs 4.0.1 HTDemucs.forward from its installed
    source, fail closed on any upstream code drift. Keep original weights,
    normalizations, encoders, cross-transformer, decoders and time branch.
    Only move complex STFT/iSTFT outside the ONNX graph."""
    import demucs.htdemucs as module
    original=textwrap.dedent(inspect.getsource(type(model).forward))
    if original.count("def forward(self, mix):")!=1:
        raise RuntimeError("Unexpected HTDemucs forward signature")
    code=original.replace("def forward(self, mix):",
                          "def forward_tensor(self, mix, spectrum_real_channels):",1)
    old="    z = self._spec(mix)\n    mag = self._magnitude(z).to(mix.device)"
    if code.count(old)!=1:
        raise RuntimeError("Original STFT boundary changed")
    code=code.replace(old,"    mag = spectrum_real_channels.to(mix.device)",1)
    begin=code.index("    # to cpu as mps doesnt support complex numbers")
    end=code.index("    if self.use_train_segment:\n        if self.training:\n            xt = xt.view",begin)
    code=code[:begin]+"    predicted_spectrum_real_channels = x\n"+code[end:]
    tail="    x = xt + x\n    if length_pre_pad:\n        x = x[..., :length_pre_pad]\n    return x"
    if code.count(tail)!=1:
        raise RuntimeError("Original reconstruction boundary changed")
    code=code.replace(tail,"    return predicted_spectrum_real_channels, xt",1)
    ns=dict(vars(module))
    exec(compile(code,"<pinned-demucs-4.0.1-forward-tensor>","exec"),ns)
    fn=types.MethodType(ns["forward_tensor"],model)
    return fn,code

def disable_fused_attention():
    """Use the official unfused MHA path only during FP32 graph export.
    Torch 2.2.2 fused aten::_native_multi_head_attention cannot be exported.
    This does not change the trained attention weights or math."""
    import torch
    if hasattr(torch.backends,"mha") and hasattr(torch.backends.mha,"set_fastpath_enabled"):
        torch.backends.mha.set_fastpath_enabled(False)
        return
    forward=torch.nn.MultiheadAttention.forward
    code=textwrap.dedent(inspect.getsource(forward))
    anchor="    if not why_not_fast_path:\n        tensor_args = ("
    if code.count(anchor)!=1:
        raise RuntimeError("Pinned PyTorch fastpath anchor changed")
    code=code.replace(anchor,'    why_not_fast_path = "ONNX uses the official unfused path"\n'+anchor,1)
    ns=dict(forward.__globals__)
    exec(compile(code,"<pinned-torch-2.2.2-unfused-attention>","exec"),ns)
    torch.nn.MultiheadAttention.forward=ns["forward"]

def export_demucs(root,out,threads):
    import torch
    import onnx
    from demucs.pretrained import get_model
    os.environ["TORCH_HOME"]=str(root/"torch")
    bag=get_model("htdemucs")
    assert len(bag.models)==1
    orig=bag.models[0].eval()
    assert orig.cac and orig.use_train_segment
    assert orig.samplerate==44100 and orig.audio_channels==2
    assert list(orig.sources)==["drums","bass","other","vocals"]
    frames=int(orig.segment*orig.samplerate)
    assert frames==343980 and orig.nfft==4096 and orig.hop_length==1024
    tensor,source=split_official_forward(orig)
    # Retain source extraction for reproducibility; it is text and never a model.
    (out/"htdemucs_tensor_forward.py").write_text(source)
    class TensorExport(torch.nn.Module):
        def __init__(self, original):
            super().__init__()
            self.original=original
        def forward(self,waveform,spectrum_real_channels):
            return tensor(waveform,spectrum_real_channels)
    graph=TensorExport(orig).eval()
    rng=np.random.default_rng(20261230)
    wave=torch.from_numpy(rng.normal(0,.01,(1,2,frames)).astype("float32"))
    with torch.no_grad():
        z=orig._spec(wave); spec=orig._magnitude(z)
        assert tuple(spec.shape)==(1,4,2048,336)
        expected=orig(wave)
        pred,branch=graph(wave,spec)
        reconstruct=orig._ispec(orig._mask(z,pred),frames)+branch
        split_error=float((reconstruct-expected).abs().max())
        assert split_error<=1e-7
    disable_fused_attention()
    with torch.no_grad():
        p0,t0=graph(wave,spec)
        unfused=orig._ispec(orig._mask(z,p0),frames)+t0
        unfused_error=float((unfused-expected).abs().max())
        assert unfused_error<=3e-4
    path=out/"htdemucs-tensor-fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(graph,(wave,spec),str(path),opset_version=17,
            input_names=["waveform","spectrum_real_channels"],
            output_names=["predicted_spectrum_real_channels","time_branch"],
            do_constant_folding=True)
    onnx.checker.check_model(str(path))
    runner=session(path,threads)
    actual=runner.run(["predicted_spectrum_real_channels","time_branch"],
       {"waveform":wave.numpy(),"spectrum_real_channels":spec.numpy()})
    assert actual[0].shape==(1,4,4,2048,336) and actual[1].shape==(1,4,2,frames)
    with torch.no_grad():
        got=orig._ispec(orig._mask(z,torch.from_numpy(actual[0])),frames)+torch.from_numpy(actual[1])
        error=float((got-expected).abs().max())
        assert error<=3e-4,f"Original HTDemucs parity error {error}"
    report={"split_reconstruction_error":split_error,"official_unfused_error":unfused_error,
            "onnx_reconstruction_max_abs_error":error,"actual_stems":list(orig.sources),
            "checkpoint_sha256":DEMUCS_SHA,"frames":frames}
    print(json.dumps(report),flush=True)
    del runner,graph,orig,bag
    gc.collect()
    return report

def write_manifest(out,cue,demucs):
    names=("cue-detr-fp32.onnx","htdemucs-tensor-fp32.onnx",
           "cue-preprocess-tables.bin","rhythm-mel-44100.bin")
    manifest={"schema":1,"upstream":UPSTREAM,"cue_revision":CUE_REV,
              "processor_revision":PROCESSOR_REV,
              "cue_checkpoint_sha256":CUE_SHA,"demucs_checkpoint_sha256":DEMUCS_SHA,
              "files":{name:{"sha256":sha256(out/name),"size":(out/name).stat().st_size}
                       for name in names},
              "parity":{"cue":cue,"demucs":demucs}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print("Original model export manifest and numerical parity verified.",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--only",choices=["cue","demucs","both"],default="both")
    args=ap.parse_args()
    root=args.models.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.environ["TORCH_HOME"]=str(root/"torch")
    import torch
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    assert_checkpoint(root)
    if args.only in ("cue","both"):
        r=export_cue(root,out,args.threads)
        (out/"cue-parity.json").write_text(json.dumps(r,indent=2)+"\n")
    if args.only in ("demucs","both"):
        r=export_demucs(root,out,args.threads)
        (out/"htdemucs-parity.json").write_text(json.dumps(r,indent=2)+"\n")
    if all((out/n).is_file() for n in ("cue-parity.json","htdemucs-parity.json")):
        write_manifest(out,json.loads((out/"cue-parity.json").read_text()),
                       json.loads((out/"htdemucs-parity.json").read_text()))

if __name__=="__main__":
    main()
