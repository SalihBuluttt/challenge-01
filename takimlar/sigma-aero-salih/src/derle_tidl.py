#!/usr/bin/env python3
import argparse
import glob
import os
import shutil
import numpy as np
import onnxruntime as ort

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    import cv2
    HAS_PIL = False


def load_rgb_float(path: str, width: int = 320, height: int = 240) -> np.ndarray:
    if HAS_PIL:
        img = Image.open(path).convert("RGB").resize((width, height), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description="Zero-DCE++ TIDL derleme betigi")
    parser.add_argument("--model", required=True)
    parser.add_argument("--kalibrasyon", required=True, help="low/ goruntulerinin bulundugu klasor")
    parser.add_argument("--artifacts", required=True, help="Derlenmis TIDL cikti klasoru")
    parser.add_argument("--bits", type=int, default=8, choices=[8, 16])
    args = parser.parse_args()

    available = ort.get_available_providers()
    print("Mevcut ONNX Runtime saglayicilari:", available)
    if "TIDLCompilationProvider" not in available:
        raise RuntimeError(
            "TIDLCompilationProvider bulunamadi! Ortam degiskenlerini (/opt/t3-edgeai-env) kontrol edin."
        )

    img_paths = sorted(glob.glob(os.path.join(args.kalibrasyon, "*")))[:10]
    if not img_paths:
        raise RuntimeError(f"Kalibrasyon goruntusu bulunamadi: {args.kalibrasyon}")

    if os.path.exists(args.artifacts):
        shutil.rmtree(args.artifacts)
    os.makedirs(args.artifacts, exist_ok=True)

    compile_options = {
        "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
        "artifacts_folder": args.artifacts,
        "tensor_bits": args.bits,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(img_paths),
        "advanced_options:calibration_iterations": 3,
        "debug_level": 1,
    }

    print(f"Derleme basliyor ({args.bits}-bit, {len(img_paths)} kalibrasyon karesi)...")
    sess = ort.InferenceSession(
        args.model,
        providers=[("TIDLCompilationProvider", compile_options), "CPUExecutionProvider"],
    )
    input_name = sess.get_inputs()[0].name

    for idx, path in enumerate(img_paths, 1):
        inp = np.transpose(load_rgb_float(path), (2, 0, 1))[None, ...]
        sess.run(None, {input_name: inp})
        print(f"  Kalibrasyon {idx}/{len(img_paths)} tamam")

    print(f"Derleme bitti -> {args.artifacts}")
    print("Uretilen dosyalar:", os.listdir(args.artifacts))


if __name__ == "__main__":
    main()