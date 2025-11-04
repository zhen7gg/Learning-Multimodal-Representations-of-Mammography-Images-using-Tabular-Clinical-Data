# inspect_image_encoder.py
import argparse, io, os, sys, tarfile, torch

def smart_load_checkpoint(path):
    """
    Load a checkpoint whether it's:
      - a PyTorch checkpoint (zip format; any extension), or
      - a real tar archive containing a .pth/.pt/.ckpt file.
    """
    # 1) Try torch.load directly
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        pass

    # 2) Try as a real tar archive
    if tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as tf:
            # Prefer model-like files inside the tar
            cands = [m for m in tf.getmembers()
                     if m.isfile() and any(m.name.endswith(s) for s in (".pth", ".pt", ".ckpt", ".bin"))]
            if not cands:
                # Fallback: any regular file
                cands = [m for m in tf.getmembers() if m.isfile()]
            if not cands:
                raise RuntimeError("TAR has no loadable files.")
            fobj = tf.extractfile(cands[0])
            data = fobj.read()
            bio = io.BytesIO(data)
            return torch.load(bio, map_location="cpu")

    raise RuntimeError("Not a torch checkpoint and not a readable TAR: " + path)

def pick_state_dict(ckpt):
    """
    Extract a plain state_dict (name -> tensor) from common checkpoint layouts.
    """
    if isinstance(ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model", "module"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
        # Already looks like a state_dict
        if ckpt and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    keys = list(ckpt.keys())[:20] if isinstance(ckpt, dict) else []
    raise RuntimeError(f"Could not find a state_dict in checkpoint. Top-level keys: {keys}")

def filter_encoder_keys(sd):
    """
    Keep only the image encoder parameters by stripping common prefixes.
    Returns (filtered_state_dict, used_prefix).
    """
    prefixes = [
        "image_encoder.", "visual.", "backbone.", "encoder.",
        "model.visual.", "model.backbone.", "module.image_encoder."
    ]
    for pref in prefixes:
        enc = {k[len(pref):]: v for k, v in sd.items() if k.startswith(pref)}
        if enc:
            return enc, pref
    # Fallback: assume the whole dict is the encoder
    return sd, ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to checkpoint (e.g., b5-model-best-epoch-7.tar)")
    ap.add_argument("--print-only", action="store_true",
                    help="Print encoder param names/shapes; do not build a model")
    ap.add_argument("--try-build", action="store_true",
                    help="Try to build Mammo-CLIP's image encoder and load weights")
    ap.add_argument("--arch", default=None,
                    help="Optional arch hint for Mammo-CLIP loader (e.g., vit_base_patch16_224 or 'b5')")
    args = ap.parse_args()

    # 1) Load checkpoint
    ckpt = smart_load_checkpoint(args.ckpt)

    # 2) Get state_dict
    state = pick_state_dict(ckpt)

    # 3) Extract image-encoder subset
    enc_state, used_pref = filter_encoder_keys(state)
    print(f"[info] Found {len(enc_state)} encoder tensors (prefix: '{used_pref or '<none>'}').")

    # 4) Quick summary
    total = 0
    for i, (n, p) in enumerate(enc_state.items()):
        total += p.numel()
        if i < 20:
            print(f"{n:60s} {tuple(p.shape)}")
    print(f"[info] Total encoder parameters: {total:,}")

    if args.print_only:
        return

    if args.try_build:
        # Import Mammo-CLIP helper only if requested
        try:
            from breastclip.model.modules import load_image_encoder
        except Exception as e:
            print("[error] Could not import breastclip.model.modules.load_image_encoder. "
                  "Add repo to PYTHONPATH or install it.")
            print("        Error:", e)
            sys.exit(1)

        # Build encoder (arch hint optional; depends on repo)
        encoder = load_image_encoder(args.arch) if args.arch else load_image_encoder()

        missing, unexpected = encoder.load_state_dict(enc_state, strict=False)
        print(f"[info] Loaded into encoder. Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
        if missing:
            print("  missing (first 10):", missing[:10])
        if unexpected:
            print("  unexpected (first 10):", unexpected[:10])

        # Show a few live module params
        print("[info] Encoder summary:", encoder.__class__)
        for i, (n, p) in enumerate(encoder.named_parameters()):
            if i < 10:
                print(f"{n:60s} {tuple(p.shape)}")

if __name__ == "__main__":
    main()
