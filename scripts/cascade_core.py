"""
cascade_core.py — Son hat (T-IM revizyonu)
=========================================
Dogruluk ve hiz scriptleri AYNI on-isleme ve modelleri bu modulden kullanir.

Ilkeler
  * Goruntu BIR kez okunur (torchvision.io, CPU) ve GPU'ya tasinir; uc dalin
    (VLM, DINO-HR, DINO-LR) yeniden boyutlandirma + normalizasyonu GPU'da yapilir.
  * VLM metin kodlayicisi yalnizca prompt'lari kodlamak icin kullanilir, sonra bellekten silinir.
  * VLM istege bagli fp16 calisir (--vlm_fp16).
  * VLM on-islemesi, modelin kendi torchvision Compose'undan (Resize/CenterCrop/Normalize)
    otomatik cikarilir; bilinmeyen bir adim varsa hata verir (sessiz farklilik olmasin).

Stage-1 (VLM) secimi:
  clip_b16             : OpenAI CLIP ViT-B/16
  siglip / siglip2     : open_clip SO400M (eski scriptlerle ayni)
  oc:<arch>|<pretrained> : herhangi bir open_clip modeli, orn. "oc:ViT-B-16-SigLIP2|webli"
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

DINO_HF = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"
N_REGISTER = 4
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)

NORMAL_TEMPLATES = [
    "a photo of a {cls} without any defects", "a photo of a good {cls}", "a flawless {cls}",
    "a {cls} in perfect condition", "a normal {cls}", "a photo of a {cls} without any damage",
    "a {cls} with no visible defects"]
ANOMALY_TEMPLATES = [
    "a photo of a {cls} with defects", "a damaged {cls}", "a {cls} with surface anomaly",
    "a defective {cls}", "a photo of a broken {cls}", "a {cls} with visible damage",
    "a {cls} that has anomalies"]
CLASSNAME = {"ksdd2": "electrical commutator surface"}
SIGLIP_ARCH = {"siglip": ("ViT-SO400M-14-SigLIP-384", "webli"),
               "siglip2": ("ViT-SO400M-14-SigLIP2-378", "webli")}


def classname(cat):
    return CLASSNAME.get(cat, cat.replace("_", " "))


# ------------------------------------------------------------------ goruntu okuma
PERTURB = None   # G2 (PIPELINE_SPEC 6c): perturbation code applied right after decoding, e.g. "gain:0.6"; None = off


def read_image(path, device):
    """uint8 (3,H,W) GPU tensoru. torchvision.io; olmazsa PIL. PERTURB ayarliysa okumadan hemen sonra uygulanir."""
    try:
        from torchvision.io import ImageReadMode, decode_image, read_file
        x = decode_image(read_file(path), mode=ImageReadMode.RGB)
    except Exception:
        from PIL import Image
        x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)
    if PERTURB:
        import perturb
        x = perturb.apply_chw(x, PERTURB, path)
    return x.to(device, non_blocking=True)


# ------------------------------------------------------------------ GPU on-isleme
def _pil_like(x):
    """PIL yeniden boyutlandirma uint8 cikti verir: [0,1]'e kirp ve 1/255'e yuvarla (eski hatla esdegerlik)."""
    return x.mul(255.0).round_().clamp_(0.0, 255.0).div_(255.0)


class GpuPrep:
    """Adim listesi: ('resize_short', s, mode) | ('resize', (h,w), mode) | ('center_crop', (h,w)) | ('norm', mean, std)"""

    def __init__(self, steps, name=""):
        self.steps, self.name = steps, name

    def __call__(self, x_u8):                      # (3,H,W) uint8 cuda -> (1,3,h,w) float
        x = x_u8.unsqueeze(0).float().div_(255.0)
        for st in self.steps:
            if st[0] == "resize_short":
                s, mode = st[1], st[2]
                h, w = x.shape[-2:]
                if h <= w:
                    nh, nw = s, int(s * w / h)
                else:
                    nh, nw = int(s * h / w), s
                x = _pil_like(F.interpolate(x, size=(nh, nw), mode=mode, antialias=True, align_corners=False))
            elif st[0] == "resize":
                x = _pil_like(F.interpolate(x, size=st[1], mode=st[2], antialias=True, align_corners=False))
            elif st[0] == "center_crop":
                th, tw = st[1]
                h, w = x.shape[-2:]
                top, left = int(round((h - th) / 2.0)), int(round((w - tw) / 2.0))
                x = x[..., top:top + th, left:left + tw]
            elif st[0] == "norm":
                m = torch.tensor(st[1], device=x.device).view(1, 3, 1, 1)
                s = torch.tensor(st[2], device=x.device).view(1, 3, 1, 1)
                x = (x - m) / s
        return x


def prep_from_torchvision(compose):
    """Modelin kendi torchvision Compose'undan GPU adimlari cikarir."""
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode as IM
    mode_map = {IM.BICUBIC: "bicubic", IM.BILINEAR: "bilinear", IM.NEAREST: "nearest"}
    steps = []
    for t in compose.transforms:
        n = type(t).__name__
        if isinstance(t, T.Resize):
            mode = mode_map[t.interpolation]
            if isinstance(t.size, int) or (isinstance(t.size, (list, tuple)) and len(t.size) == 1):
                s = t.size if isinstance(t.size, int) else t.size[0]
                steps.append(("resize_short", int(s), mode))
            else:
                steps.append(("resize", (int(t.size[0]), int(t.size[1])), mode))
        elif isinstance(t, T.CenterCrop):
            sz = t.size if isinstance(t.size, (list, tuple)) else (t.size, t.size)
            steps.append(("center_crop", (int(sz[0]), int(sz[-1]))))
        elif isinstance(t, T.Normalize):
            steps.append(("norm", tuple(float(v) for v in t.mean), tuple(float(v) for v in t.std)))
        elif isinstance(t, T.ToTensor) or n in ("_convert_to_rgb", "Lambda", "function", "MaybeToTensor",
                                                "MaybeConvertMode", "ConvertImageDtype", "PILToTensor"):
            # Renk modu donusumu / tensore cevirme: goruntu zaten RGB okunuyor ve [0,1] float yapiliyor
            if n == "MaybeConvertMode" and getattr(t, "mode", "RGB") not in (None, "RGB"):
                raise ValueError(f"MaybeConvertMode RGB disi mod istiyor: {t.mode}")
            continue
        elif callable(t) and getattr(t, "__name__", "") in ("_convert_to_rgb", "_convert_image_to_rgb"):
            continue
        else:
            raise ValueError(f"Desteklenmeyen on-isleme adimi: {n} ({t}) — sessiz farklilik olmamasi icin durduruldu")
    return GpuPrep(steps, "vlm")


def dino_prep(size):
    return GpuPrep([("resize", (size, size), "bilinear"), ("norm", IMNET_MEAN, IMNET_STD)], f"dino{size}")


# ------------------------------------------------------------------ modeller
def _input_dtype(visual):
    """Gorsel kodlayicinin GIRIS veri tipi. OpenAI CLIP GPU'da conv/linear katmanlarini fp16'ya cevirir
    ama class_embedding gibi parametreleri fp32 birakir; bu yuzden ilk evrisim katmanina bakilir
    (CLIP'in kendi encode_image'i de boyle yapar: self.visual.conv1.weight.dtype)."""
    conv1 = getattr(visual, "conv1", None)
    if conv1 is not None and hasattr(conv1, "weight"):
        return conv1.weight.dtype
    for m in visual.modules():
        if isinstance(m, torch.nn.Conv2d):
            return m.weight.dtype
    return next(visual.parameters()).dtype


class Pipeline:
    def __init__(self, stage1, categories, lr_size=224, hr_size=512, vlm_fp16=False, device="cuda",
                 hf_token=None, load_vlm=True, load_dino=True, keep_cpu_preprocess=False):
        self.device, self.stage1, self.vlm_fp16 = device, stage1, vlm_fp16
        self.lr_size, self.hr_size = lr_size, hr_size
        self.text = {}
        self.vlm_cpu_pre = None
        if load_vlm:
            self._load_vlm(stage1, categories, keep_cpu_preprocess)
        if load_dino:
            from transformers import AutoModel
            self.dino = AutoModel.from_pretrained(DINO_HF, revision=DINO_REVISION, dtype=torch.float32,
                                                  token=hf_token or os.environ.get("HF_TOKEN", "")).to(device).eval()
            self.prep_hr, self.prep_lr = dino_prep(hr_size), dino_prep(lr_size) if lr_size else None

    # -- VLM: metinleri kodla, metin kulesini sil
    @torch.no_grad()
    def _load_vlm(self, stage1, categories, keep_cpu_preprocess):
        dev = self.device
        if stage1 == "clip_b16":
            import clip
            model, pre = clip.load("ViT-B/16", device=dev)
            tok = clip.tokenize
        else:
            import open_clip
            if stage1.startswith("oc:"):
                arch, pretrained = stage1[3:].split("|")
            else:
                arch, pretrained = SIGLIP_ARCH[stage1]
            model, _, pre = open_clip.create_model_and_transforms(arch, pretrained=pretrained, device=dev)
            tok = open_clip.get_tokenizer(arch)
        model.eval()
        self.vlm_prep = prep_from_torchvision(pre)
        if keep_cpu_preprocess:
            self.vlm_cpu_pre = pre
        for c in categories:
            name = classname(c)
            embs = []
            for tm in (NORMAL_TEMPLATES, ANOMALY_TEMPLATES):
                e = F.normalize(model.encode_text(tok([x.format(cls=name) for x in tm]).to(dev)).float(), dim=-1)
                embs.append(F.normalize(e.mean(0), dim=0))
            self.text[c] = (embs[0], embs[1])                       # (normal, anomaly), cuda float
        self.vlm_params_total = sum(p.numel() for p in model.parameters())
        self.vlm = model.visual
        self.vlm_dtype = _input_dtype(self.vlm)
        if self.vlm_fp16:
            self.vlm = self.vlm.half()
            self.vlm_dtype = torch.float16
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
        self.vlm_params_visual = sum(p.numel() for p in self.vlm.parameters())

    @torch.no_grad()
    def vlm_embed(self, x_prep):
        f = self.vlm(x_prep.to(self.vlm_dtype))
        if isinstance(f, (tuple, list)):
            f = f[0]
        return F.normalize(f.float(), dim=-1)[0]

    @torch.no_grad()
    def dino_tokens(self, x_prep):
        pt = self.dino(pixel_values=x_prep).last_hidden_state[0, 1 + N_REGISTER:, :].float()
        return F.normalize(pt, dim=-1)

    # tek okuma -> uc dal
    @torch.no_grad()
    def features(self, path, want=("vlm", "hr", "lr")):
        x = read_image(path, self.device)
        out = {}
        if "vlm" in want:
            out["vlm"] = self.vlm_embed(self.vlm_prep(x))
        if "hr" in want:
            out["hr"] = self.dino_tokens(self.prep_hr(x))
        if "lr" in want and self.prep_lr is not None:
            out["lr"] = self.dino_tokens(self.prep_lr(x))
        return out



def calib_threshold(cal, q, rule="conformal"):
    """Threshold from N normal calibration scores.
    conformal : split-conformal order statistic X_(ceil((N+1)q)) -> E[FAR] <= 1-q under exchangeability
                (primary rule since 26 Nov 2026, PIPELINE_SPEC.md par. 3)
    linear    : numpy linear-interpolation quantile (rule used before 26 Nov 2026)"""
    c = np.sort(np.asarray(cal, dtype=float))
    if rule == "linear":
        return float(np.quantile(c, q))
    if rule != "conformal":
        raise ValueError(f"unknown threshold rule: {rule}")
    k = min(len(c), int(np.ceil((len(c) + 1) * q - 1e-9)))
    return float(c[k - 1])


def knn_dist(q, bank, k=5):
    return (1.0 - (q @ bank.T).topk(k, dim=1).values).mean(1)


def hr_map(d, out=256):
    hw = int(np.sqrt(d.numel()))
    m = d.view(1, 1, hw, hw)
    return F.interpolate(m, size=(out, out), mode="bilinear", align_corners=False)[0, 0]


# ------------------------------------------------------------------ oz-test
def selftest(stage1, paths, lr_size=224, hr_size=512, vlm_fp16=False):
    """GPU on-isleme vs eski CPU (torchvision/PIL) on-isleme: piksel ve gomme farklari."""
    import torchvision.transforms as T
    from PIL import Image
    pipe = Pipeline(stage1, ["bottle"], lr_size, hr_size, vlm_fp16=vlm_fp16, keep_cpu_preprocess=True)
    cpu_dino = {s: T.Compose([T.Resize((s, s)), T.ToTensor(), T.Normalize(IMNET_MEAN, IMNET_STD)])
                for s in (hr_size, lr_size)}
    rows = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        x = read_image(p, pipe.device)
        g_v, c_v = pipe.vlm_prep(x), pipe.vlm_cpu_pre(img).unsqueeze(0).to(pipe.device)
        g_h, c_h = pipe.prep_hr(x), cpu_dino[hr_size](img).unsqueeze(0).to(pipe.device)
        g_l, c_l = pipe.prep_lr(x), cpu_dino[lr_size](img).unsqueeze(0).to(pipe.device)
        ev = float((pipe.vlm_embed(g_v) * pipe.vlm_embed(c_v)).sum())
        eh = float((pipe.dino_tokens(g_h) * pipe.dino_tokens(c_h)).sum(1).mean())
        el = float((pipe.dino_tokens(g_l) * pipe.dino_tokens(c_l)).sum(1).mean())
        rows.append(dict(img=os.path.basename(p), shape_ok=(g_v.shape == c_v.shape and g_h.shape == c_h.shape),
                         vlm_px_maxdiff=float((g_v - c_v).abs().max()), hr_px_meandiff=float((g_h - c_h).abs().mean()),
                         cos_vlm=ev, cos_hr_patch=eh, cos_lr_patch=el))
    return rows
