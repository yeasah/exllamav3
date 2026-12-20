"""
Inference backends. Each backend runs the full test set and hands per-row logits
[1, len, vocab] on the compute device to a callback, one row at a time, so full-model logits
never accumulate.

Effective bits-per-weight is computed to one convention across all formats, so the x-axis is an
apples-to-apples comparison:

  - layer bpw   = stored bits of the weight matrices (>= 2 dims) outside the embedding and the
                  output head, divided by their element count. Includes every storage overhead
                  of the format (scales, codebooks, sign flips, group metadata where they are
                  materialized as part of the tensor's storage).
  - excluded    = embeddings, norm weights, biases, and MoE router gates (tiny, always kept
                  high-precision, and represented inconsistently across formats).
  - head bpw    = the lm_head / output matrix; falls back to the embedding matrix's storage for
                  tied-embedding models.
  - vram_gb     = layer + head stored bytes.
"""

import os
import sys

import torch

from exllamav3.util.memory import free_mem
from exllamav3.util.progress import ProgressBar


class _Options(dict):
    """Model options with a record of which keys the backend actually read, so open_backend
    can echo the settings in force and flag options that no code path consumed"""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.used = set()
    def get(self, key, default = None):
        self.used.add(key)
        return super().get(key, default)
    def __getitem__(self, key):
        self.used.add(key)
        return super().__getitem__(key)
    def unused(self):
        return [k for k in self if k not in self.used]

# Substrings identifying MoE router gate matrices per naming scheme (2D but excluded: tiny and
# stored unquantized in some formats but quantized in others)
HF_ROUTER_KEYS = (".mlp.gate.weight", ".block_sparse_moe.gate.weight", ".router.weight", ".feed_forward.gate.weight")
GGUF_ROUTER_KEYS = ("ffn_gate_inp.weight",)


#: A second, independent noise-floor draw: 0 is the original seeding, and keys and caches are unchanged for it.
#: Set from the project's `noise_salt` (qbench.py), for asking how much of a per-token floor is that one draw
NOISE_SALT = 0


def noise_seed(row: int, layer: int) -> int:
    """The floor's noise seed for one row at one layer: keyed to both, so grouping and row order leave it unchanged"""
    return 1 + 1_000_003 * row + layer + 1_000_000_007 * NOISE_SALT


def row_views(ids: torch.Tensor, lengths: list[int] | None) -> list[torch.Tensor]:
    """Per-row (1, len) views of right-padded ids, cut to each row's own length when given
    (positions past the last scored one are causally inert, so this only saves compute)"""
    if lengths is None:
        return list(ids.split(1))
    return [ids[r:r + 1, :n] for r, n in enumerate(lengths)]


def apply_mult_noise(x: torch.Tensor, eps: float, gens: dict, seed: int | None = None) -> torch.Tensor:
    """Generators can't cross devices and activations do (an unquantized embedding runs on the CPU), so gens
    holds one per device. With seed, the device's generator is reseeded first (noise_seed: per row and layer)"""
    if x.device not in gens:
        gens[x.device] = torch.Generator(device = x.device)
        gens[x.device].manual_seed(1)
    if seed is not None:
        gens[x.device].manual_seed(seed)
    n = torch.randn(x.shape, generator = gens[x.device], device = x.device, dtype = torch.float)
    return (x.float() * (1.0 + eps * n)).to(x.dtype)


def fake_quantize(x: torch.Tensor, bits: int, granularity: str = "per_row") -> torch.Tensor:
    """Round x to a uniform bits-bit grid and immediately dequantize, in place of dtype/storage
    changes - lets a sweep characterize sensitivity to a given precision level (is there a knee,
    where) without committing to a real packed format or a real kernel. "per_row" scales each row
    (e.g. one embedding vector) by its own min/max: the floor for quantization done reasonably,
    not the pathological case a single tensor-wide scale would give. "block:N" subdivides each
    row into groups of N, which is what GGUF's k-quants do (their superblocks carry per-32
    sub-scales); it costs a scale pair per block rather than per row, so its bpw is
    bits + 32/N when the pair is stored fp16 - state that overhead explicitly when comparing,
    since it is the whole difference between this and per_row."""
    levels = 2 ** bits - 1
    xf = x.float()
    if granularity == "per_row":
        lo = xf.amin(dim = -1, keepdim = True)
        hi = xf.amax(dim = -1, keepdim = True)
    elif granularity == "per_tensor":
        lo = xf.amin()
        hi = xf.amax()
    elif granularity.startswith("blockq:"):
        # The layout this project would actually implement: per-block (min, scale) like
        # block:N, but the two scalar arrays are themselves quantized to int8 against one
        # fp16 range per row -- so the overhead is 16 bits per block (0.5 bpw at N=32)
        # instead of 32, matching a k-quant's, while everything stays byte-aligned. No
        # superblock, and no 6-bit scale packing to unpack on the serving path, which is
        # the fiddliest part of Q4_K. bpw = bits + 16/N + 64/hidden
        n = int(granularity.split(":", 1)[1])
        assert xf.shape[-1] % n == 0
        v = xf.reshape(*xf.shape[:-1], xf.shape[-1] // n, n)
        lo = v.amin(dim = -1)
        sc = (v.amax(dim = -1) - lo).clamp_min(1e-12) / levels
        def q_row(t):                                   # int8 against one fp16 pair per row
            tlo = t.amin(dim = -1, keepdim = True)
            st = (t.amax(dim = -1, keepdim = True) - tlo).clamp_min(1e-12) / 255
            return ((t - tlo) / st).round().clamp(0, 255) * st + tlo
        sc, lo = q_row(sc), q_row(lo)
        q = ((v - lo.unsqueeze(-1)) / sc.unsqueeze(-1).clamp_min(1e-12)).round().clamp(0, levels)
        return (q * sc.unsqueeze(-1) + lo.unsqueeze(-1)).reshape(xf.shape).to(x.dtype)
    elif granularity.startswith("kshape:"):
        # GGUF's k-quant *structure* with the most naive possible encoder: superblocks of 256
        # split into sub-blocks of N, a (min, scale) per sub-block taken from min/max, and
        # those sub-scalars themselves quantized to 6 bits against one fp16 pair per
        # superblock -- which is how Q4_K/Q5_K store their scales. No rounding search, no
        # imatrix. Measured against a real k-quant at the same bpw, the difference is
        # llama.cpp's encoder rather than its format, which is the thing worth knowing before
        # taking on a dependency to get it. bpw = bits + 12/N + 0.125
        sub = int(granularity.split(":", 1)[1])
        superb = 256
        assert xf.shape[-1] % superb == 0 and superb % sub == 0
        slev = 2 ** 6 - 1
        v = xf.reshape(*xf.shape[:-1], xf.shape[-1] // superb, superb // sub, sub)
        lo = v.amin(dim = -1)
        sc = (v.amax(dim = -1) - lo).clamp_min(1e-12) / levels
        def q_super(t):
            tlo = t.amin(dim = -1, keepdim = True)
            st = (t.amax(dim = -1, keepdim = True) - tlo).clamp_min(1e-12) / slev
            return ((t - tlo) / st).round().clamp(0, slev) * st + tlo
        sc, lo = q_super(sc), q_super(lo)
        q = ((v - lo.unsqueeze(-1)) / sc.unsqueeze(-1).clamp_min(1e-12)).round().clamp(0, levels)
        return (q * sc.unsqueeze(-1) + lo.unsqueeze(-1)).reshape(xf.shape).to(x.dtype)
    elif granularity.startswith("block:"):
        n = int(granularity.split(":", 1)[1])
        assert xf.shape[-1] % n == 0, f"row length {xf.shape[-1]} not divisible by block {n}"
        v = xf.reshape(*xf.shape[:-1], xf.shape[-1] // n, n)
        lo = v.amin(dim = -1, keepdim = True)
        hi = v.amax(dim = -1, keepdim = True)
        scale = (hi - lo).clamp_min(1e-12) / levels
        q = ((v - lo) / scale).round().clamp(0, levels)
        return (q * scale + lo).reshape(xf.shape).to(x.dtype)
    elif granularity.startswith("sym:") or granularity == "sym_row":
        # compressed-tensors / llm-compressor's weight-only WNA16 scheme, which is what
        # `QuantizationModifier(targets=["Embedding"], ...)` emits and what vLLM's
        # CompressedTensorsEmbeddingWNA16Int serves. Symmetric: one scale per group, no
        # min/zero-point, codes spanning [-2^(b-1), 2^(b-1)-1] against scale =
        # max|v| / ((2^b - 1) / 2). Note the half-level asymmetry that falls out of that
        # denominator -- the most positive value in a group rounds to 2^(b-1) and clips
        # back to 2^(b-1)-1, i.e. it is reconstructed ~7% low at 4 bits, while the most
        # negative one is exact. That is their format, not a transcription slip.
        #
        # "sym:N" is strategy=group with group_size=N (bpw = bits + 16/N); "sym_row" is
        # strategy=channel (bpw = bits + 16/hidden). Unlike the affine arms above this
        # one does NOT promote to fp32: compressed-tensors stores weight_scale in the
        # model's own dtype (vLLM allocates it as params_dtype) and does the QDQ there,
        # so promoting would measure a scheme nobody serves. Verified bit-identical to
        # compressed_tensors' own calculate_qparams + fake_quantize at 4/5/8 bits, group
        # and channel, in fp32 and bf16.
        qmax = 2 ** (bits - 1) - 1
        qmin = -(2 ** (bits - 1))
        if granularity == "sym_row":
            v = x.unsqueeze(-2)
        else:
            n = int(granularity.split(":", 1)[1])
            assert x.shape[-1] % n == 0, f"row length {x.shape[-1]} not divisible by group {n}"
            v = x.reshape(*x.shape[:-1], x.shape[-1] // n, n)
        # 0.0 must be representable in the quantized range, so the observed min is clamped
        # to <= 0 and the max to >= 0 before the magnitude is taken (compressed-tensors
        # does this in calculate_qparams; it only bites on an all-positive group).
        mn = v.amin(dim = -1).clamp(max = 0.0)
        mx = v.amax(dim = -1).clamp(min = 0.0)
        sc = torch.maximum(mn.abs(), mx.abs()) / (float(qmax - qmin) / 2.0)
        sc = torch.where(sc == 0, torch.full_like(sc, torch.finfo(sc.dtype).eps), sc)
        q = (v / sc.unsqueeze(-1)).round().clamp(qmin, qmax)
        return (q * sc.unsqueeze(-1)).reshape(x.shape).to(x.dtype)
    elif granularity in ("fp8_row", "fp8_tensor"):
        # fp8-e4m3 with an fp16 scale, the shape AutoFP8 and compressed-tensors'
        # float-quantized both store. `bits` is ignored -- the format is 8 bits by
        # construction -- so bpw is 8 + 16/hidden per row, or 8 flat per tensor,
        # byte-comparable to the symmetric int8 arms.
        #
        # It is here because fp8 fails *differently*, not better: an integer arm
        # holds absolute error constant within its group (which is why per-row
        # suits embeddings, where one outlier component spoils a row), while
        # e4m3 holds roughly constant *relative* error and does not care about
        # group max. Which suits a given role is empirical. Note the failure mode
        # this scaling exists to avoid: cast unscaled, e4m3 flushes small values
        # to zero and max relative error is 1.0.
        E4M3_MAX = 448.0
        # Chunked only to bound peak temporaries: a caller may hand this a whole
        # [vocab, hidden] matrix, and the fp32 staging buffer would then scale
        # with it for no reason. At 2048 rows the temporaries are ~30 MiB
        # regardless of input size, which costs nothing measurable here.
        out = torch.empty_like(x)
        if granularity == "fp8_tensor":
            gmax = torch.maximum(x.float().amax(), x.float().amin().neg())
        step = 2048
        for a in range(0, x.shape[0], step):
            sl = x[a : a + step].float()
            if granularity == "fp8_row":
                amax = torch.maximum(sl.amax(dim=-1, keepdim=True),
                                     sl.amin(dim=-1, keepdim=True).neg())
            else:
                amax = gmax
            scale = (amax / E4M3_MAX).clamp_min(1e-12)
            q = (sl / scale).clamp_(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            out[a : a + step] = (q.to(torch.float32) * scale).to(x.dtype)
            del sl, q
        return out
    else:
        raise ValueError(f"Unknown granularity: {granularity}")
    scale = (hi - lo).clamp_min(1e-12) / levels
    q = ((xf - lo) / scale).round().clamp(0, levels)
    return (q * scale + lo).to(x.dtype)


class Exl3Backend:
    """Module-streamed exllamav3 pass (model_diff style): one module resident at a time"""

    def __init__(self, source: str, max_len: int, device: torch.device, options: dict):
        from exllamav3 import Config, Model
        self.device = device
        self.source = source
        self.config = Config.from_directory(source)
        self.config.override_dynamic_seq_len(max_len)
        self.model = Model.from_config(self.config)
        self.info = None
        # Simulated embedding precision, for characterizing sensitivity independent of any real
        # storage format: {"bits": int, "granularity": "per_row"|"per_tensor"} or None to leave
        # the checkpoint's real (always fp16) embedding untouched
        self.embed_quant = options.get("embed_quant")
        # Substitute the embedding matrix wholesale from a safetensors file holding one
        # [vocab, hidden] tensor (key "weight"), which is how a *real* encoder's output gets
        # measured on the same footing as the simulated precision levels above: dequantize
        # whatever produced it (e.g. a GGUF token_embd) offline, drop the result in here.
        # Applied after embed_quant, so the two are mutually exclusive in practice.
        self.embed_file = options.get("embed_file")
        # Same idea for the output head, and the reason it is worth asking separately:
        # a tied model could serve the head and the embedding from ONE tensor only if
        # whatever encoding the embedding wants is also good enough for logits. The head
        # is the case EXL3's trellis was actually designed for, so this cannot be
        # inferred from the embedding sweep. Replaces the checkpoint's quantized head
        # with the (tied) fp16 embedding matrix put through the same fake quantizer;
        # bits: 16 leaves it unquantized, which isolates the trellis head's own cost.
        self.head_quant = options.get("head_quant")
        self.settings = {
            "architecture": getattr(self.config, "architecture", None),
            "max_len": max_len,
            "module_streamed": True,
        }

    def _fake_quant_head(self, module):
        """Swap a quantized lm_head for a fake-quantized dense one built from the tied
        embedding, i.e. from the same original matrix the head was quantized from."""
        from exllamav3.modules.quant.fp16 import LinearFP16

        stc = self.config.stc
        key = next(
            (k for k in stc.tensor_file_map if k.endswith("embed_tokens.weight")), None
        )
        if key is None:
            raise RuntimeError("head_quant needs a tied model: no embed_tokens.weight")
        w = stc.get_tensor(key, self.device, no_defer = True).half()    # [vocab, hidden]
        bits = self.head_quant["bits"]
        if bits < 16:
            # Row-chunked: a vocabulary-sized matrix in fp32 is ~4 GiB per temporary,
            # and fake_quantize makes several, which OOMs at 262144 x 3840.
            gran = self.head_quant.get("granularity", "per_row")
            for a in range(0, w.shape[0], 16384):
                w[a : a + 16384] = fake_quantize(
                    w[a : a + 16384].float(), bits, gran
                ).half()
        # LinearFP16 wants [in, out]; the checkpoint stores [out, in].
        w = w.t().contiguous()
        module.inner = LinearFP16(
            module.in_features, module.out_features, w, None,
            module.full_in_features, module.full_out_features,
            module.first_in_feature, module.first_out_feature,
            out_dtype = module.out_dtype, key = module.key,
        )
        module.quant_type = "fp16"

    def _state_budget(self):
        # Row states stay on the device up to this budget, past it in host memory between
        # modules (a PCIe round trip per module, single-threaded). Default: half the device's
        # free memory when the pass starts -- a fixed 3 GiB, tuned on 16 GB cards, pushed 8.8
        # GiB of states through host memory on a 46 GB card with room to spare
        env_budget = os.environ.get("QBENCH_STATE_BUDGET_GB")
        return float(env_budget) * 2 ** 30 if env_budget else 0.5 * torch.cuda.mem_get_info(self.device)[0]

    def run(self, ids: torch.Tensor, callback, noise_eps: float = None, ranges: list = None):
        """Rows in groups whose states fit the device, each group a full streamed pass. One
        pass over everything pushed a 200-session swe trace's 42.8 GiB of states (27B,
        2.2M tokens) through host memory for every module: a CPU core pinned per process and
        the GPU at half use. A pass per group re-reads the quant's weights instead -- tens of
        GB from the page cache against terabytes of PCIe traffic."""
        lens = [ranges[r][1] if ranges is not None else ids.shape[1] for r in range(ids.shape[0])]
        hidden = getattr(self.config, "hidden_size", None) or 4096
        per_token = hidden * 4                  # measured: 42.8 GiB / 2.2M tokens at hidden 5120
        # Packed to a margin under the budget: each pass re-measures free memory after its setup, ~0.1-0.2 GiB
        # lower, and a pass packed to the first figure landed just over the second about half the time
        # (27B swe: 7.7 GiB packed, 7.5-7.6 measured), sending all of its states through host memory
        budget = self._state_budget()
        groups, cur, n = [], [], 0
        for i, l in enumerate(lens):
            if cur and (n + l) * per_token > STATE_PACK_MARGIN * budget:
                groups.append(cur); cur, n = [], 0
            cur.append(i); n += l
        if cur:
            groups.append(cur)
        if len(groups) > 1:
            print(f" -- qbench: {ids.shape[0]} rows in {len(groups)} passes (row states per pass within "
                  f"{budget / 2**30:.1f} GiB)")
        for g in groups:
            self._run_pass(ids[g], lambda r, *a, g = g: callback(g[r], *a), noise_eps,
                           [ranges[i] for i in g] if ranges is not None else None, g)

    def _run_pass(self, ids: torch.Tensor, callback, noise_eps: float, ranges: list, row_index: list):
        from exllamav3.modules import Embedding, Linear
        modules = self.model.modules
        # Trim each row to the end of its score range: trailing padding is causally inert for
        # every scored position, and on trace rows of very different lengths it is most of the
        # memory (40 agent rows padded to 17.5k tokens carried ~7 GB of states)
        row_ids = [ids[r:r + 1, :ranges[r][1]] if ranges is not None else ids[r:r + 1] for r in range(ids.shape[0])]
        # Per-row params, prepared by the architecture as Model.forward does before the module
        # chain (attention layout, recurrence, DeepSeek-V4's hash-routing ids / image chunks);
        # they carry state across modules, so each row keeps its own dict
        params_rows = [{} for _ in range(ids.shape[0])]
        states = [self.model.prepare_inputs(row, p) for row, p in zip(row_ids, params_rows)]
        # Inter-module states move to host memory if they still crowd the device (run() sizes
        # the groups to avoid it); decided once, from the real size after the first module
        state_budget = self._state_budget()
        offload_states = None
        gens = {}

        sum_bits = sum_numel = head_bits = head_numel = embed_bits = embed_numel = 0
        with ProgressBar("Streaming", len(modules)) as pb:
            for idx, module in enumerate(modules):
                self.config.stc.begin_deferred_load()
                module.load(self.device if not module.caps.get("prefer_cpu") else "cpu")
                self.config.stc.end_deferred_load()

                if self.embed_quant and isinstance(module, Embedding):
                    module.embedding.weight.data = fake_quantize(
                        module.embedding.weight.data,
                        self.embed_quant["bits"],
                        self.embed_quant.get("granularity", "per_row"),
                    )

                if self.embed_file and isinstance(module, Embedding):
                    from safetensors.torch import load_file
                    w = load_file(self.embed_file)["weight"]
                    if not hasattr(module.embedding, "weight"):
                        # A quantized table (TableEmbedding: a trellis --embed_bits checkpoint) has
                        # no weight to overwrite, so the lookup itself is replaced by a dense one
                        rows, hidden = module.vocab_size, module.hidden_size
                        assert tuple(w.shape) == (rows, hidden), \
                            f"embed_file {list(w.shape)} != checkpoint embedding {[rows, hidden]}"
                        module.embedding = torch.nn.Embedding(rows, hidden, _weight = w.to(self.device, torch.half), _freeze = True)
                        module.caps.update({"prefer_cpu": False, "x_cpu": False})
                    else:
                        cur = module.embedding.weight
                        assert w.shape == cur.shape, \
                            f"embed_file {list(w.shape)} != checkpoint embedding {list(cur.shape)}"
                        cur.data = w.to(cur.device, cur.dtype)
                    del w

                if self.head_quant and isinstance(module, Linear) \
                        and module.key.endswith("lm_head"):
                    self._fake_quant_head(module)

                # Storage info while the module is resident. Biases are excluded from the
                # convention; the MoE routing gate is not a Linear in exllamav3 and is thus
                # excluded structurally. Embedding shares Linear's get_tensors()/weights_numel()
                # interface but is never quantized (no qmap), so it's tallied into its own
                # bucket rather than the layer bucket
                if self.info is None:
                    stack = [module]
                    counted_keys = getattr(self, "_counted_keys", None) or set()
                    self._counted_keys = counted_keys
                    while stack:
                        m = stack.pop()
                        if isinstance(m, (Linear, Embedding)):
                            counted_keys.add(m.key)
                            bits = 8 * sum(
                                t.element_size() * t.numel()
                                for k, t in m.get_tensors().items()
                                if not k.endswith(".bias")
                            )
                            if isinstance(m, Embedding):
                                # A block-quantized embedding is materialized dense at
                                # load (see Embedding._load_blockq), so its resident
                                # tensor says 16 bpw while the checkpoint stores ~4.5.
                                # The values are identical either way -- only the size
                                # axis can be misled, and that axis is the whole reason
                                # this accounting exists.
                                stored = getattr(m, "stored_bytes", None)
                                embed_bits += 8 * stored if stored else bits
                                embed_numel += m.weights_numel()
                            elif m.key.endswith("lm_head"):
                                # A tied model's head module may have loaded a genuinely
                                # separate on-disk tensor -- this project's own EXL3
                                # quantizer writes one for every tied model regardless,
                                # see TODO.md #2 -- or fallen back to aliasing the
                                # embedding's storage via alt_key. `used_alt_key`, set by
                                # Linear.load() itself, is the ground truth for which
                                # happened. It is not equivalent to checking whether a bare
                                # "lm_head" key exists in storage: this codebase's
                                # checkpoints only ever store suffixed keys
                                # ("lm_head.trellis", "lm_head.weight", ...), so a bare-key
                                # check is always false, silently dead code -- every model,
                                # tied or not, fell through to the embed-bpw fallback below
                                # regardless of what actually got loaded onto the device.
                                if not getattr(m, "used_alt_key", False):
                                    head_bits += bits
                                    head_numel += m.weights_numel()
                            else:
                                sum_bits += bits
                                sum_numel += m.weights_numel()
                        stack.extend(getattr(m, "modules", []))

                logits_layer = idx == len(modules) - 1
                for r in range(len(states)):
                    params = params_rows[r]
                    params.setdefault("input_ids", row_ids[r])
                    x = module.prepare_for_device(states[r], params)
                    # The head is position-wise: with score ranges, run it on [a, b) only, so
                    # its logits scale with the scored span rather than the whole context
                    offset = 0
                    if logits_layer and ranges is not None:
                        offset = ranges[r][0]
                        x = x[:, ranges[r][0]:ranges[r][1]].contiguous()
                    x = module.forward(x, params)
                    # A decoder block leaves params["residual"] pointing at its own residual stream (set
                    # for its fused shared-expert MLP, read within the layer only). Kept across modules it
                    # pins every row's previous state on the device: the clone below then doubles the
                    # pass's states, and offloading them to host frees nothing (a 0.6B's swe rows OOMed)
                    params.pop("residual", None)
                    # Modules may hand back a view of a shared g_tensor_cache workspace (mHC /
                    # GatedResidual streams); the next row's pass would overwrite it, so own it
                    if torch.is_tensor(x):
                        x = x.clone()
                    if noise_eps and idx < len(modules) - 2 and x.is_floating_point():
                        # Keyed to (row, module), so grouping and row order leave it unchanged
                        x = apply_mult_noise(x, noise_eps, gens, noise_seed(row_index[r], idx))
                    if logits_layer:
                        callback(r, x, offset)
                        states[r] = None
                    else:
                        states[r] = x.cpu() if offload_states is not None and r >= offload_states else x
                    del x

                if offload_states is None and not logits_layer and states[0] is not None and states[0].is_floating_point():
                    # Rows stay on the device up to the budget and only the rest go to host memory: deciding for
                    # the whole pass sent 7.6 GiB through PCIe on every module for a 0.1 GiB overshoot
                    sizes = [t.numel() * t.element_size() for t in states]
                    kept, acc = 0, 0
                    for b in sizes:
                        if acc + b > state_budget:
                            break
                        kept, acc = kept + 1, acc + b
                    offload_states = kept
                    if kept < len(states):
                        print(f" -- qbench: {sum(sizes) / 2**30:.1f} GiB of row states exceeds the "
                              f"{state_budget / 2**30:.1f} GiB budget; {len(states) - kept} of {len(states)} rows "
                              f"({(sum(sizes) - acc) / 2**30:.1f} GiB) kept in host memory between modules")
                        states = states[:kept] + [t.cpu() for t in states[kept:]]
                module.unload()
                self.config.stc.close()
                free_mem()
                pb.update(idx + 1)

        if self.info is not None:
            # Tallied on the first pass only (above): a later pass summed nothing, and writing its zeros here
            # left every multi-pass run -- swe on large models -- with bpw 0 and vram 0
            return
        tied_head = head_numel == 0
        if tied_head:
            # Tied embeddings: the head is served by the embedding matrix, so its bytes must
            # not also be added under embed_bits below (same storage, not two allocations)
            head_bits, head_numel = embed_bits, embed_numel
        self.info = check_against_disk({
            "bpw_layer": sum_bits / max(sum_numel, 1),
            "bpw_head": head_bits / max(head_numel, 1),
            "bpw_embed": embed_bits / max(embed_numel, 1),
            "vram_gb": (sum_bits + head_bits + (0 if tied_head else embed_bits)) / 8 / 1024 ** 3,
        }, self.source, getattr(self, "_counted_keys", None))

    def close(self):
        self.model.unload()
        free_mem()


#: run() packs rows into passes to this share of the state budget, leaving the pass room for what its own setup takes
STATE_PACK_MARGIN = 0.9

STREAM_BATCH_ABOVE = 1024       # streaming rows past which equal-length rows batch (TransformersBackend)
STREAM_BATCH_SIZE = 64
PROBE_LAYERS = 3              # the streaming row-cost probe measures at decoder layers 1..this
PROBE_MAX_TOKENS = 4096        # longest streaming row-cost probe; longer rows extrapolate
PROBE_MIN_TOKENS = 64         # shortest second probe for the streaming row-cost fit (TransformersBackend)

#: head x query x key scores per eager attention call past which it runs in query chunks (_chunked_eager): 16 heads
#: at 4096 tokens. Rows under it run the model's function untouched
EAGER_CHUNK_SCORES = 2 ** 28


def _chunked_eager(orig):
    """A model's eager_attention_forward over blocks of queries: the same function on slices, so the same math
    (every query row's softmax still sees all its keys, the model's own mask and dtype handling apply unchanged),
    with the L x L score temporaries cut to a block. Eager is what remote code is scored with, and on a 16 GiB card
    its unchunked transient caps rows near 10k tokens (Spark2.5 on wild, 2026-12-19). Differences are matmul
    kernel choice only. Returns no attention weights: the full matrix is what this avoids."""
    def forward(module, query, key, value, attention_mask = None, *args, **kwargs):
        heads, lq, lk = query.shape[1], query.shape[2], key.shape[-2]
        step = max(1, EAGER_CHUNK_SCORES // (heads * lk))
        if lq <= step:
            return orig(module, query, key, value, attention_mask, *args, **kwargs)
        if attention_mask is not None and (attention_mask.dim() != 4 or attention_mask.shape[2] not in (1, lq)):
            raise RuntimeError(f"chunked eager attention: unexpected mask shape {tuple(attention_mask.shape)}")
        outs, dim = [], None
        for i in range(0, lq, step):
            j = min(i + step, lq)
            mask = attention_mask[:, :, i:j] if attention_mask is not None and attention_mask.shape[2] == lq \
                   else attention_mask
            out = orig(module, query[:, :, i:j], key, value, mask, *args, **kwargs)[0]
            if dim is None:
                # [B, H, q, D] (the function's own layout) or [B, q, H, D] (transformers' transposed return)
                n = j - i
                dim = 2 if out.shape[2] == n and out.shape[1] != n else 1 if out.shape[1] == n and out.shape[2] != n \
                      else None
                if dim is None:
                    raise RuntimeError(f"chunked eager attention: cannot tell the query dim of {tuple(out.shape)}")
            outs.append(out)
        return torch.cat(outs, dim = dim), None
    forward._qbench_chunked = True
    return forward


class _ProbeStop(Exception):
    """Ends the streaming row-cost probe's forward at the first decoder layer"""


def trust_remote_code(options: dict, source: str) -> bool:
    """Whether to run code a checkpoint ships (its auto_map modeling/config files). Never by default: loading a
    checkpoint to score it must not execute whatever its publisher put in it. A project opts in per model spec
    with `trust_remote_code: true`, after reviewing that checkpoint's code; quant.py's --trust-remote-code REPO
    sets it for one repo's arms only."""
    trc = options.get("trust_remote_code", False)
    if trc is not True and trc is not False:
        raise ValueError(f"{source}: trust_remote_code must be true or false, got {trc!r}")
    return trc


def _remote_code_hint(e: Exception, source: str) -> Exception:
    """A clearer failure for a checkpoint that needs its own code"""
    if "trust_remote_code" in str(e):
        return RuntimeError(f"{source} ships its own code and loading it needs trust_remote_code, which qbench never "
                            f"enables by default. Review the checkpoint's code, then opt in for this model only: "
                            f"`trust_remote_code: true` in its model spec's options (quant.py: --trust-remote-code "
                            f"<repo>). Original error: {e}")
    return e


class TransformersBackend:
    """
    HF backend. Default: full load via accelerate device_map. With options: {streaming: true},
    the model is instead built as a weightless meta skeleton and each big submodule's weights
    are materialized from the safetensors shards just in time by forward hooks, then returned to
    meta - so peak VRAM is one decoder layer plus activations, and models far larger than the
    GPU (or system RAM) can serve as the reference. All rows are batched into a single forward,
    so each weight is read from disk exactly once per pass, and the head is applied per row so
    full [rows, len, vocab] logits never materialize. The model's own forward computes masks and
    rope, so no per-architecture layer-call knowledge is needed.

    Noise (for the self-noise floor) is injected with forward hooks on the decoder layer list,
    located as the largest ModuleList of same-type children; these compose with the streaming
    hooks unchanged.

    {time_step_limit: config} or {time_step_limit: [min, max]} overrides the runtime dt clamp of
    every Mamba2-style mixer (modules with a time_step_limit attribute). transformers' native
    NemotronH mixer takes its floor from time_step_min, the dt initialization range, where the
    checkpoint's time_step_limit says [0, inf] (as HF Mamba2 and exllamav3 read it); the floor
    makes the state drift along the sequence and every quant then appears to disagree with the
    reference past a few hundred tokens.
    """

    def __init__(self, source: str, max_len: int, device: torch.device, options: dict):
        from transformers import AutoModelForCausalLM
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32} \
            [options.get("dtype", "bfloat16")]
        self.device = device
        self.dtype = dtype
        self.streaming = options.get("streaming", False)
        # Layer-major streaming keeps every waiting row's activations on the device; past the
        # card's free memory (two hidden states and the rope tables per token) rows run in groups,
        # each a full streamed pass. Default: sized from free memory when the pass starts
        self.stream_tokens = options.get("streaming_max_tokens")
        # Quantize in-process instead of loading a quantized checkpoint. Exists because
        # two things worth measuring cannot reach here any other way: SINQ's 2D tiling
        # quantizes and serves correctly but does not survive save_pretrained ->
        # from_pretrained, and its calibrated A-SINQ is refused outright by the
        # transformers integration. Both work through SINQ's own quantize_model(). It is
        # also simply cheaper for a sweep -- 1.5 s and no checkpoint per point.
        self.quantize_spec = options.get("quantize")
        # `quantize` builds through the streaming skeleton (see _quantize_streaming), so
        # it needs the shard index and the meta model that branch sets up -- but the
        # result is fully resident and scores on the ordinary path. Asking for both is a
        # contradiction rather than a combination, and silently ignoring one of them is
        # how this option first shipped: `streaming: true` skipped quantization entirely
        # and scored the *unquantized* model against the unquantized reference, reporting
        # KLD ~0. A column of zeroes, indistinguishable from a lossless quantizer.
        if self.quantize_spec and self.streaming:
            raise ValueError(
                "options.quantize and options.streaming are mutually exclusive: quantize "
                "already loads through the streaming skeleton and leaves the quantized "
                "model resident, which is what makes it work on a model larger than the "
                "GPU. Remove `streaming: true`."
            )
        # w4a4_sim: emulate the checkpoint's static activation quantization where it declares
        # input scales. NVFP4 expert GEMMs (ModelOpt W4A4 recipe): static per-expert input_scale
        # (calibrated global) + dynamic per-16-group e4m3 scales + e2m1 values, computed in fp32
        # and applied as fake-quant before the bf16 GEMMs. FP8 projections of a mixed export:
        # per-tensor static e4m3 fake-quant of the Linear input. Weight-side fidelity of the same
        # quantizer: 99.88% of stored e2m1 codes reproduced bit-exact from the bf16 originals
        self.w4a4_sim = options.get("w4a4_sim", False)
        if self.w4a4_sim and not self.streaming:
            raise ValueError("w4a4_sim is implemented on the streaming path (streaming: true)")
        self.shard_shims = []
        self.a4_wraps = []
        self.a4_hooks = []
        self.a4_count = [0, 0]     # expert modules, fp8 linears wrapped so far
        self.shard_handles = {}

        if self.streaming or self.quantize_spec:
            import json
            import struct
            from accelerate import init_empty_weights
            from transformers import AutoConfig
            trc = trust_remote_code(options, source)
            try:
                config = AutoConfig.from_pretrained(source, trust_remote_code = trc)
            except ValueError as e:
                raise _remote_code_hint(e, source) from e

            # Quantized checkpoints are dequantized on the fly by _get_tensor; the skeleton is
            # built unquantized (plain Linear modules), so the quantization config must not
            # reach from_config. Supported: compressed-tensors pack-quantized (AWQ-style int
            # groups), compressed-tensors mixed-precision / nvfp4-pack-quantized /
            # float-quantized (llm-compressor FP8-channel + NVFP4 mixes), ModelOpt mixed
            # FP8 / NVFP4, and MLX affine packs. Evaluation is weight-only in all cases: the
            # deployed stacks' activation quant (static or dynamic fp8/fp4) and fp8 kv cache are
            # not emulated, so results are the checkpoint's weight fidelity under bf16 compute
            self.ct_bits = None
            self.dequant_scaled = False
            self.scale_block = ()
            self.mlx = None
            self.quant_desc = "none (checkpoint dtype)"
            qcfg = getattr(config, "quantization_config", None)
            if qcfg is not None:
                def q_get(key, default = None):
                    return qcfg.get(key, default) if isinstance(qcfg, dict) else getattr(qcfg, key, default)
                qm = q_get("quant_method")
                self.quant_desc = f"{qm} {q_get('format') or ''}".strip()
                if qm == "compressed-tensors":
                    fmt = q_get("format")
                    assert fmt in ("pack-quantized", "mixed-precision", "nvfp4-pack-quantized", "float-quantized"), \
                        f"Unsupported compressed-tensors format: {fmt}"
                    # ct_bits only drives the int pack-quantized decode; the actual scheme per
                    # tensor is decided by its sidecars (weight_global_scale -> nvfp4,
                    # weight_scale next to a plain weight -> fp8-channel)
                    self.ct_bits = 4
                    for g in (q_get("config_groups", {}) or {}).values():
                        w = (g.get("weights") if isinstance(g, dict) else getattr(g, "weights", None)) or {}
                        if isinstance(w, dict) and w.get("type", "int") == "int":
                            self.ct_bits = w.get("num_bits", 4)
                    self.dequant_scaled = True
                elif qm in ("modelopt", "modelopt_mixed"):
                    # ModelOpt HF export, uniform (NVFP4 or FP8) or MIXED_PRECISION (per-layer
                    # quant_algo: FP8 projections + NVFP4 experts, bf16 for the ignore list).
                    # The scheme of every tensor follows from its sidecars either way:
                    # weight_scale_2 -> NVFP4, fp8 weight + scalar weight_scale -> FP8
                    self.dequant_scaled = True
                    if qm == "modelopt_mixed":
                        import collections
                        algos = collections.Counter(
                            (v.get("quant_algo") if isinstance(v, dict) else getattr(v, "quant_algo", "?"))
                            for v in (q_get("quantized_layers", {}) or {}).values())
                        self.quant_desc = "modelopt mixed: " + ", ".join(f"{a} x{n}" for a, n in algos.most_common())
                elif qm == "fp8":
                    # AutoFP8/DeepSeek-style: fp8-e4m3 weights with blockwise (typically
                    # 128x128) weight_scale_inv, unquantized modules stay plain bf16
                    self.dequant_scaled = True
                    self.scale_block = tuple(q_get("weight_block_size", None) or ())
                    self.quant_desc = f"fp8 e4m3, scale blocks {'x'.join(map(str, self.scale_block)) or '128x128 (default)'}"
                elif qm == "awq":
                    # AutoAWQ GEMM: qweight/qzeros int32 with 8 nibbles each in AWQ's interleaved
                    # order, fp16 scales per group, [in, out] orientation. Dequantized to bf16:
                    # W4A16, which is how vLLM serves it (Marlin/AWQ kernels), up to accumulation order
                    assert (q_get("version") or "gemm").lower() == "gemm", \
                        f"Unsupported AWQ version: {q_get('version')}"
                    self.awq_bits = q_get("bits", 4)
                    self.awq_group = q_get("group_size", 128)
                    self.quant_desc = f"awq gemm, {self.awq_bits}-bit, group {self.awq_group}"
                elif qm == "mxfp4":
                    # gpt-oss-style: MoE expert tensors stored as <name>_blocks (packed fp4
                    # e2m1 pairs) + <name>_scales (e8m0); resolved per-tensor by sidecar
                    pass
                elif qm is None and q_get("bits") is not None and q_get("group_size") is not None:
                    # MLX pack (mlx-lm / mlx-vlm conversion): no quant_method, the defaults as
                    # top-level keys and, for mixed packs, one {bits, group_size} entry per
                    # module path. Quantized Linear and Embedding modules store <stem>.weight
                    # (packed uint32), <stem>.scales and <stem>.biases
                    self.mlx = dict(qcfg) if isinstance(qcfg, dict) else qcfg.to_dict()
                    modes = {self.mlx.get("mode", "affine")} | \
                        {v.get("mode", "affine") for v in self.mlx.values() if isinstance(v, dict)}
                    if modes != {"affine"}:
                        raise ValueError(f"Streaming does not support MLX quantization modes {sorted(modes)}")
                    self.quant_desc = f"mlx affine, {q_get('bits')} bits, group size {q_get('group_size')}"
                else:
                    raise ValueError(f"Streaming does not support this quantization_config: {qm}")
                delattr(config, "quantization_config")

            # include_buffers = False keeps non-persistent buffers (rope inv_freq etc., which
            # are not in the shards) materialized with their init values
            with init_empty_weights(include_buffers = False):
                try:
                    # Eager attention for remote code unless the project says otherwise: remote-code sdpa
                    # paths are not always causal (Ling 3.1's bundled modeling runs sdpa without a mask).
                    # Not for transformers' own models: eager materializes every head's L x L scores,
                    # which _stream_groups does not budget (a 5.8 GiB softmax on a 0.6B's swe rows), and
                    # the attention backend is not in the cache key, so changing it would mix fresh
                    # eager references with cached sdpa ones
                    remote_code = trc and bool(getattr(config, "auto_map", None))
                    attn_impl = options.get("attn_implementation", "eager" if remote_code else None)
                    self.model = AutoModelForCausalLM.from_config(
                        config, dtype = dtype, trust_remote_code = trc,
                        attn_implementation = attn_impl)
                except ValueError:
                    # Multimodal wrappers not registered under CausalLM (Mistral3/Mistral4):
                    # the ConditionalGeneration class computes text-only logits fine, and the
                    # never-forwarded vision tower simply stays on meta
                    from transformers import AutoModelForImageTextToText
                    self.model = AutoModelForImageTextToText.from_config(
                        config, dtype = dtype, trust_remote_code = trc,
                        attn_implementation = attn_impl)
            self.model.eval()

            # The streamed head skips the CausalLM wrapper's forward, so post-head transforms
            # it would apply must be replicated (gemma-style logit softcapping, and MuseGlimmer's
            # output_multiplier pre-scale, applied BEFORE the softcap)
            text_config = getattr(config, "text_config", None) or config
            self.logit_softcap = (
                getattr(text_config, "final_logit_softcapping", None)
                or getattr(config, "final_logit_softcapping", None)
            )
            self.logit_multiplier = (
                getattr(text_config, "output_multiplier", None)
                or getattr(config, "output_multiplier", None)
                or 1.0
            )

            # Shard index: module-side tensor name -> (file, checkpoint tensor name). Checkpoint
            # layouts may differ from the module tree: transformers v5 declares per-model
            # conversions (renamings, and per-expert -> fused-experts merges) which
            # from_pretrained applies during load. Replicate that here: renamings fold into the
            # index; merge-type converters are kept and resolved on demand in _get_tensor
            import re
            from safetensors import safe_open
            self.source = source
            index_file = os.path.join(source, "model.safetensors.index.json")
            if os.path.exists(index_file):
                with open(index_file) as f:
                    raw_map = json.load(f)["weight_map"]
            else:
                single = os.path.join(source, "model.safetensors")
                with safe_open(single, framework = "pt", device = "cpu") as f:
                    raw_map = {k: "model.safetensors" for k in f.keys()}

            # Stored size per checkpoint tensor (from the shard headers), for exact bpw
            # accounting straight off the storage format
            self.tensor_nbytes = {}
            for fn in set(raw_map.values()):
                with open(os.path.join(source, fn), "rb") as f:
                    hdr_len = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hdr_len))
                for k, v in hdr.items():
                    if k != "__metadata__":
                        a, b = v["data_offsets"]
                        self.tensor_nbytes[k] = b - a

            # Conversion mappings may be registered under the composite model_type or, for
            # ConditionalGeneration wrappers whose CausalLM class is the inner text model, under
            # text_config.model_type (e.g. qwen3_5's model.language_model.* strip lives under
            # qwen3_5_text only)
            # Composite wrappers name the nested config freely (text_config, llm_config for
            # NemotronH Omni, ...), so take the model_type of every nested config object
            from transformers import PretrainedConfig
            model_types = [config.model_type]
            for sub in vars(config).values():
                if isinstance(sub, PretrainedConfig):
                    tmt = getattr(sub, "model_type", None)
                    if tmt and tmt not in model_types:
                        model_types.append(tmt)

            renames = []          # (source substring, target substring)
            self.converters = []  # (target pattern, [source patterns], [ops])
            try:
                from transformers.conversion_mapping import get_checkpoint_conversion_mapping
                for conv in [c for mt in model_types for c in (get_checkpoint_conversion_mapping(mt) or [])]:
                    sources = getattr(conv, "source_patterns", None)
                    targets = getattr(conv, "target_patterns", None)
                    ops = getattr(conv, "operations", None)
                    if not sources or not targets:
                        continue
                    if ops:
                        # Merge converters are matched below as literal suffixes with the
                        # engine's "experts.*.w1.weight" wildcard convention; transformers >= 5
                        # declares them as regex fragments (r"\.experts.*.w1.weight", target
                        # r"\.experts.gate_up_proj"), so unescape and drop the leading dot
                        def plain(pat):
                            return re.sub(r"\\(.)", r"\1", pat).lstrip(".")
                        self.converters.append((plain(targets[0]), [plain(sp) for sp in sources], ops))
                    else:
                        renames.append((sources[0], targets[0]))
            except ImportError:
                # Older transformers: fall back to the class-attr regex mapping
                for pat, repl in (getattr(type(self.model), "_checkpoint_conversion_mapping", None) or {}).items():
                    renames.append((pat, repl))

            # Renames are registered as aliases rather than replacements: some models' declared
            # renamings don't match their (vendored) module tree, so the original checkpoint
            # name stays resolvable either way
            self.tensor_index = {}
            for ck_name, fn in raw_map.items():
                self.tensor_index[ck_name] = (fn, ck_name)
                mod_name = ck_name
                for src, tgt in renames:
                    # Conversion sources are regex fragments; escaped literals ("mlp\.gate")
                    # must go through re.sub too, or they can never match anything (hy_v3's
                    # router/shared/bias renames are exactly this shape)
                    if src.startswith("^") or "(" in src or "\\" in src:
                        mod_name = re.sub(src, tgt, mod_name)
                    elif src in mod_name:
                        mod_name = mod_name.replace(src, tgt)
                if mod_name != ck_name:
                    self.tensor_index[mod_name] = (fn, ck_name)
                # Some conversion mappings (deepseek_v4) declare targets in the bare
                # base-model namespace and rely on the loader to add base_model_prefix;
                # alias the prefixed form so module-side lookups resolve. setdefault: real
                # top-level names (lm_head) must not be shadowed
                base_prefix = getattr(self.model, "base_model_prefix", "")
                if base_prefix:
                    self.tensor_index.setdefault(f"{base_prefix}.{mod_name}", (fn, ck_name))

            # Generic fallback for composite checkpoints whose model doesn't declare the
            # container strip in its conversion mapping: alias the text stack into the CausalLM
            # namespace (declared renames take precedence via setdefault)
            for ck_name, fn in raw_map.items():
                if ck_name.startswith("model.language_model."):
                    alias = "model." + ck_name[len("model.language_model."):]
                    self.tensor_index.setdefault(alias, (fn, ck_name))

            # Wrappers nesting a bare text model under language_model keep the text model's own
            # base prefix in the checkpoint ("language_model.model.*", old-style Mistral3/4);
            # from_pretrained strips it when nesting, so alias the stripped form of every
            # resolved name too
            for mod_name in list(self.tensor_index.keys()):
                if ".language_model.model." in mod_name:
                    self.tensor_index.setdefault(
                        mod_name.replace(".language_model.model.", ".language_model.", 1),
                        self.tensor_index[mod_name])

            # MLX packs follow the mlx-lm module tree, where a multimodal wrapper holds the whole
            # CausalLM as language_model ("language_model.model.layers.*", "language_model.lm_head.*")
            if self.mlx is not None:
                for ck_name, fn in raw_map.items():
                    if ck_name.startswith("language_model."):
                        self.tensor_index.setdefault(ck_name[len("language_model."):], (fn, ck_name))

            # mlx-lm rewrites some tensors when it converts a checkpoint, and packs store the
            # rewritten form. Conv kernels are channels-last (any model; undone by shape in
            # _materialize). Qwen3.5's zero-centered RMSNorm gains are stored as 1 + weight
            self.mlx_norm_shift = ()
            if self.mlx is not None and any(mt.startswith("qwen3_5") for mt in model_types):
                self.mlx_norm_shift = (
                    ".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight",
                    ".q_norm.weight", ".k_norm.weight")

            # Real (init-valued) buffers up front on the compute device
            for m in self.model.modules():
                for k, b in m._buffers.items():
                    if b is not None and not b.is_meta:
                        m._buffers[k] = b.to(device)

            # Persistent buffers stored in the checkpoint (e.g. gemma4's per-layer scalars) are
            # not covered by parameter streaming; they are small, so load them up front. Missing
            # them is silent and catastrophic - the module keeps its init value
            for bn, _ in self.model.named_buffers():
                if bn in self.tensor_index:
                    t = self._read_shard(bn)
                    if t.is_floating_point() and t.dtype != torch.float32:
                        t = t.to(device, dtype)
                    else:
                        t = t.to(device)
                    owner_name, _, leaf = bn.rpartition(".")
                    owner = self.model.get_submodule(owner_name) if owner_name else self.model
                    owner._buffers[leaf] = t

            self.prefix = {id(m): n for n, m in self.model.named_modules()}
            # Tied-head fallback: the output embedding's weight is not in the shards when tied
            _, head = self._text_parts()
            embed = self.model.get_input_embeddings()
            self.head_weight_name = f"{self.prefix[id(head)]}.weight" if head is not None else None
            self.embed_weight_name = f"{self.prefix[id(embed)]}.weight"

            if self.quantize_spec:
                self._quantize_streaming(source)
                self.model.eval()
        else:
            trc = trust_remote_code(options, source)
            # model_class: image_text_to_text loads the multimodal wrapper even where a text-only
            # CausalLM class exists. Needed when a quantized checkpoint's module paths only match the
            # wrapper (AutoRound/GPTQ block_name_to_quantize = model.language_model.layers): under
            # the CausalLM class nothing gets replaced and the packed weights silently go unloaded
            from transformers import AutoModelForImageTextToText
            model_class = options.get("model_class", "causal_lm")
            assert model_class in ("causal_lm", "image_text_to_text"), f"Unknown model_class: {model_class}"
            load_args = dict(
                dtype = dtype,
                device_map = options.get("device_map", "auto"),
                trust_remote_code = trc,
            )
            if model_class == "image_text_to_text":
                self.model = AutoModelForImageTextToText.from_pretrained(source, **load_args)
            else:
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(source, **load_args)
                except ValueError as e:
                    if "trust_remote_code" in str(e):
                        raise _remote_code_hint(e, source) from e
                    self.model = AutoModelForImageTextToText.from_pretrained(source, **load_args)
            self.model.eval()

        self.eager_chunked = self._chunk_eager_attention()
        self.time_step_limit = self._apply_time_step_limit(options.get("time_step_limit"))

        self.settings = {
            "dtype": str(dtype).replace("torch.", ""),
            "streaming": self.streaming,
            "trust_remote_code": trust_remote_code(options, source),
            # Requested vs what transformers actually installed on the model config
            "attn_implementation": f"{options.get('attn_implementation', 'eager' if self.streaming and trust_remote_code(options, source) and getattr(self.model.config, 'auto_map', None) else 'default')}"
                                   f" (model: {getattr(self.model.config, '_attn_implementation', '?')})",
        }
        if self.eager_chunked:
            self.settings["attention"] = f"eager in query chunks past {EAGER_CHUNK_SCORES} scores per call " \
                                         f"({', '.join(self.eager_chunked)})"
        if self.streaming:
            self.settings["dequant"] = self.quant_desc
        else:
            self.settings["device_map"] = options.get("device_map", "auto")
        if self.w4a4_sim:
            n_scales = sum(k.endswith(".input_scale") for k in self.tensor_index)
            if not n_scales:
                raise ValueError("w4a4_sim: the checkpoint carries no input_scale sidecars")
            self.settings["w4a4_sim"] = f"{n_scales} input scales in checkpoint"
        if self.time_step_limit is not None:
            self.settings["time_step_limit"] = self.time_step_limit
        self.settings["modeling"] = self._modeling_source(source)
        import transformers
        self.settings["transformers"] = transformers.__version__

        # Biases and norms are 1D (excluded by the ndim test); router gates excluded by name.
        # In streaming mode, bits come from the checkpoint's actual stored bytes (including
        # quantization metadata like scales), so quantized formats report their true bitrate.
        # Packed sub-byte formats (compressed-tensors nvfp4/int-pack, GPTQ/AWQ qweight) store
        # several weights per element: translate the packed numel to the true weight count, and
        # count scale/zero-point tensors as bits belonging to the owning weight, not as weights
        qcfg = getattr(self.model.config, "quantization_config", None)
        if qcfg is not None and not isinstance(qcfg, dict):
            qcfg = getattr(qcfg, "to_dict", lambda: {})()
        qcfg = qcfg or {}
        pack_num_bits = qcfg.get("bits")
        for g in (qcfg.get("config_groups") or {}).values():
            nb = isinstance(g, dict) and (g.get("weights") or {}).get("num_bits")
            if nb: pack_num_bits = nb
        qmeta_suffixes = (
            "_scale", "_scale_2", "_scale_inv", "_global_scale", "_zero_point", "_shape",
            "_g_idx", ".qzeros", ".scales", ".g_idx",
        )

        sum_bits = sum_numel = head_bits = head_numel = 0
        embed_bits = embed_numel = 0
        seen = set()
        named = list(self.model.named_parameters())
        if qcfg:
            # Quantized loaders may register packed tensors as buffers
            named += [nb for nb in self.model.named_buffers() if nb[0] not in {n for n, _ in named}]
        for name, p in named:
            if name in seen:
                continue
            seen.add(name)
            if name.endswith(".bias") or name.endswith("_bias"):
                continue
            # Multimodal encoder stacks don't contribute to text logits; the exllamav3 engine
            # walks only the text component, so exclude them here for a comparable bpw_layer
            if any(k in name for k in ("vision", "visual", "mm_projector", "multi_modal", "audio_tower")):
                continue
            # Match the exl3/GGUF conventions (Linear-module weights only): hyper-connection
            # matrices, short-conv kernels and scalar shared-expert gates are excluded there
            if "hyper_connection" in name or "shared_expert_gate" in name \
                    or name.endswith("conv1d.weight"):
                continue
            is_qmeta = any(name.endswith(s) for s in qmeta_suffixes)
            if (name.endswith("_packed") or name.endswith(".qweight")) and pack_num_bits:
                numel = p.numel() * (p.element_size() * 8 // pack_num_bits)
            elif is_qmeta:
                numel = 0
            else:
                numel = p.numel()
            bits = None
            if self.streaming:
                bits = self._stored_bits(name)
            if bits is None:
                bits = p.numel() * p.element_size() * 8
            if "embed" in name:
                embed_bits += bits
                embed_numel += numel
                continue
            if "lm_head" in name or "output" == name.split(".")[0]:
                head_bits += bits
                head_numel += numel
            elif (p.ndim >= 2 or is_qmeta) and not any(k in name for k in HF_ROUTER_KEYS):
                sum_bits += bits
                sum_numel += numel
        tied_head = head_numel == 0
        if tied_head:
            # Tied embeddings: the head is served by the embedding matrix, so its bytes must
            # not also be added under embed_bits below (same storage, not two allocations)
            head_bits, head_numel = embed_bits, embed_numel
        self.info = {
            "bpw_layer": sum_bits / max(sum_numel, 1),
            "bpw_head": head_bits / max(head_numel, 1),
            "bpw_embed": embed_bits / max(embed_numel, 1),
            "vram_gb": (sum_bits + head_bits + (0 if tied_head else embed_bits)) / 8 / 1024 ** 3,
        }
        if self.quantize_spec:
            # No checkpoint to measure: the quantized weights only exist in memory.
            q_bits, q_numel = self._sinq_storage_bits()
            if q_numel:
                sum_bits, sum_numel = q_bits, q_numel
                self.info = {
                    "bpw_layer": sum_bits / sum_numel,
                    "bpw_head": head_bits / max(head_numel, 1),
                    "bpw_embed": embed_bits / max(embed_numel, 1),
                    "vram_gb": (sum_bits + head_bits
                                + (0 if tied_head else embed_bits)) / 8 / 1024 ** 3,
                }
        elif sum_numel == 0 and qcfg and os.path.isdir(source):
            # The walk above sees nothing, so every quantized layer was invisible to
            # named_parameters()/named_buffers(). That is not hypothetical: SINQ holds
            # `W_q` as a plain tensor attribute and its scales in a plain dict, so a
            # quantized model reports only its norms and embedding -- bpw_layer 0.0 and a
            # vram_gb covering the embedding alone, with no error anywhere. Any tool that
            # measures a model by walking parameters has the same blind spot.
            #
            # Fall back to the checkpoint, which is the better source regardless: it is
            # what check_against_disk validates against, and it cannot be fooled by how a
            # loader chooses to attach its tensors.
            disk = safetensors_storage_info(source)
            if disk.get("bpw_layer"):
                self.info = disk

    def _quantize_streaming(self, source: str):
        """Quantize block by block off the shards, never holding the whole bf16 model.

        The reason this exists rather than a from_pretrained + quantize_model: the model
        being quantized is routinely larger than anything it can be loaded into.
        gemma-4-12B is 22.3 GiB of weights against a 16.3 GiB card and ~20 GiB of RAM, so
        it fits in neither, and `device_map="auto"` does not rescue it -- accelerate
        assigns the overflow to meta and SINQ's patcher does a plain `.to(device)` on it,
        which fails with "Cannot copy out of meta tensor" before any quantization starts.
        Disk offload fails the same way, because the patcher walks modules rather than
        going through forward, so accelerate's materialize-on-access hooks never fire.

        Peak here is one bf16 block plus the quantized model accumulated so far --
        ~8.5 GiB for gemma-4-12B at 4 bits, against 22.3 GiB to hold it dense.

        A-SINQ is calibrated, and the calibration is what forces the ordering: each block
        needs the activations its linears actually see, which are the output of every
        block before it. So one forward per block, hooks capturing inputs, and the *same*
        forward produces the hidden states for the next block. It is deliberately the
        **unquantized** block that propagates, matching sinq.awq.collect_activations_
        blockwise, which collects every activation before quantizing anything; propagating
        through the quantized block instead would fold accumulated error into the
        calibration and would no longer be the method as published.
        """
        import torch.nn as nn
        from sinq import sinqlinear as _sinqlin
        from sinq.sinqlinear import SINQLinear, BaseQuantizeConfig

        # Force SINQ's PyTorch dequant path rather than its fused gemlite kernel. Two
        # reasons, and the second is the one that would matter even if the first went away.
        #
        # It is fragile: gemlite's Triton autotuner found no valid config for Qwen3-8B's
        # shapes on sm_120 and died inside `min()` on an empty candidate list
        # (triton/runtime/autotuner.py:232), after the same code had worked on Qwen3-0.6B
        # and gemma-4-12B. A benchmark should not lose an arm to kernel autotuning.
        #
        # And it is the wrong thing to measure. qbench scores *formats*; which fused kernel
        # multiplies the dequantized weights is an inference-speed concern, and letting it
        # vary by shape or GPU puts kernel numerics into a quality number.
        _gemlite_was = _sinqlin._HAVE_GEMLITE
        _sinqlin._HAVE_GEMLITE = False

        spec = dict(self.quantize_spec)
        spec.pop("backend", None)
        # BaseQuantizeConfig's own default method is "dual", not "sinq" -- a different
        # variant that keeps fp16 metadata and measures 4.51 bpw at nbits=4/group 64
        # against "sinq"'s 4.28. Omitting `method` in a project file would silently mix
        # two quantizers in one sweep, so default it to the named method instead.
        spec.setdefault("method", "sinq")
        cfg = BaseQuantizeConfig(**spec)
        needs_calib = "awq" in cfg["weight_quant_params"]["method"]
        print(f" -- quantizing per block: "
              + ", ".join(f"{k}={v}" for k, v in sorted(spec.items()))
              + (" (calibrated)" if needs_calib else ""))

        layers = self._decoder_layers()
        in_layer = {id(m) for lyr in layers for m in lyr.modules()}

        # Everything outside the decoder stack -- embedding, final norm, an untied head --
        # stays dense and has to be resident before any forward can run.
        for m in self.model.modules():
            if id(m) in in_layer:
                continue
            if any(p is not None for p in m._parameters.values()):
                self._materialize(m)
        # Materializing modules one at a time gives a tied head its *own* copy of the
        # embedding, which both wastes its bytes and defeats the `head_numel == 0` test
        # the accounting uses to detect tying -- vram_gb came out one whole embedding too
        # large (0.7988 against 0.5090 on Qwen3-0.6B). Re-tie. No-op when the config does
        # not tie.
        self.model.tie_weights()

        hidden = seq_lens = None
        if needs_calib:
            from transformers import AutoTokenizer
            from sinq.awq import get_simple_calibration_data
            tok = AutoTokenizer.from_pretrained(source)
            calib = get_simple_calibration_data(tokenizer = tok)
            embed = self.model.get_input_embeddings()
            with torch.inference_mode():
                hidden = [embed(c.to(self.device)) for c in calib]
            seq_lens = [h.shape[1] for h in hidden]
            # Gemma-4 shares K/V between layers of the same type through one dict threaded
            # down the whole stack: a producer layer writes it
            # (`shared_kv_states[self.layer_type] = key_states, value_states`) and later
            # layers of that type read it back instead of recomputing. So it is per-sample
            # state that has to survive *across* blocks -- and this loop walks blocks
            # outside and samples inside, which is the transpose of the model's own order.
            # One dict per sample, carried alongside its hidden states. Passing None gets
            # "'NoneType' object does not support item assignment" from the first producer
            # -- layer 46 of 48 on gemma-4-12B, so it fails only after most of the model
            # has already calibrated.
            shared_kv = [{} for _ in hidden]

        rotary = layer_types = None
        if needs_calib:
            import inspect
            # Not `base_model.rotary_emb`: on a composite model the text stack is nested,
            # and passing None where a layer wants `cos, sin = position_embeddings` fails
            # with a bare "cannot unpack non-iterable NoneType".
            for name, mod in self.model.named_modules():
                if name.endswith("rotary_emb") and "vision" not in name and "audio" not in name:
                    rotary = mod
                    break
            if rotary is None:
                raise RuntimeError(
                    "calibrated quantization needs the text stack's rotary embedding to "
                    "reproduce each block's inputs, and none was found on this model"
                )
            cfg_obj = _read_config(source)
            cfg_obj = cfg_obj.get("text_config") or cfg_obj
            # gemma-4 computes a *different* rope per layer type and selects it with
            # config.layer_types[i] (modeling_gemma4_unified.py:660-674). Feeding every
            # layer the global rope would calibrate the sliding layers against inputs they
            # never see -- wrong, and silently so. Take the type from the config the way
            # the model does, when the rotary accepts one.
            if len(inspect.signature(rotary.forward).parameters) >= 3:
                layer_types = cfg_obj.get("layer_types")
                if not layer_types or len(layer_types) != len(layers):
                    raise RuntimeError(
                        "this model's rotary embedding is per-layer-type but "
                        "config.layer_types does not enumerate the decoder layers, so the "
                        "per-block calibration inputs cannot be reproduced faithfully"
                    )
            # Each block is run with default (full causal) masking. That is only equal to
            # the real thing while no sliding window binds, so require it rather than
            # assume it: the calibration rows are short and gemma's windows are not.
            win = cfg_obj.get("sliding_window")
            if win and max(seq_lens) > win:
                raise RuntimeError(
                    f"calibration rows are {max(seq_lens)} tokens against a sliding "
                    f"window of {win}: the per-block forward here masks full-causal, "
                    f"which would no longer match what the sliding layers actually see"
                )

        with ProgressBar("Quantizing", len(layers)) as pb:
            for idx, layer in enumerate(layers):
                self._materialize(layer)

                acts, hooks = {}, []
                if needs_calib:
                    def hook(mod, inp, out, name):
                        acts.setdefault(name, []).append(inp[0].detach().cpu().bfloat16())
                    for name, sub in layer.named_modules():
                        if isinstance(sub, nn.Linear):
                            hooks.append(sub.register_forward_hook(
                                lambda m, i, o, n = name: hook(m, i, o, n)))
                    import inspect as _inspect
                    takes_shared_kv = "shared_kv_states" in _inspect.signature(
                        layer.forward).parameters
                    nxt = []
                    try:
                      with torch.inference_mode():
                        for si, (h, sl) in enumerate(zip(hidden, seq_lens)):
                            pos = torch.arange(sl, device = self.device).unsqueeze(0)
                            pe = (rotary(h, pos, layer_types[idx]) if layer_types
                                  else rotary(h, pos))
                            out = layer(
                                h,
                                position_ids = pos,
                                position_embeddings = pe,
                                cache_position = torch.arange(sl, device = self.device),
                                use_cache = False,
                                **({"shared_kv_states": shared_kv[si]}
                                   if takes_shared_kv else {}),
                            )
                            nxt.append(out[0] if isinstance(out, tuple) else out)
                    except (TypeError, AttributeError) as e:
                        # The block wants something a plain hidden-state forward does not
                        # carry. Gemma-3n-style stacks are the case in hand: the layer
                        # takes a per-layer embedding side channel and dies on
                        # `Tensor * None` inside its own forward before any linear runs.
                        # Say so, rather than surfacing an arithmetic error from inside
                        # transformers that looks like a quantizer bug.
                        for hk in hooks:
                            hk.remove()
                        raise RuntimeError(
                            f"calibrated quantization: decoder layer {idx} "
                            f"({type(layer).__name__}) cannot be driven by hidden states "
                            f"alone -- it raised {type(e).__name__}: {e}. This "
                            f"architecture feeds its blocks inputs the per-block "
                            f"calibration loop does not reproduce; use method: sinq, "
                            f"which needs no activations at all."
                        ) from e
                    for hk in hooks:
                        hk.remove()
                    hidden = nxt
                    acts = {k: torch.cat(v, dim = 0) for k, v in acts.items()}
                    # A linear that never fired has no activations to calibrate against.
                    # SINQ's awq path multiplies the weight by them and would die on
                    # `Tensor * None`; quantizing those few uncalibrated instead would
                    # silently mix two methods inside one model, which is worse. Gemma-3n
                    # style stacks hit this: `per_layer_input_gate` and
                    # `per_layer_projection` are fed by a per-layer embedding side channel
                    # rather than by the hidden states this loop propagates.
                    missing = [n for n, sub in layer.named_modules()
                               if isinstance(sub, nn.Linear) and n not in acts]
                    if missing:
                        raise RuntimeError(
                            f"calibrated quantization: {len(missing)} linear(s) in decoder "
                            f"layer {idx} received no activations because a plain "
                            f"hidden-state forward does not reach them "
                            f"({', '.join(missing[:4])}). This architecture feeds them "
                            f"from a side channel the per-block calibration loop does not "
                            f"reproduce; use method: sinq, which needs no activations."
                        )

                # Replace in place, parent by parent. SINQLinear(del_orig=True) drops the
                # dense weight as it goes, so the bf16 block is never fully duplicated.
                for pname, parent in list(layer.named_modules()):
                    for cname, child in list(parent.named_children()):
                        if not isinstance(child, nn.Linear):
                            continue
                        full = f"{pname}.{cname}" if pname else cname
                        setattr(parent, cname, SINQLinear(
                            child, cfg,
                            compute_dtype = self.dtype,
                            device = str(self.device),
                            layer_activations = acts.get(full),
                        ))
                del acts
                free_mem()
                pb.update(idx + 1)

        _sinqlin._HAVE_GEMLITE = _gemlite_was

        # The skeleton exists only to be filled block by block; from here the model is
        # fully resident and scores on the ordinary path.
        self.streaming = False

    def _sinq_storage_bits(self):
        """Bits held by in-process SINQ layers, which no parameter walk can see.

        `W_q` is a plain tensor attribute and the scales/zeros live in a plain dict, so
        `named_parameters()` and `named_buffers()` both return nothing for a quantized
        layer -- see the fallback in __init__. On a checkpoint that is answered by reading
        the file; quantized in process there is no file, so the module tree has to be
        walked by attribute instead. Returns (bits, logical weight count).
        """
        bits = numel = 0
        for m in self.model.modules():
            wq = getattr(m, "W_q", None)
            if wq is None or not torch.is_tensor(wq):
                continue
            meta = getattr(m, "meta", None) or {}
            nbits = meta.get("nbits") or self.quantize_spec.get("nbits", 4)
            bits += wq.numel() * wq.element_size() * 8
            # meta nests, and not as a dict: with quantized metadata (SINQ's default)
            # meta["scale"] and meta["zero"] are *tuples* of an int8 payload plus its own
            # fp16 min and scale -- the three the checkpoint writes as meta.scale.{m,s,x}.
            # Counting only top-level tensors undercounts by 0.27 bpw at group 64 (4.010
            # against the file's 4.276), which is precisely the int8 scale and zero
            # payloads at 16 bits per group of 64. Walk containers, not just mappings.
            def meta_bits(v):
                if torch.is_tensor(v):
                    return v.numel() * v.element_size() * 8
                if isinstance(v, dict):
                    return sum(meta_bits(x) for x in v.values())
                if isinstance(v, (tuple, list)):
                    return sum(meta_bits(x) for x in v)
                return 0
            bits += meta_bits(meta)
            # W_q is packed: several logical weights per stored element.
            numel += wq.numel() * (wq.element_size() * 8 // int(nbits))
        return bits, numel

    def _apply_time_step_limit(self, spec):
        """Set the runtime dt clamp of every mixer that has one. spec: "config" takes the first
        time_step_limit found on the model's config or its nested configs; a [min, max] pair is
        used as given (max may be "inf"). Returns the limit applied, as a string for the settings
        printout, or None"""
        if spec is None:
            return None
        from transformers import PretrainedConfig
        if spec == "config":
            cfgs = [self.model.config] + [v for v in vars(self.model.config).values() if isinstance(v, PretrainedConfig)]
            lim = next((getattr(c, "time_step_limit") for c in cfgs if getattr(c, "time_step_limit", None) is not None), None)
            if lim is None:
                raise ValueError("time_step_limit: config declares no time_step_limit")
        else:
            lim = spec
        lim = tuple(float(v) for v in lim)
        assert len(lim) == 2, "time_step_limit: [min, max]"
        n = 0
        for m in self.model.modules():
            if hasattr(m, "time_step_limit"):
                m.time_step_limit = lim
                n += 1
        if not n:
            raise ValueError("time_step_limit: no module with a time_step_limit attribute")
        return f"[{lim[0]:g}, {lim[1]:g}] ({n} mixers)"

    def _text_parts(self):
        """(base, head): the module whose forward returns last_hidden_state, and the output
        embedding. Multimodal wrappers that nest a bare text model expose both through the usual
        base_model / get_output_embeddings; wrappers that nest a complete causal LM under
        language_model (NemotronH Omni: a *ForCausalLM with its own lm_head, and no
        base_model_prefix of their own) are descended into"""
        m = self.model
        while True:
            base = getattr(m, "base_model", m)
            if base is not m:
                m = base
                continue
            lm = getattr(m, "language_model", None)
            if lm is None or getattr(lm, "get_output_embeddings", lambda: None)() is None:
                break
            m = lm
        head = self.model.get_output_embeddings()
        if head is None:
            inner = self.model
            while head is None and getattr(inner, "language_model", None) is not None:
                inner = inner.language_model
                head = inner.get_output_embeddings()
        return m, head

    def _decoder_layers(self):
        """The decoder layer list: the largest ModuleList under the text base that no other
        candidate ModuleList contains. Per-expert MoE implementations (Ling) hold a ModuleList
        of hundreds of experts inside every layer, which would win on size alone; the layer
        list is the outermost one. Mixed child types are allowed (Ling appends its MTP layer
        to the list). Searching the text base only keeps a vision tower's block list (deeper
        than a short text stack) out of the running"""
        base, _ = self._text_parts()
        lists = [m for m in base.modules() if isinstance(m, torch.nn.ModuleList) and len(m) >= 4]
        inner = set()
        for m in lists:
            for sub in m.modules():
                if sub is not m and isinstance(sub, torch.nn.ModuleList):
                    inner.add(id(sub))
        outer = [m for m in lists if id(m) not in inner]
        if not outer:
            raise RuntimeError("Could not locate decoder layer list for noise injection")
        return max(outer, key = len)

    def _noise_hooks(self, noise_eps, row_of):
        # Noise keyed to (row, layer), reseeded per call: a row's noise floor then does not
        # depend on which rows ran before it, how many, or how a streamed pass grouped them.
        # (One generator consumed in call order made each row's floor a function of the whole
        # trace: grouping moved a 37-row floor by 1.2%.) row_of() gives the row's index in
        # the caller's trace
        gens = {}
        def make(li):
            def hook(module, inputs, output):
                out = output[0] if isinstance(output, tuple) else output
                out = apply_mult_noise(out, noise_eps, gens, noise_seed(row_of(), li))
                if isinstance(output, tuple):
                    return (out,) + output[1:]
                return out
            return hook
        return [layer.register_forward_hook(make(li)) for li, layer in enumerate(self._decoder_layers())]

    # ------ streaming machinery

    CT_SUFFIXES = ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape", "weight_g_idx",
                   "weight_global_scale", "input_global_scale")

    def _read_shard(self, name):
        fn, ck_name = self.tensor_index[name]
        fn = os.path.join(self.source, fn)
        if fn not in self.shard_handles:
            from safetensors import safe_open
            self.shard_handles[fn] = safe_open(fn, framework = "pt", device = "cpu")
        return self.shard_handles[fn].get_tensor(ck_name)

    def _nbytes(self, name):
        return self.tensor_nbytes[self.tensor_index[name][1]]

    AWQ_SUFFIXES = ("qweight", "qzeros", "scales")
    AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)   # AutoAWQ packs columns as 0,2,4,6,1,3,5,7

    def _dequant_awq(self, stem):
        """Dequantize an AutoAWQ GEMM weight to [out, in] float32: (q - zero) * scale per group of
        input rows, both q and zero unpacked from int32 nibbles and put back in column order"""
        bits, group = self.awq_bits, self.awq_group
        shifts = torch.arange(0, 32, bits, dtype = torch.int32)
        mask = (1 << bits) - 1
        order = torch.arange(32 // bits).view(1, -1)[:, list(self.AWQ_REVERSE_ORDER)].view(-1)

        def unpack(t):                                         # int32 [rows, cols/8] -> [rows, cols]
            u = (t.unsqueeze(-1) >> shifts) & mask             # [rows, cols/8, 8], nibble k at shift 4k
            return u[:, :, order].reshape(t.shape[0], -1)

        q = unpack(self._read_shard(f"{stem}.qweight"))        # [in, out]
        z = unpack(self._read_shard(f"{stem}.qzeros"))         # [in/group, out]
        scale = self._read_shard(f"{stem}.scales").float()     # [in/group, out]
        w = (q - z.repeat_interleave(group, dim = 0)).float() * scale.repeat_interleave(group, dim = 0)
        return w.t().contiguous()

    def _dequant_ct(self, stem):
        """Dequantize a compressed-tensors pack-quantized weight: sequentially nibble-packed
        signed ints in int32 words, per-group scales, optional zero point"""
        bits = self.ct_bits or 4
        packed = self._read_shard(f"{stem}.weight_packed")          # int32 [out, in * bits/32]
        scale = self._read_shard(f"{stem}.weight_scale").float()    # [out, groups]
        shape = self._read_shard(f"{stem}.weight_shape").tolist()   # [out, in]
        shifts = torch.arange(0, 32, bits, dtype = torch.int32)
        mask = (1 << bits) - 1
        q = (packed.unsqueeze(-1) >> shifts) & mask
        q = q.flatten(1)[:, :shape[1]]
        q = q - (1 << (bits - 1))  # values are stored offset-binary (e.g. int4 as value + 8)
        zp_name = f"{stem}.weight_zero_point"
        group = shape[1] // scale.shape[1]
        if zp_name in self.tensor_index:
            zp = self._read_shard(zp_name)
            if zp.dtype == torch.int32:
                # Packed offset-binary like the weights, but the packing axis differs by
                # tensor: zero points are [out, groups] packed along whichever dim makes the
                # int32 count fit (observed: along out, unlike the weights)
                per_word = 32 // bits
                z = (zp.unsqueeze(-1) >> shifts) & mask
                if zp.shape[0] * per_word == shape[0]:      # packed along dim 0 (out)
                    zp = z.permute(0, 2, 1).reshape(-1, zp.shape[1])[:shape[0]]
                else:                                       # packed along dim 1 (groups)
                    zp = z.flatten(1)[:, :scale.shape[1]]
                zp = zp - (1 << (bits - 1))
            q = q - zp.repeat_interleave(group, dim = 1)
        return q.to(torch.float32) * scale.repeat_interleave(group, dim = 1)

    def _dequant_mlx(self, stem):
        """Dequantize an MLX affine weight (mlx.core.quantize): unsigned ints packed LSB-first
        into one contiguous bitstream of uint32 words per row, w = q * scale + bias with a scale
        and a bias per group of inputs. The bit width follows from the shapes, so a mixed pack
        only needs its per-module group sizes. Runs on the compute device in row chunks and
        returns the compute dtype: embedding and head tables are too large to unpack in one piece"""
        packed = self._read_shard(f"{stem}.weight").view(torch.int32)
        scales = self._read_shard(f"{stem}.scales")
        biases = self._read_shard(f"{stem}.biases")
        assert packed.ndim == 2 and scales.shape == biases.shape, f"{stem}: unexpected MLX quantized layout"
        ck_stem = self.tensor_index[f"{stem}.weight"][1][:-len(".weight")]
        spec = self.mlx.get(ck_stem)
        spec = spec if isinstance(spec, dict) else self.mlx
        gs = spec["group_size"]
        rows, words = packed.shape
        n = scales.shape[1] * gs
        bits = words * 32 // n
        assert bits * n == words * 32 and bits == spec.get("bits", bits), \
            f"{stem}: {words} words per row do not hold {n} values of {spec.get('bits')} bits"
        dev = self.device
        offs = torch.arange(n, device = dev, dtype = torch.int64) * bits
        w0, sh = offs >> 5, offs & 31
        out = torch.empty((rows, n), dtype = self.dtype, device = dev)
        step = max(1, (1 << 27) // n)
        for a in range(0, rows, step):
            p = packed[a : a + step].to(dev).to(torch.int64) & 0xFFFFFFFF
            p = torch.nn.functional.pad(p, (0, 1))
            q = ((p[:, w0] | (p[:, w0 + 1] << 32)) >> sh) & ((1 << bits) - 1)
            w = q.to(torch.float32).view(-1, n // gs, gs)
            w = w * scales[a : a + step].to(dev, torch.float32).unsqueeze(-1)
            w += biases[a : a + step].to(dev, torch.float32).unsqueeze(-1)
            out[a : a + step] = w.view(-1, n)
        return out

    # fp4 e2m1 magnitudes for codes 0-7; codes 8-15 mirror negative (sign is the msb)
    NVFP4_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

    def _modeling_source(self, source):
        """Where the model class came from: the transformers module, or for remote code the
        cached copy, checked against the same-named file in the model directory so a patched
        modeling file can be confirmed to be the one in use"""
        import inspect, hashlib
        cls = type(self.model)
        try:
            path = inspect.getsourcefile(cls)
        except TypeError:
            path = None
        if not path:
            return cls.__module__
        if cls.__module__.startswith("transformers."):
            return f"{cls.__module__}.{cls.__name__}"
        local = os.path.join(source, os.path.basename(path))
        if os.path.isfile(local):
            same = hashlib.sha256(open(path, "rb").read()).digest() == hashlib.sha256(open(local, "rb").read()).digest()
            return f"{local} ({'in use' if same else 'DIFFERS from the loaded copy ' + path})"
        return path

    def _scale_float(self, s):
        """Scale sidecar to fp32. E8M0 exponent bytes (DeepSeek-V4 ue8m0, stored as uint8 or
        torch.float8_e8m0fnu) decode as 2^(byte - 127); everything else casts directly."""
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if s.dtype == torch.uint8 or (e8m0 is not None and s.dtype == e8m0):
            return (s.view(torch.uint8).float() - 127.0).exp2()
        return s.float()

    def _dequant_scaled(self, name):
        """Dequantize a weight stored under its plain name with a weight_scale sidecar:
        ModelOpt NVFP4 (uint8-packed e2m1 nibble pairs low-first, fp8-e4m3 scale per group,
        fp32 global scale) when weight_scale_2 exists, else FP8 (e4m3 values; per-tensor
        scalar for ModelOpt, [out, 1] channel scale or [out/128, in/128] block grid for
        compressed-tensors float-quantized).
        FP8 with blockwise weight_scale_inv (DeepSeek-style 128x128 blocks; despite the name,
        dequantization MULTIPLIES by it) is handled first, as is the equivalent DeepSeek-V4
        "<stem>.scale" sidecar convention (fp8 128x128 grid on dense weights, [out, in/32]
        e8m0 grid on int8-packed fp4 expert weights; block shape derives from the grid).
        All conventions validated against the bf16 originals."""
        w = self._read_shard(name)
        if w.dtype == torch.int8:
            # DeepSeek-V4 fp4 experts: two e2m1 values per byte, low nibble first
            u8 = w.view(torch.uint8)
            lut = self.NVFP4_LUT.to(w.device)
            w = torch.stack([lut[(u8 & 0x0F).long()], lut[(u8 >> 4).long()]], dim = -1).flatten(1)
        si = None
        if f"{name}_scale_inv" in self.tensor_index:
            si = self._scale_float(self._read_shard(f"{name}_scale_inv"))
        elif name.endswith(".weight") and f"{name[:-len('.weight')]}.scale" in self.tensor_index:
            si = self._scale_float(self._read_shard(f"{name[:-len('.weight')]}.scale"))
        def blocks(sc):
            # Block grid of any rank: per-tensor scalar (Mistral-Small-4 dense weights),
            # per-expert [E, 1, 1] on fused 3D expert stacks, the 2D 128x128 DeepSeek grid, or
            # compressed-tensors' block strategy (llm-compressor FP8_BLOCK: [out/128, in/128])
            if sc.ndim > 0:
                assert sc.ndim == w.ndim, f"{name}: scale rank {sc.ndim} vs weight rank {w.ndim}"
                for d in range(w.ndim):
                    if sc.shape[d] != w.shape[d] and sc.shape[d] != 1:
                        if w.shape[d] % sc.shape[d] == 0:
                            bs = w.shape[d] // sc.shape[d]
                        else:
                            # The dimension ends in a partial block (Ling's 576-row
                            # kv_a_proj_with_mqa under a 5-row grid), so the ratio is not
                            # the block size: take it from the checkpoint's block shape
                            # (last dims), else the DeepSeek 128 default, and check coverage
                            blk = self.scale_block[d - (w.ndim - len(self.scale_block))] \
                                if 0 <= d - (w.ndim - len(self.scale_block)) < len(self.scale_block) else 128
                            bs = int(blk)
                            assert (w.shape[d] + bs - 1) // bs == sc.shape[d], \
                                f"{name}: {sc.shape[d]} scale blocks of {bs} do not cover dim {d} of {tuple(w.shape)}"
                        sc = sc.repeat_interleave(bs, dim = d).narrow(d, 0, w.shape[d])
            return sc
        if si is not None:
            return w.float() * blocks(si)
        scale = self._read_shard(f"{name}_scale").float()
        if scale.ndim == 1:
            scale = scale.unsqueeze(1)
        if f"{name}_scale_2" not in self.tensor_index and scale.ndim == w.ndim:
            return w.float() * blocks(scale)
        if f"{name}_scale_2" in self.tensor_index:
            ws2 = self._read_shard(f"{name}_scale_2").float()
            q = torch.stack([(w & 0xF).long(), (w >> 4).long()], dim = -1).flatten(1)
            group = q.shape[1] // scale.shape[1]
            return self.NVFP4_LUT[q] * scale.repeat_interleave(group, dim = 1) * ws2
        return w.float() * scale

    def _dequant_ct_nvfp4(self, stem):
        """Dequantize a compressed-tensors nvfp4-pack-quantized weight: uint8-packed e2m1
        nibble pairs low-first, fp8-e4m3 scale per group, and a global scale the stored
        per-group scales are DIVIDED by (it maps them into fp8 range at quantization time)"""
        packed = self._read_shard(f"{stem}.weight_packed")
        scale = self._read_shard(f"{stem}.weight_scale").float()
        gs = self._read_shard(f"{stem}.weight_global_scale").float()
        q = torch.stack([(packed & 0xF).long(), (packed >> 4).long()], dim = -1).flatten(1)
        group = q.shape[1] // scale.shape[1]
        return self.NVFP4_LUT[q] * scale.repeat_interleave(group, dim = 1) / gs

    def _stored_bits(self, name):
        """Actual stored size in the checkpoint for a module-side tensor name, including any
        quantization metadata; None if the name cannot be resolved"""
        import re
        if name in self.tensor_index:
            total = 8 * self._nbytes(name)
            if name.endswith(".weight"):
                # ModelOpt-style scale sidecars stored next to the weight itself
                stem = name[:-len(".weight")]
                for s in ("weight_scale", "weight_scale_2", "weight_scale_inv", "input_scale", "input_global_scale", "scale",
                          "scales", "biases"):
                    if f"{stem}.{s}" in self.tensor_index:
                        total += 8 * self._nbytes(f"{stem}.{s}")
            # Underscore sidecars on suffix-less fused tensors (fp8 expert stacks)
            for s in ("_scale", "_scale_inv"):
                if f"{name}{s}" in self.tensor_index:
                    total += 8 * self._nbytes(f"{name}{s}")
            return total
        if name.endswith(".weight"):
            stem = name[:-len(".weight")]
            bits = [8 * self._nbytes(f"{stem}.{s}") for s in self.CT_SUFFIXES + self.AWQ_SUFFIXES
                    if f"{stem}.{s}" in self.tensor_index]
            if bits:
                return sum(bits)
        if f"{name}_blocks" in self.tensor_index:
            return 8 * (self._nbytes(f"{name}_blocks") + self._nbytes(f"{name}_scales"))
        if name == self.head_weight_name and self.embed_weight_name in self.tensor_index:
            return 8 * self._nbytes(self.embed_weight_name)
        for target, sources, ops in self.converters:
            if not (name == target or name.endswith("." + target)):
                continue
            prefix = name[:-len(target)]
            total = 0
            for sp in sources:
                pat = re.compile(
                    "^" + re.escape(prefix + sp).replace(r"\*", r"\d+") + r"(_packed|_scale|_zero_point|_shape|_g_idx)?$"
                )
                total += sum(8 * self._nbytes(k) for k in self.tensor_index if pat.match(k))
            if total:
                return total
        fm = re.match(r"^(.*\.experts)\.(gate_up_proj|up_proj|down_proj)$", name)
        if fm:
            prefix, kind = fm.group(1), fm.group(2)
            parts = {"down_proj": ("down",), "up_proj": ("up",), "gate_up_proj": ("gate", "up")}[kind]
            pat = re.compile(
                "^" + re.escape(prefix) + r"\.\d+\.(" + "|".join(parts) +
                r")_proj\.(weight(_packed|_scale|_scale_inv|_zero_point|_shape|_g_idx)?|qweight|qzeros|scales)$")
            total = sum(8 * self._nbytes(k) for k in self.tensor_index if pat.match(k))
            if total:
                return total
        return None

    def _get_tensor(self, name):
        import re
        if name in self.tensor_index:
            if self.mlx is not None and name.endswith(".weight") \
                    and f"{name[:-len('.weight')]}.scales" in self.tensor_index:
                return self._dequant_mlx(name[:-len(".weight")])
            # ModelOpt, ct-float-quantized and fp8 keep the quantized tensor under the plain
            # .weight name; the scale sidecar marks it as needing dequant. Fused fp8 expert
            # tensors (Mistral-Small-4 experts.gate_up_proj etc.) carry the same _scale_inv
            # sidecar without a .weight suffix
            if self.dequant_scaled and (
                    f"{name}_scale" in self.tensor_index or f"{name}_scale_inv" in self.tensor_index
                    or (name.endswith(".weight") and f"{name[:-len('.weight')]}.scale" in self.tensor_index)):
                return self._dequant_scaled(name)
            return self._read_shard(name)
        if name == self.head_weight_name and self.embed_weight_name in self.tensor_index:
            return self._read_shard(self.embed_weight_name)  # tied embeddings

        # gpt-oss-style MXFP4 (<name>_blocks + <name>_scales, e.g. mlp.experts.gate_up_proj):
        # transformers' own converter handles the fp4-pair unpack, e8m0 ldexp and the transpose
        # into module orientation
        if f"{name}_blocks" in self.tensor_index:
            from transformers.integrations.mxfp4 import convert_moe_packed_tensors
            return convert_moe_packed_tensors(
                self._read_shard(f"{name}_blocks"), self._read_shard(f"{name}_scales"))

        # compressed-tensors packed weight: nvfp4 when a global scale exists, int otherwise
        if name.endswith(".weight"):
            stem = name[:-len(".weight")]
            if f"{stem}.qweight" in self.tensor_index:
                return self._dequant_awq(stem)
            if f"{stem}.weight_packed" in self.tensor_index:
                if f"{stem}.weight_global_scale" in self.tensor_index:
                    return self._dequant_ct_nvfp4(stem)
                return self._dequant_ct(stem)

        # Per-expert checkpoints vs fused-expert module trees (mistral4 AWQ/compressed-tensors:
        # experts.{i}.{gate,up,down}_proj vs experts.gate_up_proj) with no declared conversion
        # mapping: stack the per-expert tensors, resolving each recursively so quantized
        # formats dequantize on the way in. Module orientation is (E, out, in), gate rows first
        fm = re.match(r"^(.*\.experts)\.(gate_up_proj|down_proj)$", name)
        if fm:
            prefix, kind = fm.group(1), fm.group(2)
            probe = "down" if kind == "down_proj" else "gate"
            e = 0
            while (f"{prefix}.{e}.{probe}_proj.weight" in self.tensor_index or
                   f"{prefix}.{e}.{probe}_proj.weight_packed" in self.tensor_index or
                   f"{prefix}.{e}.{probe}_proj.qweight" in self.tensor_index):
                e += 1
            if e:
                if kind == "down_proj":
                    return torch.stack([self._get_tensor(f"{prefix}.{i}.down_proj.weight") for i in range(e)])
                return torch.stack([
                    torch.cat([self._get_tensor(f"{prefix}.{i}.gate_proj.weight"),
                               self._get_tensor(f"{prefix}.{i}.up_proj.weight")], dim = 0)
                    for i in range(e)])

        # Merge-type conversion (fused MoE experts): gather the per-expert source tensors for
        # this prefix, stack each source group (MergeModulelist), then concatenate groups
        # (Concatenate) if the converter has more than one. Sources resolve recursively, so
        # quantized per-expert weights dequantize on the way in
        for target, sources, ops in self.converters:
            if not (name == target or name.endswith("." + target)):
                continue
            prefix = name[:-len(target)]
            merge_dim = next((getattr(o, "dim", 0) for o in ops if type(o).__name__ == "MergeModulelist"), 0)
            cat_dim = next((getattr(o, "dim", 1) for o in ops if type(o).__name__ == "Concatenate"), None)
            groups = []
            for sp in sources:
                base = prefix + sp
                if "*" not in base:
                    # Literal (non-wildcard) source, e.g. glm5_next's per-head conv weights
                    # q/k/v_conv1d.weight -> Concatenate into conv1d.weight: resolve the
                    # single tensor directly (recursively, so quantized formats dequantize)
                    groups.append(self._get_tensor(base))
                    continue
                if base.endswith(".weight"):
                    stem_re = re.compile(
                        "^" + re.escape(base[:-len(".weight")]).replace(r"\*", r"(\d+)") + r"\.weight(_packed)?$"
                    )
                    matched = {}
                    for key in self.tensor_index:
                        m = stem_re.match(key)
                        if m:
                            matched[int(m.group(1))] = key[:key.rindex(".weight")]
                    if not matched:
                        raise KeyError(f"No checkpoint tensors match {base}")
                    tensors = [self._get_tensor(matched[i] + ".weight") for i in sorted(matched)]
                else:
                    pat = re.compile("^" + re.escape(base).replace(r"\*", r"(\d+)") + "$")
                    matched = sorted(
                        (int(m.group(1)), key)
                        for key in self.tensor_index
                        if (m := pat.match(key))
                    )
                    if not matched:
                        raise KeyError(f"No checkpoint tensors match {base}")
                    tensors = [self._read_shard(k) for _, k in matched]
                groups.append(torch.stack(tensors, dim = merge_dim))
            return torch.cat(groups, dim = cat_dim) if cat_dim is not None and len(groups) > 1 else groups[0]

        raise KeyError(f"{name} not found in checkpoint shards")

    def _plain_fp32(self, name):
        """True for tensors stored fp32 and read verbatim (no dequant): these are exactly the
        ones from_pretrained's _keep_in_fp32_modules lists keep in fp32 (hc mixers, sinks,
        position biases, norms), so the streamed skeleton must too or mHC/routing amplify the
        bf16 rounding into a visible reference deviation."""
        if name not in self.tensor_index:
            return False
        if f"{name}_scale" in self.tensor_index or f"{name}_scale_inv" in self.tensor_index:
            return False
        if name.endswith(".weight") and f"{name[:-len('.weight')]}.scale" in self.tensor_index:
            return False
        return True

    def _materialize(self, module):
        prefix = self.prefix[id(module)]
        sd = {}
        shims = []
        for pn, param in module.named_parameters():
            full = f"{prefix}.{pn}" if prefix else pn
            if full not in self.tensor_index and full.endswith(".weight") \
                    and f"{full[: -len('.weight')]}.shard_0.weight" in self.tensor_index:
                # Parameter stored as shard_N pieces too large to concatenate (Qwen4Exp's
                # ~100 GB n-gram table): serve it from the mmapped shards instead
                shims.append(pn)
                continue
            t = self._get_tensor(full)
            mlx_fp32 = False
            if self.mlx is not None:
                if t.ndim >= 3 and t.shape != param.shape:
                    t = t.movedim(-1, 1)
                if t.ndim == 1 and full.endswith(self.mlx_norm_shift):
                    # Kept in fp32: the difference is not always representable in bf16, and the
                    # norm adds the 1 back in fp32, which restores the stored gain exactly
                    t = t.float() - 1.0
                    mlx_fp32 = True
            keep_fp32 = t.dtype == torch.float32 and (mlx_fp32 or self._plain_fp32(full))
            if keep_fp32 and not mlx_fp32 and getattr(self, "awq_bits", None) and param.dtype != torch.float32:
                # AutoAWQ exporters store some unquantized tensors fp32 that the model keeps in its
                # own dtype (QuantTrio's Qwen3.6-35B-A3B: every router, which then met bf16 hidden
                # states). Scoped to AWQ so no other checkpoint's, nor the bf16 reference's,
                # numerics move under a logit cache that does not key on this rule
                keep_fp32 = False
            if t.is_floating_point() and not keep_fp32:
                t = t.to(self.device, self.dtype)
            else:
                t = t.to(self.device)
            sd[pn] = t
        module.load_state_dict(sd, strict = False, assign = True)
        for pn in shims:
            self._install_shard_shim(module, prefix, pn)
        for pn, p in module.named_parameters():
            if p.is_meta:
                raise RuntimeError(f"No checkpoint tensor for {self.prefix[id(module)]}.{pn}")
        if self.w4a4_sim:
            self._install_a4_wraps(module, prefix)

    NVFP4_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

    def _nvfp4_fq(self, x, gs):
        """NVFP4 fake-quant: per-16-group e4m3 scale = e4m3(amax / 6 / gs), values rounded to
        the e2m1 grid. Returns x.dtype."""
        lut = self.NVFP4_POS.to(x.device)
        mid = (lut[1:] + lut[:-1]) / 2
        xr = x.float().reshape(-1, 16)
        amax = xr.abs().amax(dim = 1, keepdim = True)
        sg = (amax / 6.0 / gs).to(torch.float8_e4m3fn).float() * gs
        sg = torch.where(sg == 0, torch.ones_like(sg), sg)
        q = xr / sg
        v = lut[torch.bucketize(q.abs().clamp(max = 6.0), mid)] * q.sign()
        return (v * sg).reshape(x.shape).to(x.dtype)

    def _fp8_fq(self, x, s):
        """Static per-tensor FP8 fake-quant (ModelOpt FP8 recipe): e4m3 values of x / s, saturated
        at the e4m3 range, scaled back. Returns x.dtype."""
        return ((x.float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s).to(x.dtype)

    def _install_a4_wraps(self, module, prefix):
        """Emulate the checkpoint's static activation quantization where it declares input
        scales. Fused-expert modules with a forward(hidden, top_k_index, top_k_weights), gated
        (Qwen3Next-style gate_up_proj) or gateless (NemotronH up_proj), get per-expert NVFP4
        fake-quant on both GEMM inputs when the checkpoint carries per-expert input_scale
        tensors; plain fp8 Linears (scalar weight_scale, no weight_scale_2) get a per-tensor e4m3
        fake-quant of their input. Modules without input scales are left alone and counted
        nowhere, so a4_count stays 0 for a checkpoint the simulation does not cover."""
        import torch.nn.functional as F
        for name, sub in module.named_modules():
            pset = dict(sub.named_parameters(recurse = False))
            # The root module (a materialized lm_head) comes back with an empty name
            stem = ".".join(part for part in (prefix, name) if part)
            gated = "gate_up_proj" in pset
            if (gated or "up_proj" in pset) and "down_proj" in pset and pset["down_proj"].dim() == 3:
                E = pset["down_proj"].shape[0]
                first = "gate" if gated else "up"
                if f"{stem}.0.{first}_proj.input_scale" not in self.tensor_index:
                    continue
                us = torch.tensor([float(self._read_shard(f"{stem}.{e}.{first}_proj.input_scale"))
                                   for e in range(E)])
                ds = torch.tensor([float(self._read_shard(f"{stem}.{e}.down_proj.input_scale"))
                                   for e in range(E)])
                orig = sub.forward

                def a4_forward(hidden_states, top_k_index, top_k_weights, _m = sub, _us = us, _ds = ds, _gated = gated):
                    final = torch.zeros_like(hidden_states)
                    with torch.no_grad():
                        # One spare class: routers that pad with the expert count as a sentinel
                        mask = F.one_hot(top_k_index, num_classes = _m.num_experts + 1).permute(2, 1, 0)
                        hit = torch.greater(mask.sum(dim = (-1, -2)), 0).nonzero()
                    for e in hit:
                        e = int(e[0])
                        if e == _m.num_experts:
                            continue
                        pos, tok = torch.where(mask[e])
                        cs = self._nvfp4_fq(hidden_states[tok], float(_us[e]))
                        if _gated:
                            gate, up = F.linear(cs, _m.gate_up_proj[e]).chunk(2, dim = -1)
                            h = _m.act_fn(gate) * up
                        else:
                            h = _m.act_fn(F.linear(cs, _m.up_proj[e]))
                        h = self._nvfp4_fq(h, float(_ds[e]))
                        h = F.linear(h, _m.down_proj[e])
                        h = h * top_k_weights[tok, pos, None]
                        final.index_add_(0, tok, h.to(final.dtype))
                    return final

                sub.forward = a4_forward
                self.a4_wraps.append((sub, orig))
                self.a4_count[0] += 1
            elif isinstance(sub, torch.nn.Linear) and f"{stem}.input_scale" in self.tensor_index \
                    and f"{stem}.weight_scale" in self.tensor_index and f"{stem}.weight_scale_2" not in self.tensor_index:
                s8 = float(self._read_shard(f"{stem}.input_scale"))
                self.a4_hooks.append(sub.register_forward_pre_hook(
                    lambda m, args, _s = s8: (self._fp8_fq(args[0], _s),) + tuple(args[1:])))
                self.a4_count[1] += 1

    def _install_shard_shim(self, module, prefix, pn):
        stem_local = pn[: -len(".weight")]
        stem_full = f"{prefix}.{stem_local}" if prefix else stem_local
        shards = []
        while f"{stem_full}.shard_{len(shards)}.weight" in self.tensor_index:
            shards.append(self._read_shard(f"{stem_full}.shard_{len(shards)}.weight"))
        owner = module.get_submodule(stem_local)
        parent_path, _, owner_name = stem_local.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        # fp8-stored tables (Qwen3.8-Flash-Next nvfp4 export) carry one global weight_scale
        scale = None
        if f"{stem_full}.weight_scale" in self.tensor_index:
            scale = self._read_shard(f"{stem_full}.weight_scale").float().flatten()[0].item()
        parent._modules[owner_name] = _ShardGatherEmbedding(shards, self.dtype, scale)
        self.shard_shims.append((parent, owner_name, owner))

    def _dematerialize(self, module):
        while self.a4_wraps:
            sub, orig = self.a4_wraps.pop()
            sub.forward = orig
        while self.a4_hooks:
            self.a4_hooks.pop().remove()
        while self.shard_shims:
            parent, name, orig = self.shard_shims.pop()
            parent._modules[name] = orig            # original keeps its meta weight
        for sub in module.modules():
            for pn, p in list(sub._parameters.items()):
                if p is not None and not p.is_meta:
                    sub._parameters[pn] = torch.nn.Parameter(p.to("meta"), requires_grad = False)

    @torch.inference_mode()
    def _stream_modules(self):
        """(base, head, decoder layers, modules the streaming scheduler hooks)"""
        base, head = self._text_parts()
        layers = self._decoder_layers()
        embed = self.model.get_input_embeddings()

        # Hook the embedding, every decoder layer, and every other weight-carrying module found
        # by walking the base tree - recursing into containers that hold the special modules
        # (multimodal wrappers nest the text stack one level down) instead of hooking them
        # wholesale, so per-layer streaming is preserved. The head is streamed manually
        special = {id(embed)} | {id(m) for m in layers}
        def contains_special(m):
            return any(id(x) in special for x in m.modules())
        extra = []
        def walk(m):
            for child in m.children():
                if id(child) in special:
                    continue
                if not any(True for _ in child.parameters()):
                    continue
                if contains_special(child):
                    walk(child)
                else:
                    extra.append(child)
        walk(base)
        return base, head, layers, [embed] + list(layers) + extra

    def _run_streaming(self, ids: torch.Tensor, callback, noise_eps: float = None, ranges: list = None, row_ids: list = None):
        base, head, layers, hook_modules = self._stream_modules()

        # Layer-major streaming: every weight is read exactly ONCE for the whole trace, and
        # every row runs unpadded at its own length. Each row's forward runs in its own
        # thread; the module hooks act as a scheduler that inverts the loop order without
        # knowing any model's dataflow: a hooked module materializes once, the rows pass
        # through it one at a time (other threads suspend at the pre-hook), then it
        # dematerializes and the next module (discovered dynamically from whichever module
        # the lead row requests next) begins. Suspended rows hold only their inter-module
        # activations on the device. This replaced a chunked row-major scheme that re-read
        # all weights per chunk and hit two batched-forward failure modes besides (FLA int32
        # byte-offset overflow past 2^31 bytes of activation, and eager sparse-attention
        # indexers materializing (rows, len, heads, len) fp32 scores over the padded width)
        import threading

        nz = ids != 0
        row_len = (ids.shape[1] - nz.flip(1).int().argmax(dim = 1)) * nz.any(dim = 1).int()
        row_len = row_len.clamp(min = 1).tolist()
        # Inferring length from the last nonzero id mistakes a genuine trailing token 0 for
        # padding (in Qwen's vocab id 0 is "!"), truncating the row below its score range.
        # The score range's end is authoritative where we have it
        if ranges is not None:
            row_len = [max(n, rng[1]) for n, rng in zip(row_len, ranges)]
        num_rows = ids.shape[0]
        # A thread per row holds a cuBLAS handle per row, which runs out in the low thousands. Past
        # STREAM_BATCH_ABOVE rows (only short-row traces get there, e.g. recall_trace.py's) a "row" of
        # the scheduler below is a batch of equal-length rows: no padding, so the same computation
        batches = [[r] for r in range(num_rows)]
        if num_rows > STREAM_BATCH_ABOVE:
            by_len = {}
            for r in range(num_rows):
                by_len.setdefault(row_len[r], []).append(r)
            batches = [rs[i:i + STREAM_BATCH_SIZE] for _, rs in sorted(by_len.items())
                       for i in range(0, len(rs), STREAM_BATCH_SIZE)]
        num_rows_all, num_rows = num_rows, len(batches)

        pb_state = {"n": 0}
        pb = ProgressBar("Streaming", len(hook_modules) + 1)

        # One condition per row on one lock: only the row whose turn it is has anything to do, and a
        # single notify_all woke every row at each step, rows^2 x modules wakeups (a recall trace's
        # 18,564 rows never finished its first module)
        lock = threading.Lock()
        cvs = [threading.Condition(lock) for _ in range(num_rows)]
        st = {"active": None, "turn": 0, "error": None}
        tls = threading.local()

        def fail(e):
            if st["error"] is None:
                st["error"] = e
            for c in cvs:
                c.notify_all()

        def pre_hook(module, args):
            me = id(module)
            load = False
            with lock:
                while True:
                    if st["error"] is not None:
                        raise RuntimeError("layer-major streaming aborted")
                    if st["turn"] == tls.row:
                        if st["active"] == me:
                            return
                        if st["active"] is None:
                            st["active"] = "loading"
                            load = True
                            break
                        if st["active"] != "loading":
                            fail(RuntimeError(
                                f"module sequence diverged between rows: row {tls.row} "
                                f"reached {self.prefix.get(me, '?')} while another module "
                                f"is active (a hooked module is invoked more than once "
                                f"per forward, or rows take different paths)"))
                            raise RuntimeError("layer-major streaming aborted")
                    cvs[tls.row].wait(30.0)
            # materialize outside the lock (heavy I/O); other rows keep waiting on "loading"
            try:
                self._materialize(module)
            except Exception as e:
                with lock:
                    fail(e)
                raise
            with lock:
                st["active"] = me
                cvs[st["turn"]].notify_all()

        # PyTorch keeps a cuBLAS workspace per thread's handle (32 MiB on recent GPUs), and every
        # row here is its own live thread: 166 rows of a 200-session trace held 4.9 GiB of them,
        # more than their activations on a small model. Rows compute one at a time, so each drops
        # its workspace when its turn ends; the next one's first matmul takes it back from the
        # caching allocator (frees are stream-ordered, so in-flight kernels are safe)
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None)

        def post_hook(module, args, output):
            clear_workspaces()
            with lock:
                st["turn"] += 1
                if st["turn"] == num_rows:
                    self._dematerialize(module)
                    st["active"] = None
                    st["turn"] = 0
                    pb_state["n"] += 1
                    pb.update(pb_state["n"])
                cvs[st["turn"]].notify_all()

        hooks = []
        # Noise hooks first: they must fire inside the serialized window (before post_hook
        # advances the turn), since their torch.Generator is not thread-safe
        if noise_eps:
            def noise_row():
                r = batches[tls.row][0]
                return row_ids[r] if row_ids is not None else r
            hooks += self._noise_hooks(noise_eps, noise_row)
        for m in hook_modules:
            hooks.append(m.register_forward_pre_hook(pre_hook))
            hooks.append(m.register_forward_hook(post_hook))

        hidden_cpu = [None] * num_rows

        def worker(r):
            try:
                with torch.inference_mode(), torch.cuda.device(self.device):
                    tls.row = r
                    part = ids[batches[r]][:, :row_len[batches[r][0]]].to(self.device)
                    out = base(input_ids = part, use_cache = False).last_hidden_state
                    hidden_cpu[r] = out.to("cpu")
                    del out
            except Exception as e:
                with lock:
                    fail(e)

        try:
            with pb:
                threads = [threading.Thread(target = worker, args = (r,), daemon = True)
                           for r in range(num_rows)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                if st["error"] is not None:
                    raise st["error"]

                self._materialize(head)
                if self.w4a4_sim:
                    n_exp, n_lin = self.a4_count
                    print(f" -- w4a4_sim: {n_exp} expert modules, {n_lin} fp8 linears fake-quantized" +
                          ("" if n_exp or n_lin else "  !! nothing matched the checkpoint's input scales"))
                results = {}
                for b, rs in enumerate(batches):
                    for i, r in enumerate(rs):
                        results[r] = (b, i)
                for r in range(num_rows_all):   # callbacks in row order, which the reference store keys on
                    b, i = results[r]
                    h = hidden_cpu[b][i:i + 1]
                    offset = 0
                    if ranges is not None:      # head is position-wise: score range only
                        offset = ranges[r][0]
                        h = h[:, ranges[r][0]:ranges[r][1]]
                    logits = head(h.to(self.device))
                    if self.logit_multiplier != 1.0:
                        logits = logits * self.logit_multiplier
                    if self.logit_softcap:
                        logits = torch.tanh(logits / self.logit_softcap) * self.logit_softcap
                    callback(r, logits, offset)
                self._dematerialize(head)
                hidden_cpu.clear()
                pb.update(len(hook_modules) + 1)
        finally:
            for h in hooks:
                h.remove()

    @torch.inference_mode()
    def _stream_groups(self, ids: torch.Tensor, ranges: list = None):
        """Row index groups whose total length fits the streaming token budget."""
        lens = [r[1] for r in ranges] if ranges is not None else [ids.shape[1]] * ids.shape[0]
        budget = self.stream_tokens
        if budget is None:
            # Free memory first: the probe's frees stay reserved by the caching allocator
            free = torch.cuda.mem_get_info(self.device)[0]
            cost, transient = self._row_cost(ids, lens)
            longest = max(lens)
            if cost(longest) + transient(longest) > 0.9 * free:
                hint = ("; eager is the default for remote code: if the model's code builds its own causal mask, set "
                        "`attn_implementation: sdpa` in the spec's options (quant.py: --remote-code-attn sdpa)"
                        if getattr(self.model.config, "_attn_implementation", None) == "eager" and not self.eager_chunked
                        else "")
                raise RuntimeError(
                    f"Streaming a {longest}-token row needs {(cost(longest) + transient(longest)) / 2**30:.1f} GiB "
                    f"(probed, extrapolated), with {free / 2**30:.1f} GiB free{hint}")
            # Up to 60% of free memory for the waiting rows, less if the longest row's transient needs more of the
            # rest (the materialized module is in the transient too)
            limit = min(0.6 * free, 0.9 * free - transient(longest))
        else:
            cost = lambda l: l
            limit = budget
        groups, cur, n = [], [], 0
        for i, l in enumerate(lens):
            if cur and n + cost(l) > limit:
                groups.append(cur); cur, n = [], 0
            cur.append(i); n += cost(l)
        if cur:
            groups.append(cur)
        return groups

    @torch.inference_mode()
    def _row_cost(self, ids: torch.Tensor, lens: list):
        """(held, transient): device bytes a suspended row holds, and the active row's peak over that plus the
        materialized module, each as a function of the row's length.

        A row waits at a decoder layer's pre-hook holding whatever the model's forward keeps alive by then
        (embedding output, residual, rope tables, masks), which is up to the model's code: the hand-measured
        formula this replaced (two hidden states, one cos/sin pair and a sliding mask, from Qwen3-0.6B) missed
        Spark2.5's fp32 residual and per-layer-type rope tables, ~1.5x, and OOMed (2026-12-19). Its eager-attention
        check (8 B per head x L^2) likewise missed Spark's two extra full-size temporaries (~11 B). So measure:
        run a row under the streaming hooks through decoder layers 0..PROBE_LAYERS-1, read what is allocated at
        the pre-hooks of layers 1..PROBE_LAYERS (the most of them; not layer 0, where the residual is still the
        embedding output itself and the next layer's output is a second tensor), and the peak over the whole
        forward. Two lengths, at most PROBE_MAX_TOKENS (probing at the longest row's full length is itself what
        OOMs), fit held = a*L + b*L^2 (b: the masks) and the transient, conservative at both probe points: in the
        layers c + d*min(L^2, chunk cap), before them (the embedding table) e + f*L, the larger: query-chunked eager attention (_chunked_eager) stops the score temporaries growing
        past EAGER_CHUNK_SCORES."""
        base, _, layers, hook_modules = self._stream_modules()
        watch = {id(m): i for i, m in enumerate(layers[1:PROBE_LAYERS + 1], 1)}
        last = layers[min(PROBE_LAYERS, len(layers) - 1)]
        first = layers[0]
        r = max(range(len(lens)), key = lambda i: lens[i])
        clear_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None)
        emb = self.model.get_input_embeddings()
        embed_width = getattr(emb, "embedding_dim", None) or emb.weight.shape[-1]

        def probe(l):
            held = {}
            def pre(module, args):
                if module is first:
                    # The two phases' peaks apart: before the layers it is the embedding table (constant), in
                    # them the attention scores (L^2), and one fit across the change undercounts the L^2 term
                    held["pre_peak"] = torch.cuda.max_memory_allocated(self.device) - start
                    torch.cuda.reset_peak_memory_stats(self.device)
                if id(module) in watch:
                    clear_workspaces()      # as a suspended row does when its turn ends
                    held["bytes"] = max(held.get("bytes", 0), torch.cuda.memory_allocated(self.device) - start)
                if module is last:
                    raise _ProbeStop
                self._materialize(module)
            def post(module, args, output):
                self._dematerialize(module)
            hooks = []
            for m in hook_modules:
                hooks += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
            # Both readings with no cuBLAS workspace: this thread's can be left over from a previous
            # backend's head (32 MiB), and clearing it only at the hook read 0 bytes per token for
            # the noise-floor pass after the reference pass (2026-12-19)
            clear_workspaces()
            start = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            try:
                with torch.cuda.device(self.device):
                    base(input_ids = ids[r:r + 1, :l].to(self.device), use_cache = False)
            except _ProbeStop:
                pass
            finally:
                for h in hooks:
                    h.remove()
                for m in hook_modules:
                    self._dematerialize(m)
            if "bytes" not in held:
                raise RuntimeError(f"streaming row-cost probe: the forward never reached decoder layer 1 "
                                   f"({self.prefix.get(id(layers[1]), '?')})")
            # A suspended row holds at least its embedding output: less means the reading caught
            # something else's allocations or frees, and grouping on it would OOM
            floor = l * embed_width * torch.finfo(self.dtype).bits // 8
            if held["bytes"] < floor:
                raise RuntimeError(f"streaming row-cost probe: a {l}-token row measured {held['bytes']} bytes, under "
                                   f"its embedding output alone ({floor}); the reading is not this row's")
            layer_peak = torch.cuda.max_memory_allocated(self.device) - start
            return held["bytes"], max(0, held["pre_peak"] - held["bytes"]), max(0, layer_peak - held["bytes"])

        cfg = self.model.config
        tcfg = cfg if getattr(cfg, "hidden_size", None) else cfg.get_text_config()
        per_layer = getattr(tcfg, "per_layer_config", None)
        heads = (max((getattr(lc, "num_attention_heads", None) or 0) for lc in per_layer) if per_layer else 0) \
                or tcfg.num_attention_heads
        cap = EAGER_CHUNK_SCORES / heads if self.eager_chunked else float("inf")
        sq = lambda l: min(l * l, cap)

        l2 = min(lens[r], PROBE_MAX_TOKENS)
        l1 = l2 // 2
        m2, e2, t2 = probe(l2)
        if l1 < PROBE_MIN_TOKENS:
            # Too short to separate the terms, and too short for the L^2 ones to matter
            a, b, c, d, e, f = m2 / l2, 0.0, t2, 0.0, e2, 0.0
            at = f"{l2}"
        else:
            m1, e1, t1 = probe(l1)
            # Before the layers: e + f*L, at least both probe points
            f = max(0.0, (e2 - e1) / (l2 - l1))
            e = max(e1 - f * l1, e2 - f * l2, 0.0)
            b = (m2 / l2 - m1 / l1) / (l2 - l1)
            a = m2 / l2 - b * l2
            if b < 0:
                a, b = max(m1 / l1, m2 / l2), 0.0
            elif a < 0:
                a, b = 0.0, max(m1 / l1 ** 2, m2 / l2 ** 2)
            d = (t2 - t1) / (sq(l2) - sq(l1)) if sq(l2) > sq(l1) else 0.0
            c = t1 - d * sq(l1)
            if d < 0:
                c, d = max(t1, t2), 0.0
            elif c < 0:
                c, d = 0.0, max(t1 / sq(l1), t2 / sq(l2))
            at = f"{l1} and {l2}"
        print(f" -- streaming: a suspended row holds {a / 1024:.1f} KiB/token + {b:.2f} B/token^2; the active row "
              f"{c / 2**30:.2f} GiB + {d:.1f} B/token^2{' (chunked)' if self.eager_chunked else ''} more in the layers, "
              f"{e / 2**30:.2f} GiB + {f / 1024:.1f} KiB/token before them (probed at {at})")
        return (lambda l: a * l + b * l * l), (lambda l: max(c + d * sq(l), e + f * l))

    def run(self, ids: torch.Tensor, callback, noise_eps: float = None, ranges: list = None):
        if self.streaming:
            groups = self._stream_groups(ids, ranges)
            if len(groups) > 1:
                print(f" -- streaming {ids.shape[0]} rows in {len(groups)} groups (token budget per pass)")
            for g in groups:
                sub = ids[g]
                sub_ranges = [ranges[i] for i in g] if ranges is not None else None
                self._run_streaming(sub, lambda r, *a, g = g: callback(g[r], *a), noise_eps, sub_ranges, row_ids = g)
            return
        cur = {"row": 0}
        hooks = self._noise_hooks(noise_eps, lambda: cur["row"]) if noise_eps else []
        try:
            with ProgressBar("Evaluating", ids.shape[0]) as pb:
                for r in range(ids.shape[0]):
                    cur["row"] = r
                    row = ids[r:r + 1].to(self.model.device)
                    out = self.model(input_ids = row, use_cache = False)
                    callback(r, out.logits)
                    del out
                    pb.update(r + 1)
        finally:
            for h in hooks:
                h.remove()

    def _chunk_eager_attention(self):
        """Under eager attention, wrap each modeling module's eager_attention_forward in _chunked_eager: the
        modules defining this model's classes look it up as a global at call time, whether they dispatch through
        ALL_ATTENTION_FUNCTIONS for other backends or call it directly (Spark2.5). Returns the modules wrapped."""
        if getattr(self.model.config, "_attn_implementation", None) != "eager":
            return []
        wrapped = []
        for name in sorted({type(m).__module__ for m in self.model.modules()}):
            mod = sys.modules.get(name)
            f = getattr(mod, "eager_attention_forward", None)
            if not callable(f):
                continue
            if not getattr(f, "_qbench_chunked", False):
                mod.eager_attention_forward = _chunked_eager(f)
            wrapped.append(name.rsplit(".", 1)[-1])
        return wrapped

    def close(self):
        del self.model
        self.shard_handles.clear()
        free_mem()


class _ShardGatherEmbedding(torch.nn.Module):
    """CPU replacement for a sharded-checkpoint nn.Embedding too large to materialize
    (Qwen4Exp's 320M-row n-gram table): rows gather directly from the safetensors mmaps, so
    only the touched pages are ever read. `weight` is a one-row CPU dummy -- the HF caller
    routes ids to weight.device before the lookup and moves the rows back itself."""

    def __init__(self, shards, dtype, scale = None):
        super().__init__()
        self.shards = shards                        # plain list: stays mmap-backed, unregistered
        self.rows_per_shard = shards[0].shape[0]
        self.out_dtype = dtype
        self.scale = scale                          # global dequant scale (fp8-stored tables)
        self.weight = shards[0][:1].float().mul(scale or 1.0).to(dtype)

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = torch.empty((flat.numel(), self.shards[0].shape[1]), dtype = self.out_dtype)
        sh = flat // self.rows_per_shard
        for s in sh.unique().tolist():
            m = sh == s
            rows = self.shards[s][flat[m] - s * self.rows_per_shard].float()
            if self.scale is not None:
                rows = rows * self.scale
            out[m] = rows.to(self.out_dtype)
        return out.view(*ids.shape, -1)


def gguf_shards(source: str) -> list:
    """All files of a split GGUF ("...-00001-of-00003.gguf" naming); [source] when unsplit"""
    import re
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", source)
    if not m:
        return [source]
    base, _, n = m.group(1), m.group(2), int(m.group(3))
    shards = [f"{base}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    missing = [s for s in shards if not os.path.exists(s)]
    assert not missing, f"Split GGUF is missing shards: {missing}"
    return shards


def gguf_storage_info(source: str) -> dict:
    """bpw/vram accounting over the full tensor table, spanning all shards of a split GGUF.
    Norms/biases are < 2 dims; router gates excluded by name; token_embd is tallied under its
    own bucket and also serves as the head fallback for tied models (not double-counted:
    head_is_fallback tracks whether output.weight has since overridden it), overridden by
    output.weight when present in any shard.

    **This diverges from upstream deliberately, and the divergence is the point.** Upstream
    excludes token_embd (and per_layer_token_embd) from the walk entirely; this fork counts
    the embedding, because the EXL3 embed+head tax against GGUF is only visible if it is
    counted, and every figure in the consuming project's docs/embeddings.md and
    docs/qbench.md was taken this way. Adopting the exclusion would silently break
    comparability with all of them rather than produce an obvious error. Re-examine only
    together with those measurements.

    NextN/MTP blocks *are* excluded, adopting upstream at the v1.4.9 merge: a draft head is
    a model feature rather than a format property. Not adopted from upstream's same change:
    the per_layer_token_embd (PLE) exclusion, which is embedding-shaped and so follows the
    embedding policy above; and the hc_*/output_hc_* and *_conv1d exclusions, untested here"""
    from gguf import GGUFReader
    sum_bits = sum_numel = head_bits = head_numel = embed_bits = embed_numel = 0
    head_is_fallback = True
    mtp_prefixes = ()
    for shard_idx, shard in enumerate(gguf_shards(source)):
        reader = GGUFReader(shard)
        if shard_idx == 0:
            def kv(key):
                f = reader.fields.get(key)
                if f is None:
                    return None
                try:
                    return f.contents()
                except Exception:
                    import numpy as np
                    return int(np.array(f.parts[f.data[0]]).flatten()[0])
            arch = kv("general.architecture")
            if arch:
                nextn = kv(f"{arch}.nextn_predict_layers") or 0
                blocks = kv(f"{arch}.block_count")
                if nextn and blocks:
                    mtp_prefixes = tuple(f"blk.{i}." for i in range(int(blocks) - int(nextn), int(blocks)))
        for t in reader.tensors:
            # NextN/MTP prediction blocks, packed as the last
            # {arch}.nextn_predict_layers of {arch}.block_count. Upstream's exclusion,
            # adopted at the v1.4.9 merge: a draft head is a property of the model, not
            # of the quantization format, and the other engines count decoder layers
            # plus head only. Orthogonal to the embedding accounting below, which stays
            # ours -- see the docstring.
            if mtp_prefixes and t.name.startswith(mtp_prefixes):
                continue
            if t.name == "token_embd.weight":
                embed_bits += t.n_bytes * 8
                embed_numel += t.n_elements
                if head_is_fallback:
                    head_bits = t.n_bytes * 8
                    head_numel = t.n_elements
            elif t.name == "output.weight":
                head_bits = t.n_bytes * 8
                head_numel = t.n_elements
                head_is_fallback = False
            elif (
                t.name.endswith(".weight")
                and len(t.shape) >= 2
                and not any(k in t.name for k in GGUF_ROUTER_KEYS)
                and ".hc_" not in t.name and not t.name.startswith("output_hc_")
                and not t.name.endswith("_conv1d.weight")
            ):
                sum_bits += t.n_bytes * 8
                sum_numel += t.n_elements
        del reader
    return check_against_disk({
        "bpw_layer": sum_bits / max(sum_numel, 1),
        "bpw_head": head_bits / max(head_numel, 1),
        "bpw_embed": embed_bits / max(embed_numel, 1),
        "vram_gb": (sum_bits + head_bits + (0 if head_is_fallback else embed_bits)) / 8 / 1024 ** 3,
    }, source)


class LlamaCppBackend:
    """llama-cpp-python, asking llama.cpp for logits at the scored positions only; storage info from the GGUF tensor table.

    With logits_all, every evaluated position's logits were computed, copied to the host and stored in a
    [n_ctx, vocab] fp32 array: on swe, ~11.5k tokens of agent context ahead of a ~80-token scored response, about 1% of
    them scored, and for a 262k vocabulary (gemma-4-12B) the array alone took ~50 GiB of host memory while the GPUs sat
    at a third of their power (2026-11-20). The batch API takes a per-token logits flag; only flagged rows are computed
    and returned."""

    def __init__(self, source: str, max_len: int, device: torch.device, options: dict):
        import llama_cpp
        from llama_cpp import Llama
        self.device = device
        # A CPU-only build (or no visible GPU) ignores n_gpu_layers and runs everything on the CPU, silently: hours
        # instead of minutes, every core pinned, GPU idle (a source build without -DGGML_CUDA=on).
        # Refuse unless CPU was asked for
        if options.get("n_gpu_layers", 999) != 0 and not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError(
                "llama.cpp can't offload (llama_supports_gpu_offload() is False): no visible GPU, or a "
                "CPU-only llama-cpp-python build (no libggml-cuda.so in llama_cpp/lib), so GPU layers "
                "were requested but would run on the CPU. Rebuild it with CUDA: "
                "CMAKE_ARGS='-DGGML_CUDA=on' pip install --no-deps --force-reinstall --no-binary=llama-cpp-python "
                "llama-cpp-python -- or set options.n_gpu_layers: 0 to score on the CPU deliberately")
        self.info = gguf_storage_info(source)
        split_modes = {
            "layer": llama_cpp.LLAMA_SPLIT_MODE_LAYER,
            "row": llama_cpp.LLAMA_SPLIT_MODE_ROW,
            "none": llama_cpp.LLAMA_SPLIT_MODE_NONE,  # everything on main_gpu
        }
        self.model = Llama(
            model_path = source,
            logits_all = False,
            verbose = False,
            n_ctx = max_len,
            n_gpu_layers = options.get("n_gpu_layers", 999),
            split_mode = split_modes[options.get("split_mode", "layer")],
            main_gpu = options.get("main_gpu", 0),
        )
        self.settings = {
            "n_ctx": max_len,
            "n_gpu_layers": options.get("n_gpu_layers", 999),
            "split_mode": options.get("split_mode", "layer"),
            "main_gpu": options.get("main_gpu", 0),
            "llama_cpp": getattr(llama_cpp, "__version__", "?"),
        }

    def scored_logits(self, tokens: list, a: int):
        """Logits at positions a..len(tokens)-1, [len - a, vocab] fp32: the row is decoded in n_batch chunks as
        Llama.eval does, with the logits flag set only from position a on."""
        import llama_cpp
        import numpy as np
        m = self.model
        m.reset()
        m._ctx.kv_cache_seq_rm(-1, 0, -1)
        vocab = m.n_vocab()
        out = np.empty((len(tokens) - a, vocab), dtype = np.float32)
        batch = m._batch.batch
        done = 0
        for i in range(0, len(tokens), m.n_batch):
            chunk = tokens[i : i + m.n_batch]
            batch.n_tokens = len(chunk)
            want = 0
            for j, tok in enumerate(chunk):
                batch.token[j] = tok
                batch.pos[j] = i + j
                batch.n_seq_id[j] = 1
                batch.seq_id[j][0] = 0
                batch.logits[j] = i + j >= a
                want += i + j >= a
            m._ctx.decode(m._batch)
            if want:
                rows = np.ctypeslib.as_array(llama_cpp.llama_get_logits(m._ctx.ctx), shape = (want * vocab,))
                out[done : done + want] = rows.reshape(want, vocab)
                done += want
        return out

    def run(self, ids: torch.Tensor, callback, noise_eps: float = None, ranges: list = None):
        assert not noise_eps, "Noise injection not supported for llamacpp engine"
        with ProgressBar("Evaluating", ids.shape[0]) as pb:
            for r in range(ids.shape[0]):
                # Evaluate up to the score range's end and move only the scored positions: the
                # whole padded row as fp32 is [trace width, vocab], 10.5 GB for one row of a
                # 17k-wide trace at Qwen's vocab, which ran a 16 GB card out of memory
                a, b = ranges[r] if ranges is not None else (0, ids.shape[1])
                logits = torch.from_numpy(self.scored_logits(ids[r, :b].tolist(), a)).unsqueeze(0).to(self.device)
                callback(r, logits, a)
                pb.update(r + 1)

    def close(self):
        del self.model
        free_mem()


# ------ vLLM engine ------------------------------------------------------------------
#
# vLLM's public prompt_logprobs API is built for a UI's top-k display, not a dense
# [tokens, vocab] dump, and asking it for the full vocabulary (prompt_logprobs=-1) is
# expensive in a way that isn't just "a lot of Python objects":
#
#   >>> torch.topk(torch.randn(1024, 151936, device="cuda"), 151936, dim=-1)
#   peaks at ~7 GiB, transient, on top of the weights and KV cache -- vLLM's own
#   compute_topk_scores does exactly this per 1024-token chunk of scored prompt whenever
#   num_logprobs asks for (close to) the whole vocabulary, because k close to n makes
#   torch.topk fall back to something close to a full sort, workspace and all. That spike
#   happens *after* vLLM's memory profiler already decided how much of the GPU to give the
#   KV cache (the profiler's own warmup pass never asks for full-vocab logprobs), so it's
#   invisible to --gpu-memory-utilization and friends and shows up as an OOM inside
#   torch.topk that no amount of turning those knobs down reliably fixes -- only handing
#   KV cache *less* room works, and only by accident, by leaving more headroom for a spike
#   the profiler never saw coming.
#
# So this doesn't ask vLLM to do that sort at all. compute_topk_scores's *input* --
# `logits`, the [chunk, vocab] raw tensor computed once regardless of what width was
# requested -- is exactly what this needs, before the expensive part. Patching it to grab
# that argument and requesting prompt_logprobs=1 (not -1) means the real torch.topk vLLM
# still runs is a cheap top-1, and the tensor this wants was already sitting right there.
#
# Getting the per-request boundaries right without redoing vLLM's own request-splitting
# arithmetic (query_start_loc bookkeeping, chunked-prefill continuation, ...) is what
# max_num_seqs=1 buys: with only ever one request's prompt being scored at a time, every
# compute_topk_scores call in between "this row's prompt logprobs started" and "this row's
# prompt logprobs finished" belongs to that row, in position order, full stop. Slower than
# letting vLLM interleave requests for throughput, which is not a thing an eval harness
# needs from it.
#
# The other half of the row (the position after the last prompt token) never goes through
# prompt_logprobs at all -- vLLM only scores it if something asks it to generate, which is
# what max_tokens=1 is for. Its full-vocab distribution comes back through the ordinary
# sample-logprobs path instead, at the *requested* logprobs=-1: compute_topk_scores there
# always runs on a single row (one generated token), where the same full-width torch.topk
# costs ~0.6 GiB, not ~7 -- the row count is what made the prompt side expensive, not the
# vocab width by itself, so this path is left alone.
#
# Both hooks fire per row, not after the whole batch's generate() call returns, so this
# backend never holds more than one row's full-vocab tensor in memory at once -- at
# qbench's usual scale (10 rows, 2048 tokens, a 150-256k vocab) the alternative is tens of
# GB. EngineCoreOutput.update_from_output calls _update_sample_logprobs before
# _update_prompt_logprobs (the reverse of what the names' reading order suggests); rather
# than depend on that, whichever hook sees its half of a row arrive first stashes it and
# the other one finalizes.
#
# Three load-bearing pieces this depends on, worth knowing if a vLLM bump breaks it:
#  - VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps EngineCore in this process, or none of the
#    patched code is ever the code the actual serving path runs (it lives in a subprocess
#    by default).
#  - logprobs_mode="raw_logits" (engine-level, ModelConfig) skips softmax and any
#    temperature/top-p processing, so what's captured is the model's literal pre-softmax
#    output -- matching every other backend's convention here.
#  - compute_topk_scores is patched as bound in vllm.v1.worker.gpu.sample.prompt_logprob
#    (where compute_prompt_logprobs_with_chunking looks it up via its own `from ... import`
#    binding), not in vllm.v1.worker.gpu.sample.logprob where it's defined -- that's what
#    keeps this from also intercepting (and truncating) the sample-logprobs path, which
#    imports the same function from its original module and must keep working at full
#    width. This is the V2 GPU model runner's code path specifically (the one actually
#    active in every environment this was built and tested against); the classic runner
#    (gpu_model_runner.py, use_v2_model_runner=False) computes prompt logprobs through
#    different code this does not patch, and would need the same fix applied there too.

_VLLM_HOOK_INSTALLED = False


def _install_vllm_prompt_logprob_hook():
    global _VLLM_HOOK_INSTALLED
    if _VLLM_HOOK_INSTALLED:
        return
    import vllm.v1.engine.logprobs as lp_mod
    import vllm.v1.worker.gpu.sample.prompt_logprob as plp_mod

    orig_from_new_request = lp_mod.LogprobsProcessor.from_new_request.__func__
    orig_update_prompt = lp_mod.LogprobsProcessor._update_prompt_logprobs
    orig_update_sample = lp_mod.LogprobsProcessor._update_sample_logprobs
    orig_topk_scores = plp_mod.compute_topk_scores

    def patched_from_new_request(cls, tokenizer, request):
        proc = orig_from_new_request(cls, tokenizer, request)
        # EngineCoreRequest.request_id is a "{parent}-{suffix}" child id; callers only
        # ever see the parent id (RequestOutput.request_id), which is what run() keys on.
        # Kept beside the processor, not on it: vLLM's internal dataclasses are slotted
        # (slots=True since vllm#67297), and a slotted one takes no new attribute or weakref
        _VLLM_PROC_RID[id(proc)] = request.request_id.split("-")[0]
        return proc

    def patched_topk_scores(logits, num_logprobs, *args, **kwargs):
        # Grab the real tensor before vLLM's own (now cheap, width=1) reduction of it.
        # No row is currently "in progress" the first time this fires for a given row (see
        # module docstring: max_num_seqs=1 makes this ordering safe), so plain appending is
        # enough -- nothing else can interleave chunks from a different request in between.
        if _VLLM_RUN_CTX.get("rows"):
            _VLLM_RAW_CHUNKS.append(logits.detach().to(device="cpu", dtype=torch.float32))
        return orig_topk_scores(logits, num_logprobs, *args, **kwargs)

    def patched_update_prompt(self, prompt_logprobs_tensors):
        rid = _VLLM_PROC_RID.get(id(self))
        rows = _VLLM_RUN_CTX.get("rows")
        if rows is not None and rid in rows:
            dense = torch.cat(_VLLM_RAW_CHUNKS, dim=0) if _VLLM_RAW_CHUNKS else \
                torch.zeros((0, _VLLM_RUN_CTX["vocab"]))
            _VLLM_RAW_CHUNKS.clear()
            # update_from_output runs _update_sample_logprobs before this method, so the
            # last-row piece (below) is typically already waiting -- finalize and fire the
            # callback here rather than there.
            if rid in _VLLM_SAMPLE_PARTS:
                _finish_row(rid, dense, _VLLM_SAMPLE_PARTS.pop(rid))
            else:
                _VLLM_PROMPT_PARTS[rid] = dense
        return orig_update_prompt(self, prompt_logprobs_tensors)

    def patched_update_sample(self, logprobs_lists):
        result = orig_update_sample(self, logprobs_lists)
        rid = _VLLM_PROC_RID.get(id(self))
        rows = _VLLM_RUN_CTX.get("rows")
        if rows is not None and rid in rows:
            vocab = _VLLM_RUN_CTX["vocab"]
            last = torch.full((1, vocab), float("-inf"))
            # From the step's own rows, not self.logprobs: vLLM keeps those in its own
            # container (vllm#60542), and the last step's arrays are what it was filled from
            token_ids, logprobs = logprobs_lists[0], logprobs_lists[1]
            for tok_id, lp in zip(token_ids[-1].tolist(), logprobs[-1].tolist()):
                if tok_id < vocab:
                    last[0, tok_id] = lp
            if rid in _VLLM_PROMPT_PARTS:
                _finish_row(rid, _VLLM_PROMPT_PARTS.pop(rid), last)
            else:
                _VLLM_SAMPLE_PARTS[rid] = last
        return result

    def _finish_row(rid, prompt_part, last_row):
        vocab = _VLLM_RUN_CTX["vocab"]
        length = _VLLM_RUN_CTX["length"]
        full = torch.cat([prompt_part, last_row], dim=0)
        if full.shape[0] < length:
            full = torch.cat([full, full.new_full((length - full.shape[0], vocab), float("-inf"))])
        full = full[:length].unsqueeze(0).to(_VLLM_RUN_CTX["device"])
        _VLLM_RUN_CTX["callback"](_VLLM_RUN_CTX["rows"][rid], full)

    lp_mod.LogprobsProcessor.from_new_request = classmethod(patched_from_new_request)
    lp_mod.LogprobsProcessor._update_prompt_logprobs = patched_update_prompt
    lp_mod.LogprobsProcessor._update_sample_logprobs = patched_update_sample
    plp_mod.compute_topk_scores = patched_topk_scores
    _VLLM_HOOK_INSTALLED = True


# State for whichever VllmBackend.run() call is currently in flight. Module-level because
# the patched methods above are bound to vLLM's own class/module, not to any VllmBackend
# instance; only one run() is ever active at a time (qbench runs engines sequentially, and
# within a run, max_num_seqs=1 keeps rows from interleaving), so this is a single slot
# rather than something keyed by backend instance.
_VLLM_PROC_RID: dict = {}         # {id(LogprobsProcessor): req_id}, cleared with the run context
_VLLM_RUN_CTX: dict = {}          # {"rows": {req_id: row_idx}, "vocab", "length", "device", "callback"}
_VLLM_RAW_CHUNKS: list = []       # raw [chunk, vocab] tensors for whichever row is currently scoring
_VLLM_PROMPT_PARTS: dict = {}     # req_id -> this row's assembled [length-1, vocab] tensor, once done
_VLLM_SAMPLE_PARTS: dict = {}     # req_id -> the [1, vocab] last-row piece, whichever hook sees it first


# Suffix -> logical module key, covering the on-disk conventions the engines this project
# actually compares understand: compressed-tensors (AWQ/GPTQ/FP8/NVFP4 via vLLM) and this
# project's own EXL3 plugin. Order doesn't matter (longest match isn't ambiguous here --
# no suffix is a prefix of another), but every one of them must be tried before the bare
# "weight" fallback. Duplicated here as plain strings rather than imported from
# vllm_exl3_plugin.format, so qbench keeps working standalone in exllamav3's own repo.
_CT_SUFFIXES = ("weight_packed", "weight_scale_inv", "weight_scale_2", "weight_scale",
                "weight_zero_point", "weight_shape", "weight_g_idx", "weight_global_scale",
                "input_global_scale", "input_scale", "scale")
_EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1", "su", "sv",
                  # Block-scaled embedding written by vllm-exl3-plugin's
                  # tools/quantize_embedding.py (docs/blockq-format.md there). All three
                  # must be listed: an unrecognized suffix buckets under its own full
                  # name and is dropped, which for this format silently omits the whole
                  # embedding from vram_gb rather than reporting it wrong.
                  "bq_q", "bq_s", "bq_r")
# Classic GPTQ/AWQ (autogptq, autoawq, auto-round, ...), which predate compressed-tensors
# and name nothing the same way: an int-packed `qweight` plus `scales`/`qzeros`/`g_idx`
# sidecars, and no `weight`/`weight_shape` anywhere. Distinct enough from _CT_SUFFIXES
# that the two never collide ("scales" is not "scale", ".g_idx" is not ".weight_g_idx").
_GPTQ_SUFFIXES = ("qweight", "qzeros", "scales", "g_idx")
# SINQ (transformers' SinqConfig / the `sinq` package). `W_q` is int-packed exactly like
# GPTQ/AWQ's `qweight` and shares its numel math, so it feeds the same slot below. The
# sidecars are listed with their full dotted paths deliberately: SINQ quantizes its own
# scales and zeros, and the leaf names of that second-order metadata are the single
# letters `m`, `s` and `x`. Matching those bare would collide with anything in any format
# whose name happens to end that way, so the qualifier is part of the suffix here.
_SINQ_SUFFIXES = ("W_q", "meta.scale2",
                  "meta.scale.m", "meta.scale.s", "meta.scale.x",
                  "meta.zero.m", "meta.zero.s", "meta.zero.x")
_KNOWN_SUFFIXES = (_CT_SUFFIXES + _EXL3_SUFFIXES + _GPTQ_SUFFIXES + _SINQ_SUFFIXES
                   + ("weight",))

#: Bits per stored element, for recovering an int-packed tensor's logical element count.
_ST_DTYPE_BITS = {"I64": 64, "U64": 64, "I32": 32, "U32": 32, "I16": 16, "U16": 16,
                  "I8": 8, "U8": 8, "F64": 64, "F32": 32, "F16": 16, "BF16": 16}


def _safetensors_headers(source: str) -> dict:
    """checkpoint tensor name -> (nbytes, shape, dtype, path, data_start), reading only
    shard headers. data_start is the absolute file offset of the tensor's own bytes, for
    the rare case (compressed-tensors' *.weight_shape) where a tensor's *contents*, not
    just its header shape, are needed -- those are always a couple of int values, cheap to
    seek-and-read directly without touching the (potentially huge) rest of the shard."""
    import json
    import struct
    index_file = os.path.join(source, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            files = set(json.load(f)["weight_map"].values())
    else:
        files = {"model.safetensors"}
    out = {}
    for fn in files:
        path = os.path.join(source, fn)
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            data_start = 8 + hdr_len
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            out[k] = (b - a, v.get("shape", []), v.get("dtype"), path, data_start + a)
    return out


_ST_DTYPES = {"I64": "<q", "I32": "<i", "I16": "<h", "U64": "<Q", "U32": "<I", "U16": "<H"}


def _read_small_int_tensor(path: str, offset: int, nbytes: int, dtype: str) -> list:
    """Read a tiny integer tensor's actual values directly off disk (a targeted seek, not
    a full tensor load) -- used only for compressed-tensors' *.weight_shape sidecars,
    which store the true unpacked [out, in] as 2 int values rather than as their own
    on-disk shape."""
    import struct
    fmt = _ST_DTYPES.get(dtype)
    if fmt is None:
        return []
    n = nbytes // struct.calcsize(fmt)
    with open(path, "rb") as f:
        f.seek(offset)
        return list(struct.unpack(f"<{n}{fmt[-1]}", f.read(nbytes)))


def _read_config(source: str) -> dict:
    import json
    try:
        with open(os.path.join(source, "config.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _tie_word_embeddings(config: dict) -> bool:
    """config.json's tie_word_embeddings, checked under text_config too for multimodal
    wrappers (mirrors TransformersBackend's own text_config-or-config fallback)."""
    text_config = config.get("text_config") or config
    return bool(text_config.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))


def _quant_bits(config: dict) -> int | None:
    """Weight bit width from a GPTQ/AWQ-style quantization_config, which is the only place
    it is recorded -- unlike EXL3 (bit width recoverable from the trellis shape) or
    compressed-tensors (which ships an explicit weight_shape sidecar), an int-packed
    `qweight` cannot be un-packed to a logical element count without knowing it.

    Every format spells the field differently and a miss here is silent (the size axis
    comes back None), so the alias list is the whole content of this function: `bits`
    (GPTQ/auto-round), `w_bit` (AWQ), `weight_bits`, `nbits` (SINQ)."""
    qc = config.get("quantization_config")
    if not isinstance(qc, dict):
        return None
    bits = (
        qc.get("bits") or qc.get("w_bit") or qc.get("weight_bits") or qc.get("nbits")
    )
    return int(bits) if isinstance(bits, (int, float)) and 1 <= bits <= 16 else None


#: On-disk tensors a storage tally is *expected* to leave out, by name. Multimodal
#: towers and speculative-decoding heads are real bytes that no text-only accounting
#: should count; norms, biases and router gates are excluded by rule everywhere.
_EXPECTED_ABSENT = (
    "vision", "visual", "mm_projector", "multi_modal", "audio", "mtp",
)

#: Unquantized structural weights that the shape and suffix rules below miss.
#: Norms and scalars are caught by `len(shape) < 2`, but a depthwise short
#: convolution is stored `[channels, 1, taps]` (or `[2, 2, width]`) -- 3-D, so it
#: falls through to `unexplained` despite being exactly the same kind of thing: a
#: small bf16 tensor no format quantizes and no bpw bucket should claim. On a
#: 30-layer Qwen3.5-35B-A3B that is 30 x 64 KiB = 0.002 GiB, enough to put a
#: warning on a model card and nothing else. Upstream excludes the same tensors
#: from its GGUF walk (see `gguf_storage_info`); this is that rule for the
#: safetensors one.
#:
#: **Matched as bare substrings, deliberately.** These were first written as
#: `".conv1d."`, which across the local collection matched **1 of 17** conv1d
#: families: the spelling varies (`linear_attn.conv1d`, `attention.k_conv1d`,
#: `lconv1d`, and `*_conv.base_kernel` for DFlash), and anchoring on dots caught
#: only the one that had been looked at. Nothing named this way is quantized
#: storage in any checkpoint surveyed, and the check below only runs for modules
#: that were *not* counted, so a quantized module of any name can never reach it.
_UNQUANTIZED_STRUCTURAL = ("conv1d", "base_kernel")


def check_against_disk(info: dict, source: str, counted_keys=None) -> dict:
    """Second opinion on storage accounting, from the one number that is never wrong.

    Every figure in `info` is derived: recognize a suffix, assign it to a module, convert
    to a weight count. Each step can drop something silently and yield a plausible number
    rather than an error -- which has now happened three times (a dead `bpw_head`
    fallback, unaccounted classic GPTQ/AWQ, block-quantized embeddings reporting
    `bpw_embed = 0.0`). The bytes on disk are derived from nothing, so comparing against
    them is the check a human does by hand: go look at the file sizes.

    **Deliberately not a ratio against a threshold.** A share is uncalibratable, because
    the models with the most legitimately-absent bytes (a 50-layer vision tower, an MTP
    head) are exactly the ones where a real gap has the most room to hide underneath the
    slack -- and any threshold loose enough not to fire on them is loose enough to miss a
    dropped embedding. So every on-disk tensor is classified instead: counted, expected to
    be absent, or **unexplained**. Only the last matters, and it should be zero on any
    checkpoint, however much apparatus the model carries.

    `counted_keys` is the set of module keys the caller tallied; a tensor belongs to the
    module its name starts with. Callers that cannot supply it get the byte totals and no
    verdict, which is honest rather than reassuring.
    """
    try:
        if os.path.isdir(source):
            headers = _safetensors_headers(source)
        else:
            info["on_disk_gb"] = os.path.getsize(source) / 1024 ** 3
            return info
    except Exception:
        return info
    on_disk = sum(v[0] for v in headers.values())
    if not on_disk:
        return info
    info["on_disk_gb"] = on_disk / 1024 ** 3

    problems = [f"{b} is 0.0, so that bucket matched no tensor at all"
                for b in ("bpw_layer", "bpw_embed") if info.get(b) == 0.0]

    if counted_keys is not None:
        counted = absent = unexplained = 0
        offenders: dict[str, int] = {}
        for name, (nbytes, shape, *_rest) in headers.items():
            key = name
            for suf in _KNOWN_SUFFIXES:
                if name.endswith("." + suf):
                    key = name[: -(len(suf) + 1)]
                    break
            if key in counted_keys:
                counted += nbytes
            elif (any(k in name for k in _EXPECTED_ABSENT)
                    or any(k in name for k in HF_ROUTER_KEYS)
                    or any(k in name for k in _UNQUANTIZED_STRUCTURAL)
                    or name.endswith(".bias") or len(shape) < 2):
                absent += nbytes
            else:
                unexplained += nbytes
                offenders[key] = offenders.get(key, 0) + nbytes
        info["unexplained_gb"] = unexplained / 1024 ** 3
        info["expected_absent_gb"] = absent / 1024 ** 3
        if unexplained:
            worst = sorted(offenders.items(), key = lambda kv: -kv[1])[:3]
            problems.append(
                f"{unexplained / 1024 ** 3:.3f} GiB of on-disk tensors matched no bucket "
                f"and no exclusion rule (e.g. {', '.join(k for k, _ in worst)})"
            )
    if problems:
        info["accounting_warning"] = "; ".join(problems)
    return info


def safetensors_storage_info(source: str, tied_embed_from_head: bool = False) -> dict:
    """bpw/vram accounting straight off an HF-repo checkpoint's own stored bytes, for any
    vLLM-loadable safetensors model: plain bf16/fp16, compressed-tensors (AWQ/GPTQ/FP8/
    NVFP4), or EXL3 via this project's plugin. Same convention as gguf_storage_info:
    norms/biases excluded, router gates excluded by name, token embeddings tallied
    separately and used as the head's fallback for tied models.

    A tied model's on-disk lm_head tensor, if any, is never counted as separate storage,
    regardless of what the checkpoint physically contains: vLLM ties lm_head to the
    embedding and skips loading every lm_head.* weight outright (see this project's own
    EXL3Config.head_is_quantized), and this project's own EXL3 quantizer is known to write
    a full redundant lm_head anyway for every tied model it quantizes (TODO.md #2) -- bytes
    that are on disk but never make it into VRAM. Trusting the on-disk tensor here would
    silently overcount vram_gb by exactly that redundant head's size.

    A tensor whose suffix isn't recognized is bucketed under its own full name and
    treated as ndim < 2 (i.e. dropped), so an unknown format undercounts rather than
    crashing or silently merging into the wrong bucket -- quietly, which is a real hazard:
    a format whose weights are named in a way none of the suffix tables know reports
    bpw_layer=0.0 and a vram_gb covering only the embedding. Precise for what this project
    actually compares today; extend _CT_SUFFIXES/_EXL3_SUFFIXES/_GPTQ_SUFFIXES for a new
    one, and check bpw_layer is non-zero when first pointing this at an unfamiliar format.
    """
    config = _read_config(source)
    tied = _tie_word_embeddings(config)
    quant_bits = _quant_bits(config)
    headers = _safetensors_headers(source)
    TILE = 16  # EXL3 trellis is tile-granular on both dims (vllm_exl3_plugin/format.py)

    # module_key -> [bits, trellis_shape, plain_weight_shape, weight_shape_payload (the
    #                *values* in a compressed-tensors .weight_shape sidecar), qweight]
    modules: dict = {}
    for name, (nbytes, shape, dtype, path, offset) in headers.items():
        if name.endswith(".bias"):
            continue
        module_key, suffix = name, None
        for suf in _KNOWN_SUFFIXES:
            if name.endswith("." + suf):
                module_key, suffix = name[: -(len(suf) + 1)], suf
                break
        m = modules.setdefault(module_key, [0, None, None, None, None])
        m[0] += nbytes * 8
        if suffix == "trellis":
            m[1] = shape
        elif suffix == "weight":
            m[2] = shape
        elif suffix == "bq_q":
            # Packed 4-bit values, two per byte, so the logical matrix is twice as wide.
            # Recorded as the plain weight shape because that is exactly what it is: the
            # bits of all three tensors are already summed above, and the element count
            # is the dense embedding's.
            m[2] = [shape[0], shape[1] * 2]
        elif suffix == "weight_shape":
            # Not the tensor's own on-disk shape (that's just "[2]") -- its *contents* are
            # the true unpacked [out, in] compressed-tensors reports for a packed weight.
            m[3] = _read_small_int_tensor(path, offset, nbytes, dtype)
        elif suffix in ("qweight", "W_q"):
            # SINQ's W_q is the same thing under another name: logical weights bit-packed
            # into a wider int, recovered by the packing factor rather than by shape.
            m[4] = (shape, dtype)

    sum_bits = sum_numel = head_bits = head_numel = embed_bits = embed_numel = 0
    head_is_fallback = True
    counted_keys: set = set()
    for module_key, (bits, trellis_shape, weight_shape, packed_shape, qweight) in modules.items():
        if any(k in module_key for k in HF_ROUTER_KEYS):
            continue
        is_embed = module_key.endswith("embed_tokens") or module_key.endswith(".wte")
        is_head = module_key.endswith("lm_head") or module_key.split(".")[-1] == "output"
        if is_head and tied and not tied_embed_from_head:
            # Never separately allocated (falls back to the embed bucket below), but the
            # bytes are really on disk, so mark them explained rather than unexplained.
            counted_keys.add(module_key)
            continue
        if is_embed and tied_embed_from_head:
            # vllm-exl3-plugin serves the embedding out of the quantized lm_head
            # for tied models, so the dense embed_tokens is never read off disk.
            # Counting it here would report storage that never reaches VRAM --
            # the exact saving this path exists to produce.
            counted_keys.add(module_key)
            continue

        if trellis_shape is not None:
            numel = trellis_shape[0] * TILE * trellis_shape[1] * TILE
        elif packed_shape:
            numel = 1
            for d in packed_shape:
                numel *= d
        elif qweight is not None and quant_bits:
            # GPTQ/AWQ: `qweight` holds in_features * out_features weights bit-packed into
            # a wider int, and the two formats disagree on which axis they pack along
            # (GPTQ [in/8, out], AWQ [in, out/8] at 4 bits). Total stored elements times
            # the packing factor is the same either way, so this needs no per-format
            # branch -- only the bit width, which is why quant_bits gates it.
            qshape, qdtype = qweight
            per_element = _ST_DTYPE_BITS.get(qdtype, 0) // quant_bits
            numel = 1
            for d in qshape:
                numel *= d
            numel *= per_element
        elif weight_shape is not None and len(weight_shape) >= 2:
            numel = 1
            for d in weight_shape:
                numel *= d
        else:
            numel = 0  # norm, bias-only, or something this function doesn't recognize

        if not numel:
            continue
        counted_keys.add(module_key)
        if is_embed:
            embed_bits += bits
            embed_numel += numel
            if head_is_fallback:
                head_bits, head_numel = bits, numel
        elif is_head:
            head_bits, head_numel = bits, numel
            head_is_fallback = False
        else:
            sum_bits += bits
            sum_numel += numel

    if tied_embed_from_head:
        # One tensor does both jobs: counted once in vram_gb (as the head), and
        # reported as the bitrate of both, since it is literally the embedding.
        embed_bits, embed_numel = head_bits, head_numel
        head_is_fallback = True
    return check_against_disk({
        "bpw_layer": sum_bits / max(sum_numel, 1),
        "bpw_head": head_bits / max(head_numel, 1),
        "bpw_embed": embed_bits / max(embed_numel, 1),
        "vram_gb": (sum_bits + head_bits + (0 if head_is_fallback else embed_bits)) / 8 / 1024 ** 3,
    }, source, counted_keys)


class VllmBackend:
    """vLLM engine, via the offline LLM API. Exists mainly to compare this project's own
    EXL3 vLLM plugin -- and other vLLM-servable quant formats (AWQ, GPTQ, FP8, ...) -- to
    exllamav3 native and the transformers reference under one methodology, on the actual
    served code path rather than a proxy for it.

    options: anything accepted by vllm.LLM (quantization, gpu_memory_utilization,
    enforce_eager, tensor_parallel_size, dtype, ...) is passed straight through, including
    max_num_seqs if a project genuinely wants concurrency back at the cost of the memory
    behavior described in the module docstring above -- default is 1 (rows scored strictly
    one at a time), which is what makes the prompt-logprobs capture correct and cheap.

    Noise injection (the self-noise-floor pass) is not implemented: unlike
    TransformersBackend's forward-hook approach, vLLM's decoder layers aren't at a
    predictable, engine-version-stable location. Don't put a vllm-engine model in the
    'reference' group with noise_floor left at its default (true), or set
    `noise_floor: false` in the project.
    """

    def __init__(self, source: str, max_len: int, device: torch.device, options: dict):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # Usage reporting runs on a background thread that calls py-cpuinfo, which throws
        # JSONDecodeError on some hosts and prints a full traceback before every single
        # run. Nothing depends on it and a benchmark harness should not be phoning home.
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        # NVIDIA's CUTLASS DSL runs argparse.parse_known_args() over the *host's* sys.argv at
        # every CuTe kernel compile, for its one option `-diagnostic` (choices all/fail/...).
        # argparse abbreviates, so qbench's own `-d 0` reads as `-diagnostic 0`, an invalid
        # choice, and argparse sys.exit()s from inside the compile -- in a spawned worker
        # (which inherits this argv) or in this process mid-run, printing qbench.py's usage.
        # Mistral-Small-4's bf16 router-GEMM warmup hit it (2026-12-15). qbench's own arguments
        # were parsed at startup and are never read again, so they go for the process lifetime
        sys.argv[1:] = []
        _install_vllm_prompt_logprob_hook()

        self.device = device

        from vllm import LLM
        from vllm.lora.request import LoRARequest

        # Read every key through _Options, so open_backend does not report the whole pass-through
        # set as "ignored options" (a dict() copy bypasses its tracking)
        llm_kwargs = {k: options[k] for k in options}
        # The logits are captured by a hook on the model runner, which runs in this process
        # only when vLLM does (one GPU, VLLM_ENABLE_V1_MULTIPROCESSING=0). Under TP/PP the
        # runner is in worker processes, nothing is captured, and every row scores as a
        # uniform distribution (Mistral-Small-4 at TP=2: ppl 131436 = its vocab, 2026-12-15)
        parallel = {k: llm_kwargs.get(k, 1) for k in ("tensor_parallel_size", "pipeline_parallel_size")}
        if any(int(v) > 1 for v in parallel.values()):
            raise ValueError(f"vllm engine: {parallel} -- the logit capture hook only sees a single-GPU, "
                             f"in-process model runner; score at tensor_parallel_size 1 (CPU expert "
                             f"offload fits a larger model on one card)")
        # Environment variables applied only while this engine is built. vLLM and
        # its plugins read a lot of behavior out of the environment at construction
        # time, and a project comparing two settings of one of those needs them to
        # differ per model entry rather than per process -- otherwise the two runs
        # cannot share a reference pass, which is the whole point of running them
        # in one project. Restored afterwards so entries stay independent.
        self.req_kwargs = {}
        lora = llm_kwargs.pop("lora", None)
        if lora:
            self.req_kwargs |= { "lora_request": LoRARequest("lora", 1, lora) }
        env = llm_kwargs.pop("env", None) or {}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update({k: str(v) for k, v in env.items()})

        # vllm-exl3-plugin serves a tied model's embedding out of the quantized
        # lm_head, leaving the dense embed_tokens on disk. Storage accounting is
        # read off the checkpoint, which cannot see that, so it has to be told --
        # otherwise vram_gb reports bytes that never reach the GPU, understating
        # exactly the saving being measured.
        config = _read_config(source)
        tied_embed = (
            _tie_word_embeddings(config)
            and (config.get("quantization_config") or {}).get("quant_method") == "exl3"
            and str(env.get("EXL3_DENSE_EMBED", env.get("VLLM_EXL3_DENSE_EMBED", "0"))) != "1"
            and any(k.startswith("lm_head.") for k in _safetensors_headers(source))
        )
        self.info = safetensors_storage_info(source, tied_embed_from_head=tied_embed)

        if "gpu_memory_utilization" not in llm_kwargs:
            # Not a constant, because `close()` cannot fully reclaim. vLLM sizes its pool
            # as a fraction of *total* memory but must find that much *free*, so memory a
            # previous model left behind turns into an unachievable request rather than a
            # smaller pool -- the failure is an OOM on the second vllm arm, or a
            # nondeterministic one later. Measured on 0.28.1: ~160-230 MiB unreclaimed per
            # load/close cycle and growing, on top of vLLM's own teardown.
            #
            # Headroom is derived from what actually has to fit outside vLLM's pool rather
            # than guessed as a fraction. The reference logits are held on device while
            # scoring -- [max_len, vocab] in fp32, 1.16 GiB at 2048 x 151936 -- and that
            # size is *independent of the model*, which is why a fixed fraction that left
            # plenty on a 0.6B model left nothing on an 8B one and OOMed every vllm arm.
            # vLLM also overshoots its own target by ~1.8 GiB of non-torch memory (CUDA
            # context, kernels) that gpu_memory_utilization does not bound, measured on
            # 0.28.1. So reserve the logits with room for a working copy, plus that.
            free, total = torch.cuda.mem_get_info(device)
            cfg_v = _read_config(source)
            cfg_v = cfg_v.get("text_config") or cfg_v
            vocab = cfg_v.get("vocab_size") or 262144
            reserve = 1.5 * max_len * vocab * 4
            util = max(0.30, min(0.85, (free - reserve) / total))
            print(f" -- vllm: gpu_memory_utilization {util:.2f} "
                  f"({free / 1024 ** 3:.1f} of {total / 1024 ** 3:.1f} GiB free, logit reserve {reserve / 1024 ** 3:.1f} GiB for max_len={max_len} vocab={vocab})")
            llm_kwargs["gpu_memory_utilization"] = util
        llm_kwargs.setdefault("enforce_eager", True)
        llm_kwargs.setdefault("max_num_seqs", 1)
        try:
            self.llm = LLM(
                model=source,
                max_model_len=max_len,
                logprobs_mode="raw_logits",
                max_logprobs=-1,
                disable_log_stats=True,
                **llm_kwargs,
            )
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.vocab_size = self.llm.llm_engine.model_config.get_vocab_size()

    def run(self, ids: torch.Tensor, callback, noise_eps: float = None, ranges: list = None):
        assert not noise_eps, "Noise injection not supported for the vllm engine"
        from vllm import SamplingParams

        rows = ids.shape[0]
        length = ids.shape[1]
        pb = ProgressBar("Evaluating", rows)
        done = {"n": 0}

        def wrapped_callback(r, logits):
            callback(r, logits)
            done["n"] += 1
            pb.update(done["n"])

        # Row index keyed by request_id ("0".."rows-1" in submission order -- vLLM's
        # offline API assigns ids that way for a single generate() call), so the hooks
        # above can fire wrapped_callback the moment each row finishes, rather than this
        # function collecting every row's full-vocab tensor before any of them run.
        _VLLM_RUN_CTX.update(rows={str(r): r for r in range(rows)}, vocab=self.vocab_size,
                              length=length, device=self.device, callback=wrapped_callback)
        _VLLM_PROMPT_PARTS.clear()
        _VLLM_SAMPLE_PARTS.clear()

        # prompt_logprobs=1, not -1: the module docstring above explains why asking for the
        # full vocabulary here would be actively harmful rather than just slow. logprobs=-1
        # (the *sample* side, one row at a time regardless) is the one that stays at -1.
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=-1, prompt_logprobs=1,
                             detokenize=False)
        try:
            with pb:
                self.llm.generate(prompts=[ids[r].tolist() for r in range(rows)],
                                   sampling_params=sp, use_tqdm=False, **self.req_kwargs)
        finally:
            _VLLM_RUN_CTX.clear()
            _VLLM_PROC_RID.clear()
            _VLLM_PROMPT_PARTS.clear()
            _VLLM_SAMPLE_PARTS.clear()

        assert done["n"] == rows, (
            f"vllm engine: only {done['n']}/{rows} rows produced logits -- a row generated "
            "0 tokens (EOS on its first position?) or the sample-logprobs hook didn't fire"
        )

    def close(self):
        """Release the GPU for the next model in the project.

        `del self.llm` alone frees almost nothing (measured: 8162 -> 8102 MiB, i.e. the
        entire KV cache reservation stays resident), because vLLM keeps the engine's
        worker alive behind module-level distributed/parallel state that a dropped
        reference does not touch. A project with more than one vllm-engine model would
        then fail on the *second* one -- either outright ("Free memory on device ... is
        less than desired GPU memory utilization") or, when it just barely fits, as a
        nondeterministic OOM later on depending on fragmentation.

        This is the same teardown sequence vLLM's own test suite uses between models
        (tests/conftest.py: `del self.model; cleanup_dist_env_and_memory()`), which is the
        supported way to run several engines back to back in one process.
        """
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        # Stops the worker itself; without it the model and KV cache stay referenced by
        # the still-running engine core regardless of what the caller drops.
        try:
            self.llm.llm_engine.engine_core.shutdown()
        except Exception as e:
            print(f" !! vllm engine: engine_core.shutdown() failed ({e}); "
                  f"continuing with distributed cleanup")
        del self.llm
        cleanup_dist_env_and_memory()
        free_mem()


ENGINES = {
    "exllamav3": Exl3Backend,
    "transformers": TransformersBackend,
    "llamacpp": LlamaCppBackend,
    "vllm": VllmBackend,
}


def ensure_weights(source: str):
    """A hub snapshot resolved for its configs only (allow_patterns, so a fully cached series
    downloads no weights) gets its weights here, the first time a model actually has to run"""
    from .data import source_identity
    ident = source_identity(source)
    if "hf" in ident and ident["file"] is None and os.path.isdir(source) \
            and not any(f.endswith((".safetensors", ".bin")) for f in os.listdir(source)):
        import huggingface_hub
        print(f" -- Fetching weights: {ident['hf']}@{ident['commit'][:12]}")
        huggingface_hub.snapshot_download(repo_id = ident["hf"], revision = ident["commit"])


def open_backend(mspec: dict, max_len: int, device: torch.device):
    engine = mspec["engine"]
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine: {engine} (available: {', '.join(ENGINES)})")
    ensure_weights(mspec["source"])
    print(f" -- Loading ({engine}): {mspec['source']}")
    options = _Options(mspec.get("options", {}) or {})
    backend = ENGINES[engine](mspec["source"], max_len, device, options)
    # Echo the settings in force (defaults included) so a project can be checked against what
    # the backend actually applied, and flag options no code path read
    for k, v in getattr(backend, "settings", {}).items():
        print(f"      {k}: {v}")
    if options.unused():
        print(f"      ignored options (not used by the {engine} engine): {', '.join(options.unused())}")
    return backend
