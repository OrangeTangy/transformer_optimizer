from dataclasses import dataclass

@dataclass
class Config:
    layers: int
    heads: int
    d_model: int
    ffn_mult: float
    seq_len: int
    batch: int
    precision_bits: int
    kv_cache: bool
    peak_tflops: float
    bandwidth_gbps: float
    weight_reuse: float
    vocab: int = 0
    include_embeddings: bool = False
    kv_precision_bits: int = 16

def _bytes_per_elem(bits: int) -> float:
    return bits / 8.0

def estimate(cfg: Config) -> dict:
    L = cfg.layers
    H = cfg.heads
    d = cfg.d_model
    S = cfg.seq_len
    B = cfg.batch
    d_head = d / H
    d_ff = int(cfg.ffn_mult * d)

    params_layer = 4 * d * d + 2 * d * d_ff
    params_total = L * params_layer

    embed_params = 0
    if cfg.include_embeddings and cfg.vocab > 0:
        embed_params = cfg.vocab * d
        # tie output head to embedding if you want, else add another vocab*d
        params_total += embed_params

    weights_bytes = params_total * _bytes_per_elem(cfg.precision_bits)

    act_bytes = B * S * d * _bytes_per_elem(16)

    kv_bytes = 0.0
    if cfg.kv_cache:
        kv_bytes = L * B * S * d * 2 * _bytes_per_elem(cfg.kv_precision_bits)

    flops_layer_full = (
        4 * B * S * d * d
        + 2 * B * H * S * S * d_head
        + 2 * B * S * d * d_ff
    )
    flops_full = L * flops_layer_full

    flops_layer_token = (
        4 * B * 1 * d * d
        + 2 * B * H * S * d_head
        + 2 * B * 1 * d * d_ff
    )
    flops_token = L * flops_layer_token

    peak = cfg.peak_tflops * 1e12
    bw = cfg.bandwidth_gbps * 1e9

    bytes_moved_token = weights_bytes * cfg.weight_reuse + (B * d * _bytes_per_elem(16))
    if cfg.kv_cache:
        bytes_moved_token += (L * B * d * 2 * _bytes_per_elem(cfg.kv_precision_bits))

    t_compute_token = flops_token / peak if peak > 0 else 0.0
    t_mem_token = bytes_moved_token / bw if bw > 0 else 0.0
    latency_token = max(t_compute_token, t_mem_token)
    tps = (1.0 / latency_token) if latency_token > 0 else 0.0

    bottleneck = "compute_bound" if t_compute_token > t_mem_token else "memory_bound"

    return {
        "params_total": int(params_total),
        "weights_bytes": float(weights_bytes),
        "activation_bytes": float(act_bytes),
        "kv_cache_bytes": float(kv_bytes),
        "flops_full_forward": float(flops_full),
        "flops_per_token": float(flops_token),
        "latency_per_token_s": float(latency_token),
        "throughput_tokens_per_s": float(tps),
        "bottleneck": bottleneck,
    }