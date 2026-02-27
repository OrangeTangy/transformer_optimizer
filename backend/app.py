from fastapi import FastAPI
from pydantic import BaseModel
from metrics import Config, estimate

app = FastAPI()

class Payload(BaseModel):
    layers: int = 24
    heads: int = 16
    d_model: int = 1024
    ffn_mult: float = 4.0
    seq_len: int = 2048
    batch: int = 1
    precision_bits: int = 16
    kv_cache: bool = True
    kv_precision_bits: int = 16
    peak_tflops: float = 200.0
    bandwidth_gbps: float = 900.0
    weight_reuse: float = 0.1
    vocab: int = 0
    include_embeddings: bool = False

@app.post("/estimate")
def post_estimate(p: Payload):
    cfg = Config(**p.model_dump())
    return estimate(cfg)