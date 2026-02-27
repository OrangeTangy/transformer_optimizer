"use client";

import React, { useMemo, useState } from "react";
import {
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

type Bottleneck = "compute" | "memory";

type Config = {
  layers: number;
  heads: number;
  dModel: number;
  ffnMult: number;
  batch: number;
  seqLen: number;

  precisionBits: number;
  kvCache: boolean;
  kvPrecisionBits: number;

  peakTflops: number;
  bandwidthGbps: number;
  weightReuse: number;

  includeEmbeddings: boolean;
  vocab: number;
};

type Estimate = {
  paramsTotal: number;
  weightsBytes: number;
  actBytes: number;
  kvBytes: number;
  flopsFull: number;
  flopsPerToken: number;
  tCompute: number;
  tMem: number;
  latency: number;
  bottleneck: Bottleneck;
};

function bytesPerElem(bits: number): number {
  return bits / 8.0;
}

function estimate(cfg: Config): Estimate {
  const L = cfg.layers;
  const H = cfg.heads;
  const d = cfg.dModel;
  const S = cfg.seqLen;
  const B = cfg.batch;

  const dHead = d / H;
  const dFf = Math.round(cfg.ffnMult * d);

  const paramsLayer = 4 * d * d + 2 * d * dFf;
  let paramsTotal = L * paramsLayer;

  if (cfg.includeEmbeddings && cfg.vocab > 0) {
    paramsTotal += cfg.vocab * d;
  }

  const weightsBytes = paramsTotal * bytesPerElem(cfg.precisionBits);
  const actBytes = B * S * d * bytesPerElem(16);

  let kvBytes = 0;
  if (cfg.kvCache) {
    kvBytes = L * B * S * d * 2 * bytesPerElem(cfg.kvPrecisionBits);
  }

  const flopsLayerFull =
    4 * B * S * d * d +
    2 * B * H * S * S * dHead +
    2 * B * S * d * dFf;

  const flopsFull = L * flopsLayerFull;

  const flopsLayerToken =
    4 * B * 1 * d * d + 2 * B * H * S * dHead + 2 * B * 1 * d * dFf;

  const flopsPerToken = L * flopsLayerToken;

  const peak = cfg.peakTflops * 1e12;
  const bw = cfg.bandwidthGbps * 1e9;

  let bytesMovedToken = weightsBytes * cfg.weightReuse + B * d * bytesPerElem(16);

  if (cfg.kvCache) {
    bytesMovedToken += L * B * d * 2 * bytesPerElem(cfg.kvPrecisionBits);
  }

  const tCompute = peak > 0 ? flopsPerToken / peak : 0;
  const tMem = bw > 0 ? bytesMovedToken / bw : 0;
  const latency = Math.max(tCompute, tMem);

  return {
    paramsTotal,
    weightsBytes,
    actBytes,
    kvBytes,
    flopsFull,
    flopsPerToken,
    tCompute,
    tMem,
    latency,
    bottleneck: tCompute > tMem ? "compute" : "memory",
  };
}

function formatBytes(n: number): string {
  if (!Number.isFinite(n)) return "-";
  const abs = Math.abs(n);
  if (abs >= 1e12) return (n / 1e12).toFixed(2) + " TB";
  if (abs >= 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (abs >= 1e6) return (n / 1e6).toFixed(2) + " MB";
  if (abs >= 1e3) return (n / 1e3).toFixed(2) + " KB";
  return Math.round(n) + " B";
}

function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return "-";
  const abs = Math.abs(n);
  if (abs >= 1e12) return (n / 1e12).toFixed(2) + " T";
  if (abs >= 1e9) return (n / 1e9).toFixed(2) + " B";
  if (abs >= 1e6) return (n / 1e6).toFixed(2) + " M";
  if (abs >= 1e3) return (n / 1e3).toFixed(2) + " K";
  return n.toFixed(2);
}

function Slider(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  const { label, value, min, max, step, onChange } = props;
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <div style={{ fontWeight: 600 }}>{label}</div>
        <div style={{ fontFamily: "monospace" }}>{value}</div>
      </div>
      <input
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(Number(e.target.value))}
        style={{ width: "100%" }}
      />
    </div>
  );
}

function Toggle(props: {
  label: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  const { label, checked, onChange } = props;
  return (
    <label style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 12 }}>
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span style={{ fontWeight: 600 }}>{label}</span>
    </label>
  );
}

function Card(props: { title: string; children: React.ReactNode }) {
  return (
    <div
      style={{
        border: "1px solid #e6e6e6",
        borderRadius: 14,
        padding: 14,
        background: "white",
        boxShadow: "0 6px 20px rgba(0,0,0,0.04)",
      }}
    >
      <div style={{ fontWeight: 700, marginBottom: 8 }}>{props.title}</div>
      {props.children}
    </div>
  );
}

type CurvePoint = {
  seqLen: number;
  latencyMs: number;
  computeMs: number;
  memMs: number;
  kvGB: number;
  attnFullRel: number;
  attnTokenRel: number;
};

export default function Page() {
  const [layers, setLayers] = useState(24);
  const [heads, setHeads] = useState(16);
  const [dModel, setDModel] = useState(1024);
  const [ffnMult, setFfnMult] = useState(4);
  const [batch, setBatch] = useState(1);
  const [seqLen, setSeqLen] = useState(2048);

  const [precisionBits, setPrecisionBits] = useState(16);
  const [kvCache, setKvCache] = useState(true);
  const [kvPrecisionBits, setKvPrecisionBits] = useState(16);

  const [peakTflops, setPeakTflops] = useState(200);
  const [bandwidthGbps, setBandwidthGbps] = useState(900);
  const [weightReuse, setWeightReuse] = useState(0.1);

  const [includeEmbeddings, setIncludeEmbeddings] = useState(false);
  const [vocab, setVocab] = useState(0);

  const cfg: Config = useMemo(
    () => ({
      layers,
      heads,
      dModel,
      ffnMult,
      batch,
      seqLen,
      precisionBits,
      kvCache,
      kvPrecisionBits,
      peakTflops,
      bandwidthGbps,
      weightReuse,
      includeEmbeddings,
      vocab,
    }),
    [
      layers,
      heads,
      dModel,
      ffnMult,
      batch,
      seqLen,
      precisionBits,
      kvCache,
      kvPrecisionBits,
      peakTflops,
      bandwidthGbps,
      weightReuse,
      includeEmbeddings,
      vocab,
    ]
  );

  const snapshot = useMemo(() => estimate(cfg), [cfg]);

  const curve: CurvePoint[] = useMemo(() => {
    const baseSeqs = [64, 128, 256, 512, 1024, 2048, 4096, 8192];
    const unique = Array.from(new Set([...baseSeqs, seqLen])).sort((a, b) => a - b);

    return unique.map((S) => {
      const out = estimate({ ...cfg, seqLen: S });

      const attnFull =
        cfg.layers * (2 * cfg.batch * cfg.heads * S * S * (cfg.dModel / cfg.heads));
      const attnToken =
        cfg.layers * (2 * cfg.batch * cfg.heads * S * (cfg.dModel / cfg.heads));

      return {
        seqLen: S,
        latencyMs: out.latency * 1000,
        computeMs: out.tCompute * 1000,
        memMs: out.tMem * 1000,
        kvGB: out.kvBytes / 1e9,
        attnFullRel: attnFull,
        attnTokenRel: attnToken,
      };
    });
  }, [cfg, seqLen]);

  return (
    <div style={{ padding: 22, fontFamily: "system-ui, Arial", background: "#fafafa" }}>
      <div style={{ maxWidth: 1200, margin: "0 auto" }}>
        <h1 style={{ marginBottom: 6 }}>Transformer Scaling Explainer</h1>
        <div style={{ color: "#444", marginBottom: 18 }}>
          Move the sliders and watch how latency, attention cost, and KV cache memory scale with
          sequence length.
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "360px 1fr", gap: 18 }}>
          <div>
            <Card title="Controls">
              <div style={{ fontSize: 13, color: "#555", marginBottom: 12 }}>Model</div>

              <Slider label="Layers" value={layers} min={2} max={96} step={1} onChange={setLayers} />
              <Slider label="Heads" value={heads} min={1} max={64} step={1} onChange={setHeads} />
              <Slider label="d model" value={dModel} min={128} max={4096} step={64} onChange={setDModel} />
              <Slider label="FFN mult" value={ffnMult} min={2} max={8} step={0.5} onChange={setFfnMult} />
              <Slider label="Batch" value={batch} min={1} max={32} step={1} onChange={setBatch} />
              <Slider
                label="Sequence length"
                value={seqLen}
                min={64}
                max={8192}
                step={64}
                onChange={setSeqLen}
              />

              <div style={{ height: 10 }} />

              <div style={{ fontSize: 13, color: "#555", marginBottom: 12 }}>
                Precision and KV cache
              </div>

              <Slider
                label="Weight precision bits"
                value={precisionBits}
                min={4}
                max={16}
                step={4}
                onChange={setPrecisionBits}
              />

              <Toggle label="KV cache enabled" checked={kvCache} onChange={setKvCache} />

              <Slider
                label="KV precision bits"
                value={kvPrecisionBits}
                min={8}
                max={16}
                step={8}
                onChange={setKvPrecisionBits}
              />

              <div style={{ height: 10 }} />

              <div style={{ fontSize: 13, color: "#555", marginBottom: 12 }}>Hardware</div>

              <Slider
                label="Peak TFLOPs"
                value={peakTflops}
                min={10}
                max={2000}
                step={10}
                onChange={setPeakTflops}
              />

              <Slider
                label="Bandwidth GB per s"
                value={bandwidthGbps}
                min={50}
                max={5000}
                step={50}
                onChange={setBandwidthGbps}
              />

              <Slider
                label="Weight reuse factor"
                value={weightReuse}
                min={0.01}
                max={1.0}
                step={0.01}
                onChange={setWeightReuse}
              />

              <div style={{ height: 10 }} />

              <div style={{ fontSize: 13, color: "#555", marginBottom: 12 }}>Optional</div>

              <Toggle
                label="Include embeddings"
                checked={includeEmbeddings}
                onChange={setIncludeEmbeddings}
              />

              <Slider
                label="Vocab size"
                value={vocab}
                min={0}
                max={200000}
                step={1000}
                onChange={setVocab}
              />
            </Card>

            <div style={{ height: 14 }} />

            <Card title="Snapshot at current sequence length">
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>Params</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {formatNumber(snapshot.paramsTotal)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>Weights</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {formatBytes(snapshot.weightsBytes)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>KV cache</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {formatBytes(snapshot.kvBytes)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>FLOPs per token</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {formatNumber(snapshot.flopsPerToken)}
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>Latency per token</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {(snapshot.latency * 1000).toFixed(3)} ms
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 12, color: "#666" }}>Bottleneck</div>
                  <div style={{ fontFamily: "monospace", fontSize: 16 }}>
                    {snapshot.bottleneck}
                  </div>
                </div>
              </div>

              <div style={{ marginTop: 10, fontSize: 13, color: "#444" }}>
                If memory dominates, quantization and caching help. If compute dominates, you need
                more math throughput or a smaller model.
              </div>
            </Card>
          </div>

          <div style={{ display: "grid", gap: 18 }}>
            <Card title="Latency per token vs sequence length">
              <div style={{ height: 320 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curve}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="seqLen" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="latencyMs" name="Latency ms" dot={false} strokeWidth={2} />
                    <Line type="monotone" dataKey="computeMs" name="Compute ms" dot={false} strokeWidth={1} />
                    <Line type="monotone" dataKey="memMs" name="Memory ms" dot={false} strokeWidth={1} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={{ fontSize: 13, color: "#444", marginTop: 8 }}>
                Latency follows the slower of compute and memory.
              </div>
            </Card>

            <Card title="Attention scaling intuition">
              <div style={{ height: 320 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curve}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="seqLen" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="attnFullRel" name="Full attention grows with S squared" dot={false} strokeWidth={2} />
                    <Line type="monotone" dataKey="attnTokenRel" name="Per token with KV cache grows with S" dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={{ fontSize: 13, color: "#444", marginTop: 8 }}>
                Long context makes full attention expensive. KV cache makes decode much gentler.
              </div>
            </Card>

            <Card title="KV cache memory vs sequence length">
              <div style={{ height: 320 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curve}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="seqLen" />
                    <YAxis />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="kvGB" name="KV cache GB" dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div style={{ fontSize: 13, color: "#444", marginTop: 8 }}>
                KV cache grows linearly with sequence length, layers, batch, and d model.
              </div>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
}