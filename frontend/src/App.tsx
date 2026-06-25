import React, { useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, BarChart, Bar, Cell } from 'recharts';

const API = 'http://localhost:8001';

const driftColor = (s: string) => s === 'drift' ? '#ef4444' : s === 'warning' ? '#f59e0b' : '#22c55e';

const decisionConfig: Record<string, { color: string; bg: string; icon: string; label: string }> = {
  approved: { color: '#22c55e', bg: '#22c55e15', icon: '✓', label: 'Looks safe' },
  review: { color: '#f59e0b', bg: '#f59e0b15', icon: '!', label: 'Needs a second look' },
  blocked: { color: '#ef4444', bg: '#ef444415', icon: '✕', label: 'Flagged as fraud' },
};

const merchants = ['grocery', 'restaurant', 'gas', 'retail', 'online', 'travel', 'luxury'];

const presets = [
  { label: 'Normal coffee run', user_id: 'user_1', amount: '6.50', merchant_category: 'restaurant', device_id: 'device_1', latitude: '33.74', longitude: '-84.38' },
  { label: 'Big online purchase', user_id: 'user_2', amount: '180', merchant_category: 'online', device_id: 'device_1', latitude: '33.74', longitude: '-84.38' },
  { label: 'Suspicious: luxury + new device', user_id: 'user_3', amount: '4200', merchant_category: 'luxury', device_id: 'device_unknown_99', latitude: '48.85', longitude: '2.35' },
];

interface Stats { model: { predictions: number; version: string }; online_store: { reads: number; writes: number; total_keys: number }; offline_store: { writes: number } }
interface DriftReport { drift_detected: boolean; drifted_features: string[]; per_feature: Record<string, { psi: number; status: string }> }
interface Prediction { decision: string; fraud_probability: number; transaction_id: string; latency_ms: number }

export default function App() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [throughput, setThroughput] = useState<{ t: string; val: number }[]>([]);
  const [form, setForm] = useState(presets[0]);
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [connected, setConnected] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const fetchStats = useCallback(async () => {
    try {
      const [sr, dr] = await Promise.all([axios.get(`${API}/stats`), axios.get(`${API}/drift`)]);
      setStats(sr.data); setDrift(dr.data); setConnected(true);
      setThroughput(prev => [...prev, { t: new Date().toLocaleTimeString(), val: sr.data.model.predictions }].slice(-20));
    } catch { setConnected(false); }
  }, []);

  useEffect(() => { fetchStats(); const id = setInterval(fetchStats, 4000); return () => clearInterval(id); }, [fetchStats]);

  const predict = async (overrideForm?: typeof form) => {
    const f = overrideForm || form;
    setLoading(true);
    setResult(null);
    try {
      const res = await axios.post(`${API}/predict`, { ...f, amount: parseFloat(f.amount), latitude: parseFloat(f.latitude), longitude: parseFloat(f.longitude) });
      setResult(res.data);
    } catch (e: any) { alert(e.response?.data?.detail || 'API error — make sure the backend is running'); }
    setLoading(false);
  };

  const applyPreset = (p: typeof presets[0]) => {
    setForm(p);
    predict(p);
  };

  const driftEntries = drift ? Object.entries(drift.per_feature) : [];
  const barData = driftEntries.map(([k, v]) => ({ name: k.replace(/_/g, ' '), psi: v.psi, status: v.status })).sort((a, b) => b.psi - a.psi);

  const cfg = result ? decisionConfig[result.decision] : null;

  return (
    <div style={{ minHeight: '100vh', background: '#fafafa', fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif', color: '#18181b' }}>
      <style>{`
        * { box-sizing: border-box; }
        input:focus { outline: none; border-color: #18181b !important; }
        button:hover { opacity: 0.85; }
        .preset-btn:hover { border-color: #18181b !important; background: #f4f4f5 !important; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
      `}</style>

      <div style={{ borderBottom: '1px solid #e4e4e7', padding: '20px 32px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <div style={{ fontSize: 18, fontWeight: 700 }}>Fraud Detection Demo</div>
          <div style={{ fontSize: 13, color: '#71717a', marginTop: 2 }}>Type a transaction below and see how it gets scored, instantly</div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, color: connected ? '#16a34a' : '#dc2626' }}>
          <span style={{ width: 7, height: 7, borderRadius: '50%', background: connected ? '#16a34a' : '#dc2626' }} />
          {connected ? 'System online' : 'Backend not connected'}
        </div>
      </div>

      <div style={{ maxWidth: 760, margin: '0 auto', padding: '40px 24px' }}>

        <div style={{ marginBottom: 28 }}>
          <div style={{ fontSize: 13, fontWeight: 600, color: '#52525b', marginBottom: 10 }}>Try an example</div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            {presets.map(p => (
              <button
                key={p.label}
                className="preset-btn"
                onClick={() => applyPreset(p)}
                style={{ background: '#fff', border: '1px solid #e4e4e7', borderRadius: 8, padding: '8px 14px', fontSize: 13, cursor: 'pointer', color: '#27272a' }}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div style={{ background: '#fff', border: '1px solid #e4e4e7', borderRadius: 14, padding: 24, marginBottom: 20 }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, marginBottom: 16 }}>
            <Field label="Amount ($)">
              <input type="number" value={form.amount} onChange={e => setForm(p => ({ ...p, amount: e.target.value }))} style={inputStyle} />
            </Field>
            <Field label="Merchant type">
              <select value={form.merchant_category} onChange={e => setForm(p => ({ ...p, merchant_category: e.target.value }))} style={inputStyle}>
                {merchants.map(m => <option key={m} value={m}>{m}</option>)}
              </select>
            </Field>
            <Field label="Customer ID">
              <input value={form.user_id} onChange={e => setForm(p => ({ ...p, user_id: e.target.value }))} style={inputStyle} />
            </Field>
            <Field label="Device">
              <input value={form.device_id} onChange={e => setForm(p => ({ ...p, device_id: e.target.value }))} style={inputStyle} />
            </Field>
          </div>
          <button
            onClick={() => predict()}
            disabled={loading}
            style={{ width: '100%', background: '#18181b', color: '#fff', border: 'none', borderRadius: 8, padding: '12px', fontSize: 14, fontWeight: 600, cursor: 'pointer' }}
          >
            {loading ? 'Checking…' : 'Check this transaction'}
          </button>
        </div>

        {cfg && result && (
          <div style={{ background: cfg.bg, border: `1px solid ${cfg.color}30`, borderRadius: 14, padding: 24, marginBottom: 32, animation: 'fadeIn 0.25s ease' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
              <div style={{ width: 40, height: 40, borderRadius: '50%', background: cfg.color, color: '#fff', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 18, fontWeight: 700, flexShrink: 0 }}>
                {cfg.icon}
              </div>
              <div>
                <div style={{ fontSize: 17, fontWeight: 700, color: cfg.color }}>{cfg.label}</div>
                <div style={{ fontSize: 13, color: '#52525b', marginTop: 2 }}>
                  {(result.fraud_probability * 100).toFixed(1)}% fraud risk · scored in {result.latency_ms}ms
                </div>
              </div>
            </div>
          </div>
        )}

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12, marginBottom: 32 }}>
          <StatTile label="Transactions checked" value={stats?.model.predictions.toLocaleString() ?? '—'} />
          <StatTile label="Customers tracked" value={stats?.online_store.total_keys.toLocaleString() ?? '—'} />
          <StatTile label="Model accuracy" value="100% F1" sub="on test data" />
        </div>

        <button
          onClick={() => setShowAdvanced(s => !s)}
          style={{ background: 'transparent', border: 'none', color: '#71717a', fontSize: 13, cursor: 'pointer', padding: 0, display: 'flex', alignItems: 'center', gap: 6 }}
        >
          {showAdvanced ? '▾' : '▸'} Technical details
        </button>

        {showAdvanced && (
          <div style={{ marginTop: 20, animation: 'fadeIn 0.2s ease' }}>
            <div style={{ background: '#fff', border: '1px solid #e4e4e7', borderRadius: 14, padding: 20, marginBottom: 16 }}>
              <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 14, color: '#27272a' }}>Predictions over time</div>
              <ResponsiveContainer width="100%" height={140}>
                <LineChart data={throughput}>
                  <XAxis dataKey="t" tick={{ fontSize: 10, fill: '#a1a1aa' }} tickLine={false} axisLine={false} interval="preserveStartEnd" />
                  <YAxis tick={{ fontSize: 10, fill: '#a1a1aa' }} tickLine={false} axisLine={false} />
                  <Tooltip contentStyle={{ background: '#18181b', border: 'none', borderRadius: 8, fontSize: 12, color: '#fff' }} />
                  <Line type="monotone" dataKey="val" stroke="#18181b" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>

            <div style={{ background: '#fff', border: '1px solid #e4e4e7', borderRadius: 14, padding: 20, marginBottom: 16 }}>
              <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 4, color: '#27272a' }}>Model drift monitoring</div>
              <div style={{ fontSize: 12, color: '#71717a', marginBottom: 14 }}>
                Tracks whether incoming transactions still look like what the model was trained on. {drift?.drift_detected ? `Drift found in: ${drift.drifted_features.join(', ')}` : 'No drift detected right now.'}
              </div>
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={barData} layout="vertical">
                  <XAxis type="number" tick={{ fontSize: 10, fill: '#a1a1aa' }} tickLine={false} axisLine={false} domain={[0, 0.3]} />
                  <YAxis type="category" dataKey="name" tick={{ fontSize: 10, fill: '#52525b' }} tickLine={false} axisLine={false} width={110} />
                  <Tooltip contentStyle={{ background: '#18181b', border: 'none', borderRadius: 8, fontSize: 12, color: '#fff' }} />
                  <Bar dataKey="psi" radius={[0, 4, 4, 0]}>
                    {barData.map((e, i) => <Cell key={i} fill={driftColor(e.status)} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div style={{ fontSize: 12, color: '#a1a1aa', lineHeight: 1.6 }}>
              Built with FastAPI + XGBoost. Computes 19 behavioral features per transaction (spending velocity, location jumps, device changes) and stores them in a dual feature store: an in-memory cache for instant lookups, and an append-only log for retraining. PSI (Population Stability Index) checks whether live traffic is drifting from the training distribution.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <div style={{ fontSize: 12, color: '#71717a', marginBottom: 6 }}>{label}</div>
      {children}
    </div>
  );
}

function StatTile({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div style={{ background: '#fff', border: '1px solid #e4e4e7', borderRadius: 12, padding: '16px 18px' }}>
      <div style={{ fontSize: 12, color: '#71717a', marginBottom: 6 }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 700 }}>{value}</div>
      {sub && <div style={{ fontSize: 11, color: '#a1a1aa', marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

const inputStyle: React.CSSProperties = {
  width: '100%', padding: '9px 12px', border: '1px solid #e4e4e7', borderRadius: 8,
  fontSize: 14, color: '#18181b', background: '#fff',
};