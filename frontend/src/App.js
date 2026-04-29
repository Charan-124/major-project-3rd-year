import React, { useState, useEffect, useRef } from 'react';
import {
  Upload, Activity, AlertTriangle, CheckCircle,
  Radio, Cpu, Layers, Settings, Bell, Clock,
  Zap, Shield, Wifi, BarChart2, FileAudio,
  Mic, MicOff, PhoneCall 
} from 'lucide-react';
import RecordRTC from 'recordrtc';
import './App.css';

// ── Helpers ──────────────────────────────────────────────────────────────────

function useSystemTime() {
  const [time, setTime] = useState(new Date());
  useEffect(() => {
    const id = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return time.toLocaleTimeString('en-US', { hour12: false });
}

function ConfidenceArc({ value, type }) {
  const radius = 26;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (value / 100) * circumference;
  return (
    <div className="confidence-arc-container">
      <svg width="64" height="64" className="arc-svg">
        <circle className="arc-bg" cx="32" cy="32" r={radius} />
        <circle
          className={`arc-fill ${type}`}
          cx="32" cy="32" r={radius}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="arc-label">
        <span className={`arc-pct ${type}`}>{value}%</span>
        <span className="arc-pct-label">CONF</span>
      </div>
    </div>
  );
}

function WaveformDisplay({ active, fileName }) {
  const [heights, setHeights] = useState(Array(48).fill(4));

  useEffect(() => {
    if (!active) {
      setHeights(Array(48).fill(4));
      return;
    }
    const id = setInterval(() => {
      setHeights(Array(48).fill(0).map((_, i) => {
        const base = Math.sin(i * 0.4 + Date.now() * 0.003) * 20;
        return Math.max(4, Math.abs(base) + Math.random() * 25);
      }));
    }, 80);
    return () => clearInterval(id);
  }, [active]);

  return (
    <div className="waveform-display">
      <div className="waveform-header">
        <div className="waveform-title">
          <FileAudio size={14} color="var(--text-secondary)" />
          <span className="waveform-label">Acoustic Visualization</span>
        </div>
        {active ? (
          <div className="recording-badge">
            <div className="rec-dot" />
            PROCESSING FEED
          </div>
        ) : (
          <span style={{ fontSize: '0.6rem', color: 'var(--text-muted)', letterSpacing: '1px' }}>SYSTEM STANDBY</span>
        )}
      </div>
      <div className="waveform-canvas">
        {heights.map((h, i) => (
          <div key={i} className={`waveform-bar ${!active ? 'idle' : ''}`} style={{ height: `${h}px` }} />
        ))}
      </div>
      <div className="waveform-meta">
        <div className="waveform-meta-item">RATE: <span>22.05kHz</span></div>
        <div className="waveform-meta-item">WINDOW: <span>3.0s</span></div>
        <div className="waveform-meta-item">MODEL: <span>CNN-Trans</span></div>
        {fileName && <div className="waveform-meta-item">SOURCE: <span>{fileName}</span></div>}
      </div>
    </div>
  );
}

const SENSORS = [
  { id: 1, name: 'Node Alpha-7', loc: 'Sector 12, Junction', status: 'online' },
  { id: 2, name: 'Node Beta-3', loc: 'Central Plaza', status: 'online' },
  { id: 3, name: 'Node Gamma-1', loc: 'Industrial Zone', status: 'idle' },
  { id: 4, name: 'Node Delta-9', loc: 'Highway 9N', status: 'online' },
  { id: 5, name: 'Node Epsilon-2', loc: 'Downtown Core', status: 'offline' },
];

function getProbDist(result) {
  if (!result) return [];
  if (result.top5 && result.top5.length > 0) {
    return result.top5.map((item, i) => ({
      cls: item.class,
      pct: item.confidence,
      tier: i === 0 ? 'top' : i === 1 ? 'mid' : 'low',
    }));
  }
  return [{ cls: result.detected_class, pct: result.confidence, tier: 'top' }];
}

// ── Main App ─────────────────────────────────────────────────────────────────

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [uploadKey, setUploadKey] = useState(0);
  
  // UPDATED NAVIGATION: Only two pages
  const [activePage, setActivePage] = useState('live_mic'); 
  
  const [activeSensor, setActiveSensor] = useState(1);
  const [alertFeed, setAlertFeed] = useState([]);
  const [isListening, setIsListening] = useState(false);
  const [criticalAlert, setCriticalAlert] = useState(null);
  const [isDispatching, setIsDispatching] = useState(false); 
  
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const [elapsedTime, setElapsedTime] = useState(0);
  const timerRef = useRef(null);
  const systemTime = useSystemTime();

  useEffect(() => {
    if (loading) {
      setElapsedTime(0);
      timerRef.current = setInterval(() => setElapsedTime(t => t + 0.1), 100);
    } else {
      clearInterval(timerRef.current);
    }
    return () => clearInterval(timerRef.current);
  }, [loading]);

  const handleFileChange = (e) => {
    const f = e.target.files[0];
    setFile(f);
    setResult(null);
    setError(null);
  };

  const sendToBackend = async (audioData, fileName) => {
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', audioData, fileName);
    const ts = Date.now();

    try {
      const response = await fetch(`http://localhost:8000/api/v1/detect?t=${ts}`, {
        method: 'POST',
        body: formData,
        cache: 'no-store',
      });
      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Server error.');
      }
      const data = await response.json();
      setResult(data);
      setUploadKey(k => k + 1);

      setAlertFeed(prev => [{
        id: ts,
        detected_class: data.detected_class,
        confidence: data.confidence,
        emergency: data.emergency,
        file: data.file,
        time: new Date().toLocaleTimeString('en-US', { hour12: false }),
      }, ...prev].slice(0, 20));

      if (data.emergency && data.confidence > 80.0) {
        setCriticalAlert(data);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = () => {
    if (!file) { setError('Select file.'); return; }
    sendToBackend(file, file.name);
    setFile(null);
  };

  const toggleLiveListening = async () => {
    if (isListening) {
      if (mediaRecorderRef.current) mediaRecorderRef.current.stopRecording();
      if (streamRef.current) streamRef.current.getTracks().forEach(track => track.stop());
      setIsListening(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream; 
      mediaRecorderRef.current = new RecordRTC(stream, {
        type: 'audio', mimeType: 'audio/wav', recorderType: RecordRTC.StereoAudioRecorder,
        timeSlice: 3000, 
        ondataavailable: (blob) => { if (blob.size > 0) sendToBackend(blob, "live_mic.wav"); }
      });
      mediaRecorderRef.current.startRecording();
      setIsListening(true);
    } catch (err) { setError("Mic access denied."); }
  };

  const handleDispatchSMS = async () => {
    setIsDispatching(true);
    try {
      const response = await fetch("http://localhost:8000/api/v1/dispatch-sms", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          detected_class: criticalAlert.detected_class,
          confidence: criticalAlert.confidence
        })
      });
      if (!response.ok) throw new Error("SMS Failed");
      alert("✅ Emergency Dispatch Successful!");
      setCriticalAlert(null); 
    } catch (err) {
      alert("❌ Dispatch failed. Check Twilio logs.");
    } finally { setIsDispatching(false); }
  };

  const probDist = result ? getProbDist(result) : [];
  const type = result ? (result.emergency ? 'emergency' : 'safe') : '';
  const alertCount = alertFeed.filter(f => f.emergency).length;

  return (
    <div className="app-shell">
      
      {/* ── EMERGENCY MODAL ── */}
      {criticalAlert && (
        <div style={{
          position: 'fixed', top: 0, left: 0, width: '100vw', height: '100vh',
          backgroundColor: 'rgba(220, 38, 38, 0.95)', zIndex: 9999,
          display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
          color: 'white', backdropFilter: 'blur(10px)'
        }}>
          <AlertTriangle size={100} style={{ marginBottom: '20px' }} />
          <h1>CRITICAL EVENT DETECTED</h1>
          <h2>{criticalAlert.detected_class} ({criticalAlert.confidence}%)</h2>
          <div style={{ display: 'flex', gap: '20px' }}>
            <button onClick={handleDispatchSMS} disabled={isDispatching} style={{ padding: '15px 30px', background: 'white', color: '#dc2626', fontWeight: 'bold', border: 'none', borderRadius: '8px' }}>
              {isDispatching ? 'DISPATCHING...' : 'CONFIRM DISPATCH (SMS)'}
            </button>
            <button onClick={() => setCriticalAlert(null)} style={{ padding: '15px 30px', background: 'transparent', color: 'white', border: '2px solid white', borderRadius: '8px' }}>DISMISS</button>
          </div>
        </div>
      )}

      {/* ── HEADER ── */}
      <div className="top-bar">
        <div className="top-bar-left">
          <div className="logo-mark">
            <div className="logo-icon"><div className="logo-wave"><span /><span /><span /><span /><span /></div></div>
            <div><div className="logo-text">Deep-Audio</div><div className="logo-sub">Smart City Node</div></div>
          </div>
          <div className="divider-v" />
          
          {/* UPDATED NAV TABS */}
          <nav className="nav-tabs">
            <button className={`nav-tab ${activePage === 'live_mic' ? 'active' : ''}`} onClick={() => setActivePage('live_mic')}>
              Live Command
            </button>
            <button className={`nav-tab ${activePage === 'audio_feed' ? 'active' : ''}`} onClick={() => setActivePage('audio_feed')}>
              Audio Feed
            </button>
          </nav>
        </div>
        <div className="top-bar-right">
          <div className="status-indicator"><div className={`dot ${isListening ? 'alert' : ''}`} />{isListening ? 'ACTIVE MONITOR' : 'IDLE'}</div>
          <div className="divider-v" />
          <div className="system-time">{systemTime}</div>
        </div>
      </div>

      <div className="main-layout">
        <aside className="sidebar">
          <div>
            <div className="sidebar-section-label">Sensor Network</div>
            <div className="sensor-list">
              {SENSORS.map(s => (
                <div key={s.id} className={`sensor-item ${activeSensor === s.id ? 'active' : ''}`} onClick={() => setActiveSensor(s.id)}>
                  <div className={`sensor-dot ${s.status}`} /><div className="sensor-info"><div className="sensor-name">{s.name}</div><div className="sensor-loc">{s.loc}</div></div>
                </div>
              ))}
            </div>
          </div>
          <div style={{ marginTop: '20px' }}>
            <div className="sidebar-section-label">Overview</div>
            <div className="stat-grid">
              <div className="stat-box"><div className="stat-box-val">96.7%</div><div className="stat-box-label">Acc</div></div>
              <div className="stat-box"><div className="stat-box-val">{alertCount}</div><div className="stat-box-label">Alerts</div></div>
            </div>
          </div>
        </aside>

        <main className="main-panel">
          <WaveformDisplay active={loading || isListening} fileName={isListening ? 'live_stream.wav' : file?.name} />

          <div className="upload-analyze-row">
            
            {/* CONDITIONAL PANEL RENDERING */}
            {activePage === 'live_mic' ? (
              <div className="panel" style={{ border: '1px solid var(--accent-green)' }}>
                <div className="panel-header">
                  <div className="panel-icon"><Radio size={16} /></div>
                  <div><div className="panel-title">Real-Time Command</div><div className="panel-sub">Monitor live acoustic environment</div></div>
                </div>
                <button onClick={toggleLiveListening} style={{ width: '100%', padding: '15px', borderRadius: '8px', border: 'none', background: isListening ? '#dc2626' : '#059669', color: 'white', fontWeight: 'bold', cursor: 'pointer' }}>
                  {isListening ? 'STOP SURVEILLANCE' : 'START SURVEILLANCE'}
                </button>
              </div>
            ) : (
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-icon"><Upload size={16} /></div>
                  <div><div className="panel-title">Batch Processing</div><div className="panel-sub">Upload forensic evidence (.wav)</div></div>
                </div>
                <input key={uploadKey} type="file" accept=".wav" onChange={handleFileChange} id="file-upload" className="hidden-input" />
                <label htmlFor="file-upload" className={`drop-zone ${file ? 'has-file' : ''}`}>
                  {file ? <div className="file-chip">{file.name}</div> : <div className="drop-text">Click to Select Audio</div>}
                </label>
                <button className="analyze-btn" onClick={handleUpload} disabled={loading || !file}>Analyze</button>
              </div>
            )}
          </div>

          {result && (
            <div className={`result-panel ${type}`}>
              <div className={`result-hero ${type}`}>
                <div className={`result-status-icon ${type}`}>{result.emergency ? <AlertTriangle size={24} /> : <Shield size={24} />}</div>
                <div className="result-headline">
                  <div className={`result-class ${type}`}>{result.detected_class}</div>
                  <div className="result-subtitle">{result.emergency ? 'EMERGENCY DETECTED' : 'SYSTEM CLEAR'}</div>
                </div>
                <ConfidenceArc value={result.confidence} type={type} />
              </div>
            </div>
          )}
        </main>

        <aside className="feed-panel">
          <div className="feed-header"><span className="feed-title">System Log</span></div>
          <div className="feed-body">
            {alertFeed.length === 0 ? <div className="feed-empty">Waiting for input...</div> : alertFeed.map(item => (
              <div key={item.id} className={`feed-item ${item.emergency ? 'emergency-item' : 'safe-item'}`}>
                <div className="feed-item-top"><span>{item.detected_class}</span><span>{item.time}</span></div>
                <div className="feed-item-conf">{item.confidence}% · {item.emergency ? '🔴 ALERT' : '🟢 OK'}</div>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}

export default App;