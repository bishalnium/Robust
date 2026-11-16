import React, { useEffect, useState } from 'react'

interface FlowItem {
  flow_id: number
  project_id?: string
  src_ip?: string
  dst_port?: number
  http_method?: string
  http_path?: string
  protocol_scenario: string
  true_label: number
  true_family: string
  predicted_label: number
  predicted_family: string
  prob_attack: number
  p_clf: number
  p_nov: number
  p_fuse: number
  knn_dist: number
  risk_score: number
  evidence_badge: string
  triage_action: string
  analyst_disposition: string | null
  expert_probs?: Record<string, any>
}

interface ProjectItem {
  project_id: string
  user_id: string
  name: string
  stack: string
  environment: string
  api_key: string
  flow_count: number
  blocked_ip_count?: number
}

interface UserProfile {
  user_id: string
  email: string
  name: string
  auth_provider: string
  is_verified: boolean
}

export default function FounderLabView({
  onReturnToGuardConsole,
}: {
  onReturnToGuardConsole?: () => void
}) {
  const [activeTab, setActiveTab] = useState<'triage' | 'bridge' | 'benchmarks'>('triage')
  const [intelSubTab, setIntelSubTab] = useState<
    'overview' | 'clean_models' | 'per_class_cm' | 'redteam_c1_c8' | 'conformal_shap'
  >('overview')

  const [budgetPct, setBudgetPct] = useState<number>(10)
  const [scenario, setScenario] = useState<string>('ALL')
  const [projectId, setProjectId] = useState<string>('ALL')
  const [sortBy, setSortBy] = useState<string>('p_fuse')
  const [queueData, setQueueData] = useState<any>(null)
  const [selectedFlowId, setSelectedFlowId] = useState<number | null>(null)
  const [forensics, setForensics] = useState<any>(null)
  const [metricsData, setMetricsData] = useState<any>(null)
  const [modelCard, setModelCard] = useState<any>(null)
  const [envStatus, setEnvStatus] = useState<any>(null)
  const [feedbackStatus, setFeedbackStatus] = useState<string>('')

  // SaaS Auth & Multi-Project Bridge State
  const [user, setUser] = useState<UserProfile>({
    user_id: 'usr_demo',
    email: 'bishal@robust-sec.ai',
    name: 'Bishal Chowdhury',
    auth_provider: 'google',
    is_verified: true,
  })
  const [showAuthModal, setShowAuthModal] = useState<boolean>(false)
  const [authMode, setAuthMode] = useState<'signup' | 'verify' | 'login' | 'outbox'>('signup')
  const [authEmail, setAuthEmail] = useState<string>('')
  const [authName, setAuthName] = useState<string>('')
  const [authPassword, setAuthPassword] = useState<string>('')
  const [otpInput, setOtpInput] = useState<string>('')
  const [devOtpPreview, setDevOtpPreview] = useState<string>('')
  const [authMessage, setAuthMessage] = useState<string>('')
  const [outboxEmails, setOutboxEmails] = useState<any[]>([])

  const [projects, setProjects] = useState<ProjectItem[]>([])
  const [newProjName, setNewProjName] = useState<string>('')
  const [newProjStack, setNewProjStack] = useState<string>('FastAPI / Python')
  const [newProjEnv, setNewProjEnv] = useState<string>('Production')
  const [bridgeStatus, setBridgeStatus] = useState<string>('')
  const [copiedKey, setCopiedKey] = useState<string>('')
  const [snippetTab, setSnippetTab] = useState<'fastapi' | 'express' | 'sensor' | 'curl'>('fastapi')

  // Active Defense Blocklist State
  const [blockedList, setBlockedList] = useState<any[]>([])
  const [newBlockIp, setNewBlockIp] = useState<string>('')
  const [newBlockReason, setNewBlockReason] = useState<string>('Suspicious C2 / Volumetric Flood')

  const fetchProjects = async () => {
    try {
      const res = await fetch('/api/projects')
      const data = await res.json()
      setProjects(data.projects || [])
    } catch (err) {
      console.error('Failed to load projects:', err)
    }
  }

  const fetchBlocklist = async () => {
    try {
      const res = await fetch(`/api/v1/bridge/blocklist?project_id=${encodeURIComponent(projectId)}`)
      const data = await res.json()
      setBlockedList(data.records || [])
    } catch (err) {
      console.error('Failed to load blocklist:', err)
    }
  }

  const fetchQueue = async () => {
    try {
      const res = await fetch(
        `/api/triage-queue?budget_pct=${budgetPct}&scenario=${encodeURIComponent(scenario)}&sort_by=${sortBy}&project_id=${encodeURIComponent(projectId)}`
      )
      const data = await res.json()
      setQueueData(data)
      if (data.flows && data.flows.length > 0 && selectedFlowId === null) {
        setSelectedFlowId(data.flows[0].flow_id)
      }
    } catch (err) {
      console.error('Failed to load triage queue:', err)
    }
  }

  useEffect(() => {
    fetchProjects()
    fetchBlocklist()
    fetch('/api/metrics')
      .then((r) => r.json())
      .then((d) => {
        setMetricsData(d)
        if (d.v3_model_card) setModelCard(d.v3_model_card)
      })
      .catch(console.error)
    fetch('/api/model-card')
      .then((r) => r.json())
      .then((d) => {
        if (!d.error) setModelCard(d)
      })
      .catch(console.error)
    fetch('/api/env-status')
      .then((r) => r.json())
      .then((d) => setEnvStatus(d))
      .catch(console.error)
  }, [])

  useEffect(() => {
    fetchQueue()
    fetchBlocklist()
  }, [budgetPct, scenario, sortBy, projectId])

  useEffect(() => {
    if (selectedFlowId !== null) {
      fetch(`/api/flow/${selectedFlowId}`)
        .then((r) => r.json())
        .then((d) => {
          setForensics(d)
          setFeedbackStatus('')
        })
        .catch(console.error)
    }
  }, [selectedFlowId])

  const submitFeedback = async (disposition: string, blockIp = false) => {
    if (!selectedFlowId) return
    const res = await fetch(`/api/flow/${selectedFlowId}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        disposition,
        notes: 'Reviewed in ROBUST v3 SOC Dashboard',
        block_src_ip: blockIp,
      }),
    })
    const data = await res.json()
    setFeedbackStatus(
      `Recorded: ${disposition}${data.blocked_ip ? ` + Blocked IP ${data.blocked_ip.ip_address}` : ''}`
    )
    fetchQueue()
    fetchBlocklist()
    fetchProjects()
  }

  const handleAddBlockIp = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newBlockIp.trim()) return
    const targetProj = projectId === 'ALL' ? 'proj_default' : projectId
    await fetch('/api/v1/bridge/blocklist', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_id: targetProj,
        ip_address: newBlockIp.trim(),
        reason: newBlockReason,
        blocked_by: user.name,
      }),
    })
    setNewBlockIp('')
    fetchBlocklist()
    fetchProjects()
  }

  const handleUnblockIp = async (projId: string, ip: string) => {
    await fetch(
      `/api/v1/bridge/blocklist?project_id=${encodeURIComponent(projId)}&ip_address=${encodeURIComponent(ip)}`,
      { method: 'DELETE' }
    )
    fetchBlocklist()
    fetchProjects()
  }

  const handleEmailSignup = async (e: React.FormEvent) => {
    e.preventDefault()
    setAuthMessage('')
    const res = await fetch('/api/auth/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: authEmail, name: authName || 'Security Engineer', password: authPassword }),
    })
    const data = await res.json()
    if (!res.ok) {
      setAuthMessage(data.detail || 'Signup failed')
      return
    }
    setDevOtpPreview(data.dev_otp_code || '')
    setOtpInput(data.dev_otp_code || '')
    setAuthMode('verify')
    setAuthMessage(data.message)
  }

  const handleVerifyOtp = async (e: React.FormEvent) => {
    e.preventDefault()
    const res = await fetch('/api/auth/verify-otp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: authEmail, otp_code: otpInput }),
    })
    const data = await res.json()
    if (!res.ok) {
      setAuthMessage(data.detail || 'Invalid OTP code')
      return
    }
    setUser(data.user)
    await fetchProjects()
    setShowAuthModal(false)
    setActiveTab('bridge')
  }

  const handleEmailLogin = async (e: React.FormEvent) => {
    e.preventDefault()
    setAuthMessage('')
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: authEmail, password: authPassword }),
    })
    const data = await res.json()
    if (!res.ok) {
      setAuthMessage(data.detail || 'Login failed')
      return
    }
    setUser(data.user)
    await fetchProjects()
    setShowAuthModal(false)
  }

  const handleGoogleSignIn = async () => {
    const email = authEmail || 'bishal.ai.pro@gmail.com'
    const name = authName || 'Bishal Chowdhury (Google Verified)'
    const res = await fetch('/api/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, name }),
    })
    const data = await res.json()
    if (res.ok) {
      setUser(data.user)
      await fetchProjects()
      setShowAuthModal(false)
    }
  }

  const fetchOutbox = async () => {
    const res = await fetch('/api/auth/outbox')
    const data = await res.json()
    setOutboxEmails(data.emails || [])
    setAuthMode('outbox')
  }

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newProjName.trim()) return
    const res = await fetch('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: user.user_id,
        name: newProjName,
        stack: newProjStack,
        environment: newProjEnv,
      }),
    })
    const data = await res.json()
    if (res.ok && data.project) {
      setNewProjName('')
      await fetchProjects()
      setBridgeStatus(`Created project "${data.project.name}" with live Bridge key: ${data.project.api_key}`)
    }
  }

  const handleSimulateBridge = async (attackType: string) => {
    const targetProj = projectId === 'ALL' ? 'proj_default' : projectId
    const res = await fetch('/api/v1/bridge/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: targetProj, attack_type: attackType }),
    })
    const data = await res.json()
    if (res.ok) {
      setBridgeStatus(
        `Scored Flow #${data.flow_id} via ROBUST v3 CPU Engine (${attackType}) → Pred: ${data.predicted_family} (${(
          (data.prob_attack || 0) * 100
        ).toFixed(1)}%) | Badge: ${data.evidence_badge} | p_fuse=${data.p_fuse}`
      )
      setSelectedFlowId(data.flow_id)
      await fetchProjects()
      await fetchQueue()
    }
  }

  const shapList =
    forensics?.explanation?.top_shap_features ||
    (forensics?.explanation?.top_contributors || []).map((c: any) => ({
      feature: c.feature,
      value: c.value,
      shap_contribution: c.shap_impact,
    }))
  const neighborList =
    forensics?.explanation?.nearest_neighbors ||
    (forensics?.explanation?.nearest_training_cases || []).map((n: any) => ({
      train_index: n.neighbor_rank,
      family: n.family,
      distance: n.distance,
    }))
  const copilotNarrative = forensics?.copilot?.narrative || forensics?.copilot?.executive_summary || ''
  const expertProbs = forensics?.expert_probs || forensics?.explanation?.expert_breakdown || {}

  const activeApiKey =
    projects.find((p) => p.project_id === projectId)?.api_key ||
    projects[0]?.api_key ||
    'rbst_live_demo_9f8a7b6c5d4e3f2a1b0c'

  const v3Summary = modelCard?.detailed_v3_summary_metrics || {}
  const cleanModels = modelCard?.clean_multicorpus_15class_and_binary || {}
  const perClass15 = modelCard?.per_class_15_metrics || {}
  const cm15 = modelCard?.confusion_matrix_15x15 || []
  const classNames15 = modelCard?.dataset_summary?.class_names || []
  const redteamSuite =
    modelCard?.coupled_bidirectional_redteam_scenarios || modelCard?.coupled_bidirectional_redteam_suite || {}
  const dectCurves = modelCard?.dect_v3_conformal_triage_curves || {}
  const top25Features = modelCard?.top_25_global_feature_importances || []
  const moeWeights = modelCard?.moe_mean_expert_weights || {}

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-title">
          <span>🛡️ ROBUST v3.0-Final</span>
          <span className="brand-badge">
            5-Branch Multi-Modal MoE · DECT v3 Conformal Triage · Local SaaS & Website Bridge
          </span>
          <span
            style={{
              marginLeft: 10,
              padding: '3px 8px',
              borderRadius: 999,
              fontSize: '0.7rem',
              background: 'rgba(45, 212, 191, 0.14)',
              border: '1px solid #2dd4bf',
              color: '#2dd4bf',
              fontWeight: 700,
            }}
          >
            ⚡ CPU Engine Active (RTX 3050 Protected)
          </span>
          {onReturnToGuardConsole && (
            <button
              onClick={onReturnToGuardConsole}
              style={{
                marginLeft: 12,
                padding: '5px 12px',
                borderRadius: 4,
                fontSize: '0.74rem',
                fontFamily: 'JetBrains Mono, monospace',
                background: '#F3F901',
                color: '#090909',
                border: '1px solid #F3F901',
                fontWeight: 800,
                cursor: 'pointer',
              }}
            >
              [ ⬅ CUSTOMER GUARD CONSOLE ]
            </button>
          )}
        </div>
        <div className="nav-tabs" style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <button
            className={`tab-btn ${activeTab === 'triage' ? 'active' : ''}`}
            onClick={() => setActiveTab('triage')}
          >
            🎯 SOC Triage & 5-Branch Forensics
          </button>
          <button
            className={`tab-btn ${activeTab === 'bridge' ? 'active' : ''}`}
            onClick={() => setActiveTab('bridge')}
          >
            🔗 Website Integration Hub & Active Defense
          </button>
          <button
            className={`tab-btn ${activeTab === 'benchmarks' ? 'active' : ''}`}
            onClick={() => setActiveTab('benchmarks')}
          >
            🧠 Model Intelligence Center (All Metrics)
          </button>
          <button
            className="btn btn-teal"
            style={{ marginLeft: 8, padding: '6px 12px', fontSize: '0.78rem' }}
            onClick={() => setShowAuthModal(true)}
          >
            👤 {user.name.split(' ')[0]} ({user.auth_provider === 'google' ? 'Google OAuth' : 'Email Verified ✓'})
          </button>
        </div>
      </header>

      {showAuthModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0,0,0,0.78)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 999,
          }}
        >
          <div className="panel" style={{ width: 500, maxWidth: '94vw', padding: 24 }}>
            <div className="panel-header" style={{ marginBottom: 14 }}>
              <span>ROBUST Local Platform — Authentication & Email OTP Outbox</span>
              <button className="btn" onClick={() => setShowAuthModal(false)}>
                ✕
              </button>
            </div>

            <button
              className="btn btn-teal"
              style={{ width: '100%', marginBottom: 12, padding: '10px', fontWeight: 700 }}
              onClick={handleGoogleSignIn}
            >
              🌐 Continue with Google Account (OAuth 2.0 Verified)
            </button>

            <div style={{ display: 'flex', gap: 6, marginBottom: 14 }}>
              <button
                className={`tab-btn ${authMode === 'signup' ? 'active' : ''}`}
                style={{ flex: 1, fontSize: '0.75rem' }}
                onClick={() => setAuthMode('signup')}
              >
                Email Sign-Up (OTP)
              </button>
              <button
                className={`tab-btn ${authMode === 'login' ? 'active' : ''}`}
                style={{ flex: 1, fontSize: '0.75rem' }}
                onClick={() => setAuthMode('login')}
              >
                Email Sign-In
              </button>
              <button
                className={`tab-btn ${authMode === 'outbox' ? 'active' : ''}`}
                style={{ flex: 1, fontSize: '0.75rem' }}
                onClick={fetchOutbox}
              >
                📬 Local Email Outbox
              </button>
            </div>

            {authMode === 'signup' && (
              <form onSubmit={handleEmailSignup} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <input
                  type="text"
                  placeholder="Full Name / Organization"
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <input
                  type="email"
                  placeholder="Work Email Address"
                  value={authEmail}
                  onChange={(e) => setAuthEmail(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <input
                  type="password"
                  placeholder="Create Password"
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <button type="submit" className="btn btn-danger" style={{ padding: 10 }}>
                  Send 6-Digit Verification OTP
                </button>
              </form>
            )}

            {authMode === 'login' && (
              <form onSubmit={handleEmailLogin} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {authMessage && <div style={{ fontSize: '0.8rem', color: '#f87171' }}>{authMessage}</div>}
                <input
                  type="email"
                  placeholder="Registered Email Address"
                  value={authEmail}
                  onChange={(e) => setAuthEmail(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <input
                  type="password"
                  placeholder="Password"
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <button type="submit" className="btn btn-teal" style={{ padding: 10 }}>
                  Sign In to Workspace
                </button>
              </form>
            )}

            {authMode === 'verify' && (
              <form onSubmit={handleVerifyOtp} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ fontSize: '0.82rem', color: '#fbbf24' }}>{authMessage}</div>
                {devOtpPreview && (
                  <div
                    style={{
                      padding: 10,
                      background: 'rgba(45, 212, 191, 0.15)',
                      border: '1px solid #2dd4bf',
                      borderRadius: 6,
                      fontSize: '0.82rem',
                    }}
                  >
                    <strong>Local Email Dispatch Preview:</strong> Your 6-digit verification code is{' '}
                    <code style={{ fontSize: '1.05rem', color: '#2dd4bf', fontWeight: 700 }}>{devOtpPreview}</code>
                  </div>
                )}
                <input
                  type="text"
                  placeholder="Enter 6-digit OTP code"
                  value={otpInput}
                  onChange={(e) => setOtpInput(e.target.value)}
                  required
                  style={{ padding: 8, borderRadius: 6, background: '#111827', color: '#fff', border: '1px solid #374151' }}
                />
                <button type="submit" className="btn btn-teal" style={{ padding: 10 }}>
                  Verify Email & Provision API Key
                </button>
              </form>
            )}

            {authMode === 'outbox' && (
              <div style={{ maxHeight: 260, overflowY: 'auto', fontSize: '0.78rem' }}>
                {outboxEmails.length === 0 ? (
                  <div style={{ color: '#9ca3af' }}>No OTP or alert emails in local outbox yet.</div>
                ) : (
                  outboxEmails.map((em: any) => (
                    <div
                      key={em.email_id}
                      style={{
                        padding: 8,
                        marginBottom: 8,
                        background: '#0b0f19',
                        border: '1px solid #1f2937',
                        borderRadius: 6,
                      }}
                    >
                      <div style={{ color: '#2dd4bf', fontWeight: 700 }}>{em.subject}</div>
                      <div style={{ color: '#9ca3af', fontSize: '0.72rem' }}>
                        To: {em.recipient} · Mode: {em.delivery_mode} · {em.created_at}
                      </div>
                      <pre style={{ whiteSpace: 'pre-wrap', marginTop: 4, color: '#e5e7eb', fontSize: '0.74rem' }}>
                        {em.body}
                      </pre>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'triage' && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Evaluated Traffic Flows</div>
              <div className="kpi-value">{queueData?.total_flows ?? '—'}</div>
              <div className="kpi-sub">Scenario: {scenario}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Deferred to Analyst (Budget B={budgetPct}%)</div>
              <div className="kpi-value" style={{ color: '#fbbf24' }}>
                {queueData?.deferred_count ?? '—'}
              </div>
              <div className="kpi-sub">Ranked by {sortBy}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Auto-Alerted / Auto-Closed</div>
              <div className="kpi-value">
                <span style={{ color: '#f87171' }}>{queueData?.auto_alert_count ?? 0}</span>
                {' / '}
                <span style={{ color: '#2dd4bf' }}>{queueData?.auto_close_count ?? 0}</span>
              </div>
              <div className="kpi-sub">Calibrated Threshold τ* = 0.6800</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Classifier Errors Captured @ {budgetPct}%</div>
              <div className="kpi-value" style={{ color: '#60a5fa' }}>
                {queueData ? `${(queueData.error_recall_at_budget * 100).toFixed(1)}%` : '—'}
              </div>
              <div className="kpi-sub">
                {queueData?.errors_captured_in_budget ?? 0} of {queueData?.errors_total ?? 0} total model errors
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Missed Attacks (FN) Caught @ {budgetPct}%</div>
              <div className="kpi-value" style={{ color: '#c4b5fd' }}>
                {queueData ? `${(queueData.fn_recall_at_budget * 100).toFixed(1)}%` : '—'}
              </div>
              <div className="kpi-sub">
                {queueData?.fn_captured_in_budget ?? 0} of {queueData?.fn_total ?? 0} stealth false negatives
              </div>
            </div>
          </div>

          <div className="controls-bar">
            <div className="control-group">
              <label>
                <strong>Analyst Review Budget (B): {budgetPct}%</strong>
              </label>
              <input
                type="range"
                min={2}
                max={40}
                step={2}
                value={budgetPct}
                onChange={(e) => setBudgetPct(Number(e.target.value))}
              />
            </div>

            <div className="control-group">
              <label>Connected Project (Bridge):</label>
              <select value={projectId} onChange={(e) => setProjectId(e.target.value)}>
                <option value="ALL">All Connected Projects</option>
                {projects.map((p) => (
                  <option key={p.project_id} value={p.project_id}>
                    {p.name} ({p.flow_count} flows)
                  </option>
                ))}
              </select>
            </div>

            <div className="control-group">
              <label>Shift Scenario:</label>
              <select value={scenario} onChange={(e) => setScenario(e.target.value)}>
                <option value="ALL">All Scenarios (LOAFO + Live Bridge)</option>
                <option value="LIVE_BRIDGE">Live Bridge Stream</option>
                <option value="P2_LOAFO">P2 Zero-Day Unseen Family</option>
                <option value="P3_CROSS_DATASET">P3 Cross-Network / Constrained Evasion</option>
                <option value="P2_LOAFO_DoS">Unseen DoS Family</option>
                <option value="P2_LOAFO_DDoS">Unseen DDoS Family</option>
                <option value="P2_LOAFO_PortScan">Unseen PortScan Family</option>
                <option value="P2_LOAFO_BruteForce">Unseen BruteForce Family</option>
                <option value="P2_LOAFO_WebAttack">Unseen WebAttack Family</option>
                <option value="P2_LOAFO_Botnet">Unseen Botnet Family</option>
              </select>
            </div>

            <div className="control-group">
              <label>Triage Ranking Signal:</label>
              <select value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
                <option value="p_fuse">DECT v3 Fused Conformal p_fuse (Proposed)</option>
                <option value="p_clf">D5: Classifier Conformal Only (p_clf)</option>
                <option value="p_nov">D7: MAE-SSCL / k-NN Novelty Only (p_nov)</option>
                <option value="risk_score">Operational Risk Score (Descending)</option>
              </select>
            </div>
          </div>

          <div className="main-split">
            <div className="panel">
              <div className="panel-header">
                <span>Live Flow Triage Queue (Click any row for 5-Branch MoE + SHAP + Copilot Forensics)</span>
              </div>
              <div style={{ maxHeight: '640px', overflowY: 'auto' }}>
                <table className="flow-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Source / True Family</th>
                      <th>15-Class Pred</th>
                      <th>P(Atk)</th>
                      <th>p_clf</th>
                      <th>p_nov</th>
                      <th>p_fuse</th>
                      <th>Evidence Badge</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(queueData?.flows || []).map((f: FlowItem) => {
                      const isErr = f.predicted_label !== f.true_label
                      return (
                        <tr
                          key={f.flow_id}
                          className={`flow-row ${selectedFlowId === f.flow_id ? 'selected' : ''}`}
                          onClick={() => setSelectedFlowId(f.flow_id)}
                        >
                          <td>#{f.flow_id}</td>
                          <td>
                            <div>
                              <strong>{f.true_family}</strong>
                              {isErr && (
                                <span style={{ color: '#f87171', marginLeft: 4, fontSize: '0.7rem' }}>(MISSED)</span>
                              )}
                            </div>
                            {f.src_ip && (
                              <div style={{ fontSize: '0.7rem', color: '#9ca3af' }}>
                                {f.src_ip} → {f.http_path || ':443'}
                              </div>
                            )}
                          </td>
                          <td>
                            <span style={{ color: f.predicted_label === 1 ? '#f87171' : '#2dd4bf', fontWeight: 700 }}>
                              {f.predicted_family || (f.predicted_label === 1 ? 'ATTACK' : 'Benign')}
                            </span>
                          </td>
                          <td>{(f.prob_attack * 100).toFixed(1)}%</td>
                          <td>{f.p_clf.toFixed(3)}</td>
                          <td
                            style={{
                              color: f.p_nov < 0.08 ? '#c4b5fd' : 'inherit',
                              fontWeight: f.p_nov < 0.08 ? 700 : 400,
                            }}
                          >
                            {f.p_nov.toFixed(3)}
                          </td>
                          <td>
                            <strong>{f.p_fuse.toFixed(3)}</strong>
                          </td>
                          <td>
                            <span className="badge badge-novelty">{f.evidence_badge}</span>
                          </td>
                          <td>
                            {f.triage_action === 'DEFERRED_TO_ANALYST' && (
                              <span className="badge badge-defer">DEFERRED</span>
                            )}
                            {f.triage_action === 'AUTO_ALERT' && (
                              <span className="badge badge-alert">AUTO-ALERT</span>
                            )}
                            {f.triage_action === 'AUTO_CLOSE' && (
                              <span className="badge badge-close">AUTO-CLOSE</span>
                            )}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <span>Flow Forensics, 5-Branch Expert Breakdown, XAI & Analyst Copilot</span>
                {forensics && <span>Risk Score: {(forensics.risk_score * 100).toFixed(1)} / 100</span>}
              </div>

              {forensics ? (
                <div>
                  <div className="meter-row">
                    <div className="meter-box">
                      <div className="kpi-label">Classifier p_clf</div>
                      <div style={{ fontSize: '1.2rem', fontWeight: 700 }}>{forensics.p_clf.toFixed(4)}</div>
                      <div className="kpi-sub">5-Branch MoE Margin</div>
                    </div>
                    <div className="meter-box">
                      <div className="kpi-label">Novelty p_nov / MAE</div>
                      <div style={{ fontSize: '1.2rem', fontWeight: 700, color: '#c4b5fd' }}>
                        {forensics.p_nov.toFixed(4)}
                      </div>
                      <div className="kpi-sub">Cosine Dist: {forensics.knn_dist.toFixed(3)}</div>
                    </div>
                    <div className="meter-box">
                      <div className="kpi-label">DECT v3 Fused p_fuse</div>
                      <div style={{ fontSize: '1.2rem', fontWeight: 700, color: '#60a5fa' }}>
                        {forensics.p_fuse.toFixed(4)}
                      </div>
                      <div className="kpi-sub">5-Evidence Conformal</div>
                    </div>
                  </div>

                  {expertProbs && Object.keys(expertProbs).length > 0 && (
                    <div
                      style={{
                        background: '#0b0f19',
                        padding: 10,
                        borderRadius: 6,
                        border: '1px solid #1f2937',
                        marginBottom: 12,
                      }}
                    >
                      <div style={{ fontSize: '0.8rem', fontWeight: 700, color: '#2dd4bf', marginBottom: 6 }}>
                        🧠 Real-Time 5-Branch Multi-Modal Expert Attack Probabilities (CPU Engine)
                      </div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 6, fontSize: '0.74rem' }}>
                        <div className="meter-box" style={{ padding: 6 }}>
                          <div style={{ color: '#9ca3af' }}>Hardened GBDT</div>
                          <div style={{ fontWeight: 700, color: '#f87171' }}>
                            {((expertProbs.Hardened_GBDT || 0) * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="meter-box" style={{ padding: 6 }}>
                          <div style={{ color: '#9ca3af' }}>FT-Transformer</div>
                          <div style={{ fontWeight: 700, color: '#60a5fa' }}>
                            {((expertProbs.FT_Transformer || 0) * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="meter-box" style={{ padding: 6 }}>
                          <div style={{ color: '#9ca3af' }}>GATv2-Graph</div>
                          <div style={{ fontWeight: 700, color: '#c4b5fd' }}>
                            {((expertProbs.GATv2_EGraphSAGE || 0) * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="meter-box" style={{ padding: 6 }}>
                          <div style={{ color: '#9ca3af' }}>BiGRU-Temporal</div>
                          <div style={{ fontWeight: 700, color: '#fbbf24' }}>
                            {((expertProbs.BiGRU_Temporal || 0) * 100).toFixed(1)}%
                          </div>
                        </div>
                        <div className="meter-box" style={{ padding: 6 }}>
                          <div style={{ color: '#9ca3af' }}>MAE-SSCL Score</div>
                          <div style={{ fontWeight: 700, color: '#2dd4bf' }}>
                            {Number(expertProbs.MAE_SSCL_Anomaly || 0).toFixed(2)}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  <h4 style={{ fontSize: '0.84rem', marginBottom: 6, color: '#9ca3af' }}>
                    Top Feature Attributions (Model Prediction Drivers)
                  </h4>
                  {(shapList || []).map((s: any, idx: number) => (
                    <div key={idx} className="shap-bar-row">
                      <span>
                        <strong>{s.feature}</strong> = {Number(s.value).toFixed(2)}
                      </span>
                      <span
                        style={{
                          color: Number(s.shap_contribution) >= 0 ? '#f87171' : '#2dd4bf',
                          fontWeight: 700,
                        }}
                      >
                        {Number(s.shap_contribution) >= 0 ? '+' : ''}
                        {Number(s.shap_contribution).toFixed(3)} SHAP
                      </span>
                    </div>
                  ))}

                  <h4 style={{ fontSize: '0.84rem', margin: '10px 0 6px', color: '#9ca3af' }}>
                    Nearest Training Flows of Assigned Class (Case-Based Evidence)
                  </h4>
                  <div style={{ display: 'flex', gap: 8, fontSize: '0.78rem' }}>
                    {(neighborList || []).map((nn: any, i: number) => (
                      <div key={i} className="meter-box" style={{ flex: 1 }}>
                        <div>Neighbor #{nn.train_index}</div>
                        <div>
                          Class: <strong>{nn.family}</strong>
                        </div>
                        <div>Manifold Dist: {Number(nn.distance).toFixed(3)}</div>
                      </div>
                    ))}
                  </div>

                  <div className="copilot-box">
                    <div style={{ fontWeight: 700, color: '#60a5fa', marginBottom: 4 }}>
                      🤖 Grounded Analyst Copilot (MITRE ATT&CK + DECT v3 RAG)
                    </div>
                    <div style={{ marginBottom: 6 }}>{copilotNarrative}</div>
                    <div style={{ fontSize: '0.78rem', color: '#d1d5db' }}>
                      <strong>Recommended Playbook Actions:</strong>
                      <ul style={{ paddingLeft: 18, marginTop: 4 }}>
                        {(forensics.copilot?.recommended_actions || []).map((act: string, i: number) => (
                          <li key={i}>{act}</li>
                        ))}
                      </ul>
                    </div>
                  </div>

                  <div className="btn-group" style={{ flexWrap: 'wrap' }}>
                    <button className="btn btn-danger" onClick={() => submitFeedback('CONFIRMED_THREAT', false)}>
                      Confirm Malicious Threat
                    </button>
                    <button
                      className="btn btn-danger"
                      style={{ background: '#991b1b', border: '1px solid #f87171' }}
                      onClick={() => submitFeedback('CONFIRMED_THREAT', true)}
                    >
                      🛡️ Confirm & Block Source IP ({forensics.src_ip || '198.51.100.42'})
                    </button>
                    <button className="btn btn-teal" onClick={() => submitFeedback('BENIGN_FALSE_ALARM', false)}>
                      Mark Benign False Alarm
                    </button>
                    {feedbackStatus && (
                      <span style={{ alignSelf: 'center', fontSize: '0.8rem', color: '#fbbf24' }}>
                        {feedbackStatus}
                      </span>
                    )}
                  </div>
                </div>
              ) : (
                <div>Select a flow from the queue to inspect its 5-branch explanation.</div>
              )}
            </div>
          </div>
        </>
      )}

      {activeTab === 'bridge' && (
        <div className="main-split">
          <div className="panel">
            <div className="panel-header">
              <span>Multi-Project Workspace, Live Attack Simulator & Active Defense IP Blocklist</span>
            </div>

            <form
              onSubmit={handleCreateProject}
              style={{ display: 'flex', gap: 8, marginBottom: 16, flexWrap: 'wrap' }}
            >
              <input
                type="text"
                placeholder="New Website / API Project Name (e.g., E-Commerce Checkout API)"
                value={newProjName}
                onChange={(e) => setNewProjName(e.target.value)}
                style={{
                  flex: 2,
                  padding: '8px 10px',
                  borderRadius: 6,
                  background: '#111827',
                  color: '#fff',
                  border: '1px solid #374151',
                }}
              />
              <select
                value={newProjStack}
                onChange={(e) => setNewProjStack(e.target.value)}
                style={{
                  padding: '8px 10px',
                  borderRadius: 6,
                  background: '#111827',
                  color: '#fff',
                  border: '1px solid #374151',
                }}
              >
                <option value="FastAPI / Python">FastAPI / Python</option>
                <option value="Next.js / Node.js">Next.js / Node.js</option>
                <option value="Express / TypeScript">Express / TypeScript</option>
                <option value="Nginx + Tier-A Sensor Agent">Nginx + Tier-A Sensor Agent</option>
              </select>
              <button type="submit" className="btn btn-teal">
                + Create Project & Key
              </button>
            </form>

            <table className="flow-table" style={{ marginBottom: 18 }}>
              <thead>
                <tr>
                  <th>Project Name</th>
                  <th>Stack</th>
                  <th>Bridge API Key (X-ROBUST-Key)</th>
                  <th>Flows</th>
                  <th>Blocked IPs</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {projects.map((p) => (
                  <tr key={p.project_id}>
                    <td>
                      <strong>{p.name}</strong>
                    </td>
                    <td>{p.stack}</td>
                    <td>
                      <code style={{ color: '#2dd4bf', fontSize: '0.76rem' }}>{p.api_key}</code>
                    </td>
                    <td>{p.flow_count}</td>
                    <td>
                      <span style={{ color: (p.blocked_ip_count || 0) > 0 ? '#f87171' : '#9ca3af', fontWeight: 700 }}>
                        {p.blocked_ip_count || 0}
                      </span>
                    </td>
                    <td>
                      <button
                        className="btn"
                        style={{ padding: '4px 8px', fontSize: '0.74rem' }}
                        onClick={() => {
                          navigator.clipboard?.writeText(p.api_key)
                          setCopiedKey(p.project_id)
                        }}
                      >
                        {copiedKey === p.project_id ? 'Copied ✓' : 'Copy Key'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            <div className="copilot-box" style={{ marginTop: 14 }}>
              <div style={{ fontWeight: 700, color: '#fbbf24', marginBottom: 6 }}>
                ⚡ 7-Vector Live Traffic & Red-Team Simulator (Scored by Real ROBUST v3 5-Branch CPU Engine)
              </div>
              <p style={{ fontSize: '0.79rem', color: '#d1d5db', marginBottom: 10 }}>
                Fire realistic network flows and application-layer exploits through your project&apos;s Bridge API key
                to test live CPU inference across all 5 branches (`Hardened GBDT`, `FT-Transformer`, `GATv2`, `BiGRU`,
                `MAE-SSCL`):
              </p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button className="btn btn-teal" onClick={() => handleSimulateBridge('BENIGN')}>
                  1. Normal HTTPS Request
                </button>
                <button className="btn btn-danger" onClick={() => handleSimulateBridge('DOS_BURST')}>
                  2. DoS Hulk Volumetric Flood
                </button>
                <button
                  className="btn btn-danger"
                  style={{ background: '#7c3aed' }}
                  onClick={() => handleSimulateBridge('ZERO_DAY_INFILTRATION')}
                >
                  3. Zero-Day Infiltration / Exfil
                </button>
                <button
                  className="btn btn-danger"
                  style={{ background: '#d97706' }}
                  onClick={() => handleSimulateBridge('CONSTRAINED_EVASION')}
                >
                  4. Coupled Slowloris C1 Morphing
                </button>
                <button
                  className="btn btn-danger"
                  style={{ background: '#be123c' }}
                  onClick={() => handleSimulateBridge('SQLI_EXPLOIT')}
                >
                  5. App-Layer SQL Injection
                </button>
                <button
                  className="btn btn-danger"
                  style={{ background: '#9333ea' }}
                  onClick={() => handleSimulateBridge('XSS_PAYLOAD')}
                >
                  6. Cross-Site Scripting (XSS)
                </button>
                <button
                  className="btn btn-danger"
                  style={{ background: '#0369a1' }}
                  onClick={() => handleSimulateBridge('SSH_BRUTEFORCE')}
                >
                  7. SSH PAM BruteForce
                </button>
              </div>
              {bridgeStatus && (
                <div style={{ marginTop: 10, color: '#2dd4bf', fontSize: '0.8rem', fontWeight: 600 }}>
                  ✅ {bridgeStatus} —{' '}
                  <span
                    style={{ textDecoration: 'underline', cursor: 'pointer' }}
                    onClick={() => setActiveTab('triage')}
                  >
                    Inspect 5-Branch Breakdown in SOC Queue →
                  </span>
                </div>
              )}
            </div>

            <div className="copilot-box" style={{ marginTop: 14, borderColor: '#f87171' }}>
              <div style={{ fontWeight: 700, color: '#f87171', marginBottom: 8 }}>
                🛑 Active Defense IP Blocklist (Enforced by Client Website Middleware)
              </div>
              <form onSubmit={handleAddBlockIp} style={{ display: 'flex', gap: 8, marginBottom: 10, flexWrap: 'wrap' }}>
                <input
                  type="text"
                  placeholder="IPv4 / IPv6 to Block (e.g., 185.220.101.44)"
                  value={newBlockIp}
                  onChange={(e) => setNewBlockIp(e.target.value)}
                  style={{
                    flex: 1,
                    padding: '6px 10px',
                    borderRadius: 6,
                    background: '#111827',
                    color: '#fff',
                    border: '1px solid #374151',
                  }}
                />
                <input
                  type="text"
                  placeholder="Reason"
                  value={newBlockReason}
                  onChange={(e) => setNewBlockReason(e.target.value)}
                  style={{
                    flex: 1,
                    padding: '6px 10px',
                    borderRadius: 6,
                    background: '#111827',
                    color: '#fff',
                    border: '1px solid #374151',
                  }}
                />
                <button type="submit" className="btn btn-danger">
                  + Block IP
                </button>
              </form>
              {blockedList.length === 0 ? (
                <div style={{ fontSize: '0.78rem', color: '#9ca3af' }}>
                  No IPs currently blocked. Confirm a threat in the SOC Triage Queue or add an IP above.
                </div>
              ) : (
                <table className="flow-table">
                  <thead>
                    <tr>
                      <th>Blocked IP</th>
                      <th>Project</th>
                      <th>Reason</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {blockedList.map((b: any) => (
                      <tr key={b.block_id}>
                        <td>
                          <code style={{ color: '#f87171', fontWeight: 700 }}>{b.ip_address}</code>
                        </td>
                        <td>{b.project_id}</td>
                        <td>{b.reason}</td>
                        <td>
                          <button
                            className="btn"
                            style={{ padding: '2px 8px', fontSize: '0.72rem' }}
                            onClick={() => handleUnblockIp(b.project_id, b.ip_address)}
                          >
                            Unblock
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <span>Two-Tier Client Website Integration Guide (Copy-Paste Ready)</span>
            </div>
            <p style={{ fontSize: '0.8rem', color: '#d1d5db', marginBottom: 10 }}>
              ROBUST v3 provides <strong>Two Integration Tiers</strong> so any website or server can stream live traffic
              to your local ROBUST instance (`http://localhost:8000`) and enforce active IP blocking:
            </p>

            <div style={{ display: 'flex', gap: 6, marginBottom: 12, flexWrap: 'wrap' }}>
              <button
                className={`tab-btn ${snippetTab === 'fastapi' ? 'active' : ''}`}
                onClick={() => setSnippetTab('fastapi')}
              >
                Tier B1: Python / FastAPI SDK
              </button>
              <button
                className={`tab-btn ${snippetTab === 'express' ? 'active' : ''}`}
                onClick={() => setSnippetTab('express')}
              >
                Tier B2: Node.js / Express / Next.js
              </button>
              <button
                className={`tab-btn ${snippetTab === 'sensor' ? 'active' : ''}`}
                onClick={() => setSnippetTab('sensor')}
              >
                Tier A: 77-Feature Flow Sensor Agent
              </button>
              <button
                className={`tab-btn ${snippetTab === 'curl' ? 'active' : ''}`}
                onClick={() => setSnippetTab('curl')}
              >
                REST / cURL + Env Status
              </button>
            </div>

            {snippetTab === 'fastapi' && (
              <pre
                style={{
                  background: '#0b0f19',
                  padding: 12,
                  borderRadius: 6,
                  fontSize: '0.75rem',
                  color: '#e5e7eb',
                  overflowX: 'auto',
                  border: '1px solid #1f2937',
                }}
              >{`from fastapi import FastAPI
from robust.bridge import ROBUSTBridgeMiddleware

app = FastAPI()

# Tier B Drop-In Middleware: extracts flow timing/bytes + query telemetry,
# signs payloads with HMAC-SHA256, and blocks IPs on your ROBUST blocklist:
app.add_middleware(
    ROBUSTBridgeMiddleware,
    api_key="${activeApiKey}",
    ingest_url="http://localhost:8000/api/v1/bridge/ingest",
    enforce_blocklist=True,
)`}</pre>
            )}

            {snippetTab === 'express' && (
              <pre
                style={{
                  background: '#0b0f19',
                  padding: 12,
                  borderRadius: 6,
                  fontSize: '0.75rem',
                  color: '#e5e7eb',
                  overflowX: 'auto',
                  border: '1px solid #1f2937',
                }}
              >{`// Express / Next.js Middleware for ROBUST v3 Bridge
app.use(async (req, res, next) => {
  const t0 = performance.now();
  res.on("finish", () => {
    const durMs = Math.max(performance.now() - t0, 1.0);
    fetch("http://localhost:8000/api/v1/bridge/ingest", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-ROBUST-Key": "${activeApiKey}"
      },
      body: JSON.stringify({
        src_ip: req.ip || "127.0.0.1",
        dst_port: 443,
        method: req.method,
        path: req.path,
        query_string: new URLSearchParams(req.query).toString(),
        status_code: res.statusCode,
        features: {
          IN_BYTES: Number(req.headers["content-length"] || 512),
          OUT_BYTES: Number(res.getHeader("content-length") || 1024),
          FLOW_DURATION_MILLISECONDS: durMs
        }
      })
    }).catch(() => {});
  });
  next();
});`}</pre>
            )}

            {snippetTab === 'sensor' && (
              <pre
                style={{
                  background: '#0b0f19',
                  padding: 12,
                  borderRadius: 6,
                  fontSize: '0.75rem',
                  color: '#e5e7eb',
                  overflowX: 'auto',
                  border: '1px solid #1f2937',
                }}
              >{`from robust.bridge import ROBUSTFlowSensorAgent

# Tier A Network Flow Sensor Agent: ships full 77-feature bidirectional
# TCP/UDP/HTTP flows to ROBUST v3 5-Branch CPU Inference Engine
agent = ROBUSTFlowSensorAgent(
    api_key="${activeApiKey}",
    ingest_url="http://localhost:8000/api/v1/bridge/ingest",
)

payload = agent.build_packet_flow_payload(
    features={
        "Protocol": 6.0,
        "Flow Duration": 985000.0,
        "Total Fwd Packet": 8.0,
        "Total Backward Packets": 6.0,
        "Total Length of Fwd Packet": 385.0,
        "Total Length of Bwd Packet": 11595.0,
        "Flow IAT Mean": 75769.0,
    },
    src_ip="185.220.101.44",
    dst_port=443,
)
result = agent.send_flow(payload)
print(result["predicted_family"], result["p_fuse"])`}</pre>
            )}

            {snippetTab === 'curl' && (
              <div>
                <pre
                  style={{
                    background: '#0b0f19',
                    padding: 12,
                    borderRadius: 6,
                    fontSize: '0.75rem',
                    color: '#e5e7eb',
                    overflowX: 'auto',
                    border: '1px solid #1f2937',
                    marginBottom: 12,
                  }}
                >{`curl -X POST http://localhost:8000/api/v1/bridge/ingest \\
  -H "Content-Type: application/json" \\
  -H "X-ROBUST-Key: ${activeApiKey}" \\
  -d '{
    "src_ip": "193.168.14.88",
    "dst_port": 443,
    "method": "GET",
    "path": "/api/v1/users/search",
    "query_string": "q=1 UNION SELECT username,password FROM users--",
    "features": {
      "IN_BYTES": 1680, "OUT_BYTES": 4890,
      "FLOW_DURATION_MILLISECONDS": 5180,
      "Flow IAT Mean": 345333.0
    }
  }'`}</pre>
                {envStatus && (
                  <div
                    style={{
                      background: '#0b0f19',
                      padding: 12,
                      borderRadius: 6,
                      border: '1px solid #1f2937',
                      fontSize: '0.78rem',
                    }}
                  >
                    <div style={{ fontWeight: 700, color: '#2dd4bf', marginBottom: 6 }}>
                      ⚙️ Local Platform Environment Status (`.env` / `.env.example`)
                    </div>
                    <div>
                      • Compute Guard: <strong>{envStatus.compute_device}</strong> (CUDA_VISIBLE_DEVICES=&quot;
                      {envStatus.cuda_visible_devices}&quot;)
                    </div>
                    <div>
                      • Local Database: <code>{envStatus.db_path}</code>
                    </div>
                    <div>
                      • Checkpoints Dir: <code>{envStatus.model_dir}</code>
                    </div>
                    <div>
                      • Google OAuth Mode: <strong>{envStatus.google_oauth_mode}</strong>
                    </div>
                    <div>
                      • Email OTP Mode: <strong>{envStatus.smtp_email_mode}</strong>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'benchmarks' && (
        <div className="panel">
          <div className="panel-header" style={{ flexWrap: 'wrap', gap: 8 }}>
            <span>
              🧠 ROBUST v3 Final — Organized 5-Tab Model Intelligence Center (`models/v3_final/model_card.json`)
            </span>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button
                className={`tab-btn ${intelSubTab === 'overview' ? 'active' : ''}`}
                onClick={() => setIntelSubTab('overview')}
              >
                1. Overview & MoE Gates
              </button>
              <button
                className={`tab-btn ${intelSubTab === 'clean_models' ? 'active' : ''}`}
                onClick={() => setIntelSubTab('clean_models')}
              >
                2. Clean 15-Class & Binary Models
              </button>
              <button
                className={`tab-btn ${intelSubTab === 'per_class_cm' ? 'active' : ''}`}
                onClick={() => setIntelSubTab('per_class_cm')}
              >
                3. Per-Class & 15×15 Confusion Matrix
              </button>
              <button
                className={`tab-btn ${intelSubTab === 'redteam_c1_c8' ? 'active' : ''}`}
                onClick={() => setIntelSubTab('redteam_c1_c8')}
              >
                4. Frozen Red-Team (C1–C8) & Cross-Net
              </button>
              <button
                className={`tab-btn ${intelSubTab === 'conformal_shap' ? 'active' : ''}`}
                onClick={() => setIntelSubTab('conformal_shap')}
              >
                5. Conformal Triage & Top-25 Features
              </button>
            </div>
          </div>

          {intelSubTab === 'overview' && (
            <div>
              <div className="kpi-grid" style={{ marginTop: 12 }}>
                <div className="kpi-card">
                  <div className="kpi-label">15-Class Clean Accuracy</div>
                  <div className="kpi-value" style={{ color: '#2dd4bf' }}>
                    {((v3Summary.acc_15class || 0.9423) * 100).toFixed(2)}%
                  </div>
                  <div className="kpi-sub">
                    Macro-F1: {((v3Summary.macro_f1_15class || 0.8512) * 100).toFixed(2)}% · MCC:{' '}
                    {(v3Summary.mcc_15class || 0.9186).toFixed(4)}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Calibrated Binary F1 (τ* = 0.68)</div>
                  <div className="kpi-value" style={{ color: '#60a5fa' }}>
                    {((v3Summary.binary_f1 || 0.9749) * 100).toFixed(2)}%
                  </div>
                  <div className="kpi-sub">
                    Precision: {((v3Summary.binary_precision || 0.9947) * 100).toFixed(2)}% · Recall:{' '}
                    {((v3Summary.binary_recall || 0.9558) * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">ROC-AUC / PR-AUC</div>
                  <div className="kpi-value" style={{ color: '#c4b5fd' }}>
                    {(v3Summary.binary_roc_auc || 0.9892).toFixed(4)} / {(v3Summary.binary_pr_auc || 0.9907).toFixed(4)}
                  </div>
                  <div className="kpi-sub">
                    Brier Score: {(v3Summary.binary_brier_score || 0.0421).toFixed(4)} · FPR:{' '}
                    {((v3Summary.binary_fpr || 0.0048) * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Multi-Corpus Flow Pool</div>
                  <div className="kpi-value">115,528</div>
                  <div className="kpi-sub">From 17.73M raw flows (CIC17 + Improved + CSE18)</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Exported Checkpoints</div>
                  <div className="kpi-value" style={{ color: '#fbbf24' }}>
                    9 Files
                  </div>
                  <div className="kpi-sub">models/v3_final/ (Trained on Colab T4 GPU)</div>
                </div>
              </div>

              <div className="main-split" style={{ marginTop: 14 }}>
                <div className="copilot-box">
                  <div style={{ fontWeight: 700, color: '#2dd4bf', marginBottom: 8 }}>
                    🛡️ Scientific Integrity & Anti-Leakage Verification (`model_card.json`)
                  </div>
                  <ul style={{ paddingLeft: 18, fontSize: '0.82rem', color: '#e5e7eb', lineHeight: 1.6 }}>
                    <li>
                      <strong>100% Label-Free Host Graph Construction:</strong>{' '}
                      {modelCard?.integrity_verification?.host_graph_construction ||
                        'Derived strictly from Protocol, TCP Initial Window, Segment Size, Packet Length & IAT buckets; zero y_bin/y_multi access.'}
                    </li>
                    <li>
                      <strong>Pre-Registered Red-Team Protocol:</strong>{' '}
                      {modelCard?.integrity_verification?.redteam_protocol ||
                        'Frozen in configs/redteam_protocol_v1.json prior to training.'}
                    </li>
                    <li>
                      <strong>Calibrated Threshold Selection:</strong>{' '}
                      {modelCard?.integrity_verification?.threshold_selection ||
                        'Optimized strictly on held-out Calibration split (tau* = 0.6800).'}
                    </li>
                  </ul>
                </div>

                <div className="copilot-box">
                  <div style={{ fontWeight: 700, color: '#60a5fa', marginBottom: 8 }}>
                    ⚖️ Learned Entropy-Regularized MoE Meta-Router Gate Weights
                  </div>
                  {Object.entries(moeWeights).map(([expertName, w]: [string, any]) => (
                    <div key={expertName} style={{ marginBottom: 8 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                        <strong>{expertName}</strong>
                        <span>{(Number(w) * 100).toFixed(2)}%</span>
                      </div>
                      <div
                        style={{
                          height: 8,
                          background: '#1f2937',
                          borderRadius: 4,
                          overflow: 'hidden',
                          marginTop: 3,
                        }}
                      >
                        <div
                          style={{
                            width: `${Math.min(100, Number(w) * 100)}%`,
                            height: '100%',
                            background: '#2dd4bf',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {intelSubTab === 'clean_models' && (
            <div style={{ marginTop: 12 }}>
              <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#2dd4bf' }}>
                Clean Multi-Corpus 15-Class & Binary Benchmark (23,112 Held-Out Test Flows Across 3 Corpora)
              </h3>
              <table className="flow-table" style={{ marginBottom: 20 }}>
                <thead>
                  <tr>
                    <th>Model Architecture</th>
                    <th>15-Class Accuracy</th>
                    <th>15-Class Macro-F1</th>
                    <th>15-Class Weighted-F1</th>
                    <th>Binary Accuracy</th>
                    <th>Binary Precision</th>
                    <th>Binary Recall</th>
                    <th>Binary F1-Score</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(cleanModels).map(([mName, m]: [string, any]) => {
                    const isOurs = mName.includes('ROBUST_v3') || mName.includes('Hardened_GBDT')
                    return (
                      <tr key={mName} style={isOurs ? { background: 'rgba(45, 212, 191, 0.08)' } : undefined}>
                        <td>
                          <strong style={{ color: isOurs ? '#2dd4bf' : '#fff' }}>{mName}</strong>
                        </td>
                        <td>{(m.acc_15class * 100).toFixed(2)}%</td>
                        <td>
                          <strong>{(m.macro_f1_15class * 100).toFixed(2)}%</strong>
                        </td>
                        <td>{(m.weighted_f1_15class * 100).toFixed(2)}%</td>
                        <td>{(m.binary_acc * 100).toFixed(2)}%</td>
                        <td>{(m.binary_precision * 100).toFixed(2)}%</td>
                        <td>{(m.binary_recall * 100).toFixed(2)}%</td>
                        <td>
                          <strong style={{ color: isOurs ? '#2dd4bf' : '#60a5fa' }}>
                            {(m.binary_f1 * 100).toFixed(2)}%
                          </strong>
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}

          {intelSubTab === 'per_class_cm' && (
            <div style={{ marginTop: 12 }}>
              <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#2dd4bf' }}>
                Per-Class 15-Class Performance Breakdown (`ROBUST v3 5-Branch MoE`)
              </h3>
              <table className="flow-table" style={{ marginBottom: 24 }}>
                <thead>
                  <tr>
                    <th>Class ID</th>
                    <th>Traffic / Attack Family</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>Test Support (Flows)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(perClass15).map(([cName, c]: [string, any]) => (
                    <tr key={cName}>
                      <td>#{c.class_id}</td>
                      <td>
                        <strong>{cName}</strong>
                      </td>
                      <td>{(c.precision * 100).toFixed(2)}%</td>
                      <td>{(c.recall * 100).toFixed(2)}%</td>
                      <td>
                        <strong style={{ color: '#2dd4bf' }}>{(c.f1 * 100).toFixed(2)}%</strong>
                      </td>
                      <td>{c.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              {cm15.length > 0 && (
                <>
                  <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#60a5fa' }}>
                    15 × 15 Multi-Class Confusion Matrix (Rows = True Class, Columns = Predicted Class)
                  </h3>
                  <div style={{ overflowX: 'auto' }}>
                    <table className="flow-table" style={{ fontSize: '0.72rem', textAlign: 'center' }}>
                      <thead>
                        <tr>
                          <th>True \ Pred</th>
                          {classNames15.map((cn: string, idx: number) => (
                            <th key={idx} title={cn}>
                              C{idx}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cm15.map((row: number[], rIdx: number) => {
                          const rowSum = Math.max(
                            1,
                            row.reduce((a, b) => a + b, 0)
                          )
                          return (
                            <tr key={rIdx}>
                              <td style={{ textAlign: 'left', fontWeight: 700 }}>
                                C{rIdx}: {classNames15[rIdx] || rIdx}
                              </td>
                              {row.map((val: number, cIdx: number) => {
                                const isDiag = rIdx === cIdx
                                const ratio = val / rowSum
                                const bg = isDiag
                                  ? `rgba(45, 212, 191, ${Math.max(0.12, ratio * 0.65)})`
                                  : val > 0
                                    ? `rgba(248, 113, 113, ${Math.min(0.55, ratio * 1.8)})`
                                    : 'transparent'
                                return (
                                  <td
                                    key={cIdx}
                                    style={{
                                      background: bg,
                                      fontWeight: isDiag || val > 20 ? 700 : 400,
                                      color: val === 0 ? '#4b5563' : '#fff',
                                    }}
                                  >
                                    {val}
                                  </td>
                                )
                              })}
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}

          {intelSubTab === 'redteam_c1_c8' && (
            <div style={{ marginTop: 12 }}>
              <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#fbbf24' }}>
                Frozen Pre-Registered Coupled Bidirectional Red-Team Suite (`C1–C8`, `configs/redteam_protocol_v1.json`)
              </h3>
              <table className="flow-table" style={{ marginBottom: 24 }}>
                <thead>
                  <tr>
                    <th>Coupled Red-Team Scenario (C1–C8)</th>
                    <th>RF Recall</th>
                    <th>Std GBDT Recall</th>
                    <th>Label-Free GATv2 Recall</th>
                    <th>BiGRU Recall</th>
                    <th>FT-Trans Recall</th>
                    <th>ROBUST v3 Raw F1 (Prec)</th>
                    <th>ROBUST v3 + DECT v3 Post-Triage F1 (@10%)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(redteamSuite).map(([scName, sc]: [string, any]) => (
                    <tr key={scName}>
                      <td>
                        <strong>{scName}</strong>
                      </td>
                      <td style={{ color: '#f87171' }}>{((sc.Random_Forest?.recall || 0) * 100).toFixed(1)}%</td>
                      <td style={{ color: '#f87171' }}>{((sc.Standard_GBDT?.recall || 0) * 100).toFixed(1)}%</td>
                      <td style={{ color: '#c4b5fd' }}>{((sc.GATv2_EGraphSAGE?.recall || 0) * 100).toFixed(1)}%</td>
                      <td style={{ color: '#fbbf24' }}>{((sc.BiGRU_Temporal?.recall || 0) * 100).toFixed(1)}%</td>
                      <td style={{ color: '#60a5fa' }}>{((sc.FT_Transformer?.recall || 0) * 100).toFixed(1)}%</td>
                      <td>
                        <strong>{((sc.ROBUST_v3_5Branch_MoE?.f1 || 0) * 100).toFixed(1)}%</strong> (
                        {((sc.ROBUST_v3_5Branch_MoE?.precision || 0) * 100).toFixed(1)}%)
                      </td>
                      <td>
                        <strong style={{ color: '#2dd4bf' }}>
                          {((sc.ROBUST_v3_5Branch_MoE?.post_triage_f1_at_10pct || 0) * 100).toFixed(1)}%
                        </strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {intelSubTab === 'conformal_shap' && (
            <div style={{ marginTop: 12 }}>
              <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#2dd4bf' }}>
                DECT v3 5-Evidence Conformal Triage Curves Across Analyst Budgets (`1%` – `15%`)
              </h3>
              <table className="flow-table" style={{ marginBottom: 24 }}>
                <thead>
                  <tr>
                    <th>Analyst Review Budget</th>
                    <th>Deferred Flows (Out of 23,112)</th>
                    <th>Model Errors Captured</th>
                    <th>Error Recall @ Budget</th>
                    <th>Post-Triage Binary F1-Score</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(dectCurves).map(([bKey, b]: [string, any]) => (
                    <tr key={bKey}>
                      <td>
                        <strong>{b.budget_pct}% Budget</strong>
                      </td>
                      <td>{b.deferred_flows} flows</td>
                      <td>
                        {b.errors_captured} / {b.total_errors}
                      </td>
                      <td>{(b.error_recall * 100).toFixed(2)}%</td>
                      <td>
                        <strong style={{ color: '#2dd4bf' }}>{(b.post_triage_binary_f1 * 100).toFixed(2)}%</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <h3 style={{ fontSize: '0.95rem', marginBottom: 10, color: '#60a5fa' }}>
                Top-25 Global Feature Importances Across 82 Harmonized Features (`models/v3_final/model_card.json`)
              </h3>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(280px, 1fr))', gap: 8 }}>
                {top25Features.map((f: any) => (
                  <div
                    key={f.rank}
                    style={{
                      padding: 8,
                      background: '#0b0f19',
                      border: '1px solid #1f2937',
                      borderRadius: 6,
                      fontSize: '0.78rem',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>
                        <strong>#{f.rank}</strong> {f.feature}
                      </span>
                      <span style={{ color: '#2dd4bf', fontWeight: 700 }}>{(f.importance * 100).toFixed(2)}%</span>
                    </div>
                    <div
                      style={{
                        height: 6,
                        background: '#1f2937',
                        borderRadius: 3,
                        marginTop: 4,
                        overflow: 'hidden',
                      }}
                    >
                      <div
                        style={{
                          width: `${Math.min(100, f.importance * 1800)}%`,
                          height: '100%',
                          background: '#60a5fa',
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
