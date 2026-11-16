import React, { useEffect, useState } from 'react'
import FounderLabView from './FounderLabView'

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
  expert_probs?: Record<string, number>
}

interface ProjectItem {
  project_id: string
  user_id: string
  name: string
  stack: string
  environment: string
  api_key: string
  protection_mode?: string
  flow_count: number
  blocked_ip_count?: number
}

interface GuardAgentItem {
  agent_id: string
  project_id: string
  hostname: string
  agent_type: string
  stack: string
  version: string
  protection_mode: string
  rps: number
  latency_ms: number
  blocked_hits: number
  status: string
  last_heartbeat: string
}

interface UserProfile {
  user_id: string
  email: string
  name: string
  auth_provider: string
  is_verified: boolean
}

const BRAND_LOGOS: Record<string, { name: string; src: string; tag: string }> = {
  acid: {
    name: 'Concept D // Overrrides Acid-Lime',
    src: '/brand/logo_acid.jpg',
    tag: 'OVERRRIDES EDITION',
  },
  shield: {
    name: 'Concept A // Guardian Shield',
    src: '/brand/logo_shield.jpg',
    tag: 'CYBER SHIELD',
  },
  aperture: {
    name: 'Concept B // Sentinel Eye',
    src: '/brand/logo_aperture.jpg',
    tag: '5-BRANCH IRIS',
  },
  monogram: {
    name: 'Concept C // Fortress R',
    src: '/brand/logo_monogram.jpg',
    tag: 'MONOGRAM',
  },
}

export default function App() {
  // Top-level application view: 'console' | 'landing' | 'onboarding' | 'founder'
  const [appView, setAppView] = useState<'console' | 'landing' | 'onboarding' | 'founder'>('console')
  const [consolePage, setConsolePage] = useState<
    'overview' | 'traffic' | 'threats' | 'bouncers' | 'connect' | 'engine'
  >('overview')
  const [engineTab, setEngineTab] = useState<
    'overview' | 'clean_models' | 'per_class_cm' | 'redteam_c1_c8' | 'conformal_shap'
  >('overview')
  const [logoKey, setLogoKey] = useState<'acid' | 'shield' | 'aperture' | 'monogram'>('acid')

  // Core data state
  const [projects, setProjects] = useState<ProjectItem[]>([])
  const [activeProjectId, setActiveProjectId] = useState<string>('proj_default')
  const [protectionMode, setProtectionMode] = useState<'ENFORCE' | 'MONITOR'>('ENFORCE')
  const [guardAgents, setGuardAgents] = useState<GuardAgentItem[]>([])
  const [decisionsStream, setDecisionsStream] = useState<any>(null)
  const [blockedList, setBlockedList] = useState<any[]>([])

  // Triage & live stream state
  const [budgetPct, setBudgetPct] = useState<number>(10)
  const [scenarioFilter, setScenarioFilter] = useState<string>('ALL')
  const [trafficFilter, setTrafficFilter] = useState<'ALL' | 'THREATS' | 'SQLI_XSS' | 'BENIGN'>('ALL')
  const [streamPaused, setStreamPaused] = useState<boolean>(false)
  const [queueData, setQueueData] = useState<any>(null)
  const [selectedFlowId, setSelectedFlowId] = useState<number | null>(null)
  const [forensics, setForensics] = useState<any>(null)
  const [modelCard, setModelCard] = useState<any>(null)
  const [envStatus, setEnvStatus] = useState<any>(null)
  const [statusBanner, setStatusBanner] = useState<string>('')

  // End-to-End 3-Step Client Backend Guard Simulator state
  const [demoLoopResult, setDemoLoopResult] = useState<any>(null)
  const [demoLoopRunning, setDemoLoopRunning] = useState<boolean>(false)
  const [simRunning, setSimRunning] = useState<boolean>(false)

  // Onboarding Wizard state
  const [onboardStep, setOnboardStep] = useState<1 | 2 | 3 | 4>(1)
  const [newProjName, setNewProjName] = useState<string>('Acme FinTech Production API')
  const [newProjEnv, setNewProjEnv] = useState<string>('Production')
  const [selectedStack, setSelectedStack] = useState<
    'fastapi' | 'express' | 'sensor' | 'nginx' | 'demo_app'
  >('fastapi')
  const [heartbeatVerified, setHeartbeatVerified] = useState<boolean>(false)

  // Manual Ban state
  const [manualBanIp, setManualBanIp] = useState<string>('')
  const [manualBanReason, setManualBanReason] = useState<string>('Manual SOC Ban via Guard Console')

  // SaaS Auth Modal state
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

  const activeProject =
    projects.find((p) => p.project_id === activeProjectId) ||
    projects[0] || {
      project_id: 'proj_default',
      user_id: 'usr_demo',
      name: 'Core Production Gateway (CIC + NetFlow-v2)',
      stack: 'FastAPI + Envoy Bridge',
      environment: 'Production',
      api_key: 'rbst_live_demo_9f8a7b6c5d4e3f2a1b0c',
      protection_mode: 'ENFORCE',
      flow_count: 150,
      blocked_ip_count: 0,
    }

  const fetchProjects = async () => {
    try {
      const r = await fetch(`/api/projects?user_id=${encodeURIComponent(user.user_id)}`)
      const d = await r.json()
      const list = d.projects || []
      setProjects(list)
      const curr = list.find((p: ProjectItem) => p.project_id === activeProjectId) || list[0]
      if (curr?.protection_mode) {
        setProtectionMode(curr.protection_mode === 'MONITOR' ? 'MONITOR' : 'ENFORCE')
      }
    } catch (e) {
      console.error(e)
    }
  }

  const fetchGuardAgentsAndDecisions = async () => {
    try {
      const [agRes, decRes, blkRes] = await Promise.all([
        fetch(`/api/v1/guard/agents?project_id=${encodeURIComponent(activeProjectId)}`),
        fetch(`/api/v1/guard/decisions/stream?project_id=${encodeURIComponent(activeProjectId)}`),
        fetch(`/api/v1/bridge/blocklist?project_id=${encodeURIComponent(activeProjectId)}`),
      ])
      const agData = await agRes.json()
      const decData = await decRes.json()
      const blkData = await blkRes.json()
      setGuardAgents(agData.agents || [])
      if (agData.protection_mode) {
        setProtectionMode(agData.protection_mode === 'MONITOR' ? 'MONITOR' : 'ENFORCE')
      }
      setDecisionsStream(decData)
      setBlockedList(blkData.records || [])
    } catch (e) {
      console.error(e)
    }
  }

  const fetchQueue = async () => {
    if (streamPaused) return
    try {
      const r = await fetch(
        `/api/triage-queue?budget_pct=${budgetPct}&scenario=${scenarioFilter}&sort_by=p_fuse&project_id=ALL`
      )
      const d = await r.json()
      setQueueData(d)
      if (d.flows && d.flows.length > 0 && selectedFlowId === null) {
        setSelectedFlowId(d.flows[0].flow_id)
      }
    } catch (e) {
      console.error(e)
    }
  }

  useEffect(() => {
    fetchProjects()
    fetchGuardAgentsAndDecisions()
    fetch('/api/model-card')
      .then((r) => r.json())
      .then(setModelCard)
      .catch(console.error)
    fetch('/api/env-status')
      .then((r) => r.json())
      .then(setEnvStatus)
      .catch(console.error)
  }, [user.user_id, activeProjectId])

  useEffect(() => {
    fetchQueue()
  }, [budgetPct, scenarioFilter, streamPaused])

  useEffect(() => {
    if (selectedFlowId !== null) {
      fetch(`/api/flow/${selectedFlowId}`)
        .then((r) => r.json())
        .then(setForensics)
        .catch(console.error)
    }
  }, [selectedFlowId])

  const handleToggleProtectionMode = async (nextMode: 'ENFORCE' | 'MONITOR') => {
    setProtectionMode(nextMode)
    await fetch('/api/v1/guard/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: activeProject.project_id, protection_mode: nextMode }),
    })
    setStatusBanner(
      nextMode === 'ENFORCE'
        ? 'GUARD MODE: AUTO-ENFORCE ACTIVE — High-confidence attacks are automatically added to Bouncer 403 blocklist.'
        : 'GUARD MODE: MONITOR ONLY — Attacks are scored and logged without blocking client requests.'
    )
    fetchGuardAgentsAndDecisions()
  }

  const handleRun3StepGuardLoop = async () => {
    setDemoLoopRunning(true)
    setStatusBanner('Executing 3-Step Live Customer Backend Guard Loop...')
    try {
      const res = await fetch('/api/v1/guard/demo-attack-loop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: activeProject.project_id,
          attacker_ip: '198.51.100.77',
          attack_type: 'SQLI_EXPLOIT',
        }),
      })
      const data = await res.json()
      setDemoLoopResult(data)
      setHeartbeatVerified(true)
      const step2Flow = data.steps?.[1]?.flow_id
      if (step2Flow) setSelectedFlowId(step2Flow)
      setStatusBanner(
        `3-Step Guard Loop Verified: Attacker IP ${data.attacker_ip} detected by ROBUST v3 (p=${data.steps?.[1]?.prob_attack}) & blocked with HTTP 403 at Bouncer Edge!`
      )
      await fetchGuardAgentsAndDecisions()
      await fetchQueue()
      await fetchProjects()
    } finally {
      setDemoLoopRunning(false)
    }
  }

  const handleSimulateAttack = async (attackType: string) => {
    setSimRunning(true)
    try {
      const res = await fetch('/api/v1/bridge/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: activeProject.project_id,
          attack_type: attackType,
        }),
      })
      const data = await res.json()
      setSelectedFlowId(data.flow_id)
      setStatusBanner(
        `Injected ${attackType} (${data.src_ip || 'live'}) -> Verdict: ${data.predicted_family} (P=${(
          data.prob_attack * 100
        ).toFixed(1)}%)${data.auto_banned ? ' [AUTO-BANNED ON BOUNCER STREAM]' : ''}`
      )
      await fetchGuardAgentsAndDecisions()
      await fetchQueue()
      await fetchProjects()
    } finally {
      setSimRunning(false)
    }
  }

  const handleSendAgentHeartbeat = async () => {
    const res = await fetch('/api/v1/guard/heartbeat', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-ROBUST-Key': activeProject.api_key,
      },
      body: JSON.stringify({
        project_id: activeProject.project_id,
        hostname: `${activeProject.name.toLowerCase().replace(/[^a-z0-9]/g, '-').slice(0, 18)}-node01.local`,
        agent_type:
          selectedStack === 'sensor'
            ? 'packet_sensor'
            : selectedStack === 'nginx'
            ? 'gateway_bouncer'
            : 'sdk_middleware',
        stack: activeProject.stack,
        version: '3.0.0',
        rps: Number((95 + Math.random() * 80).toFixed(1)),
        latency_ms: Number((0.11 + Math.random() * 0.09).toFixed(2)),
        blocked_hits_delta: 1,
      }),
    })
    const data = await res.json()
    setHeartbeatVerified(true)
    setStatusBanner(
      `Heartbeat ACK from ${data.agent?.hostname} — Mode: ${data.protection_mode} (${data.active_decisions_count} active bouncer rules)`
    )
    fetchGuardAgentsAndDecisions()
  }

  const handleManualBanIp = async (ipToBan?: string, customReason?: string) => {
    const targetIp = (ipToBan ?? manualBanIp).trim()
    if (!targetIp) return
    await fetch('/api/v1/bridge/blocklist', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        project_id: activeProject.project_id,
        ip_address: targetIp,
        reason: customReason || manualBanReason,
        blocked_by: user.name,
      }),
    })
    setManualBanIp('')
    setStatusBanner(`Added ${targetIp} to active Bouncer Decision Stream (${activeProject.name}).`)
    fetchGuardAgentsAndDecisions()
    fetchProjects()
  }

  const handleUnbanIp = async (ip: string, projId?: string) => {
    await fetch(
      `/api/v1/bridge/blocklist?project_id=${encodeURIComponent(
        projId || activeProject.project_id
      )}&ip_address=${encodeURIComponent(ip)}`,
      { method: 'DELETE' }
    )
    setStatusBanner(`Revoked Bouncer Ban for ${ip}. Client backend middleware will allow traffic on next sync.`)
    fetchGuardAgentsAndDecisions()
    fetchProjects()
  }

  const handleAnalystDisposition = async (disposition: string, blockIp = false) => {
    if (!selectedFlowId) return
    const res = await fetch(`/api/flow/${selectedFlowId}/feedback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        disposition,
        notes: 'Disposition recorded via Overrrides Guard Console',
        block_src_ip: blockIp,
      }),
    })
    const data = await res.json()
    setStatusBanner(
      `Flow #${selectedFlowId} marked ${disposition}${
        data.blocked_ip ? ` & IP ${data.blocked_ip.ip_address} added to Bouncer Blocklist` : ''
      }`
    )
    fetchQueue()
    fetchGuardAgentsAndDecisions()
  }

  const handleCreateOnboardingProject = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!newProjName.trim()) return
    const stackLabel =
      selectedStack === 'fastapi'
        ? 'FastAPI / Python Guard SDK'
        : selectedStack === 'express'
        ? 'Node.js / Express Guard SDK'
        : selectedStack === 'sensor'
        ? 'Linux / Docker 77-Feature Packet Sensor'
        : selectedStack === 'nginx'
        ? 'NGINX / Envoy Bouncer'
        : 'Standalone FastAPI Demo Client'
    const res = await fetch('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: user.user_id,
        name: newProjName.trim(),
        stack: stackLabel,
        environment: newProjEnv,
      }),
    })
    const data = await res.json()
    if (data.project) {
      await fetchProjects()
      setActiveProjectId(data.project.project_id)
      setOnboardStep(2)
    }
  }

  // Auth handlers
  const handleGoogleSignIn = async () => {
    const res = await fetch('/api/auth/google', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: authEmail || 'founder@robust-guard.ai',
        name: authName || 'Bishal (Google Verified)',
        google_id_token: 'google_oauth_verified_token',
      }),
    })
    const data = await res.json()
    if (res.ok) {
      setUser(data.user)
      await fetchProjects()
      setShowAuthModal(false)
      setStatusBanner(`Signed in via Google OAuth as ${data.user.email}`)
    }
  }

  const handleEmailSignup = async (e: React.FormEvent) => {
    e.preventDefault()
    const res = await fetch('/api/auth/signup', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: authEmail,
        name: authName || 'Security Lead',
        password: authPassword,
      }),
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
      setAuthMessage(data.detail || 'Invalid OTP')
      return
    }
    setUser(data.user)
    await fetchProjects()
    setShowAuthModal(false)
    setStatusBanner(`Verified 6-digit OTP & activated workspace for ${data.user.email}`)
  }

  // Preserve 100% of Founder Lab when toggled
  if (appView === 'founder') {
    return <FounderLabView onReturnToGuardConsole={() => setAppView('console')} />
  }

  const allFlows: FlowItem[] = queueData?.flows || []
  const filteredFlows = allFlows.filter((f) => {
    if (trafficFilter === 'THREATS') return f.predicted_label === 1
    if (trafficFilter === 'SQLI_XSS')
      return (
        f.predicted_family.toLowerCase().includes('sql') ||
        f.predicted_family.toLowerCase().includes('xss') ||
        f.evidence_badge.includes('APP_LAYER')
      )
    if (trafficFilter === 'BENIGN') return f.predicted_label === 0
    return true
  })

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

  const totalBlockedHits =
    blockedList.reduce((acc, item) => acc + Number(item.hits_blocked || 1), 0) +
    guardAgents.reduce((acc, ag) => acc + Number(ag.blocked_hits || 0), 0)

  // Code Snippets for the 5 Backend Hook Modes
  const getHookSnippet = (mode: 'fastapi' | 'express' | 'sensor' | 'nginx' | 'demo_app') => {
    if (mode === 'fastapi') {
      return `# 1. Attach ROBUST Guard + Bouncer Middleware to your FastAPI / Starlette Backend
from fastapi import FastAPI
from robust.bridge import ROBUSTBridgeMiddleware

app = FastAPI(title="${activeProject.name}")

app.add_middleware(
    ROBUSTBridgeMiddleware,
    api_key="${activeProject.api_key}",
    ingest_url="http://localhost:8000/api/v1/guard/ingest",
    decisions_url="http://localhost:8000/api/v1/guard/decisions/stream",
    enforce_blocklist=True,       # Auto-blocks banned IPs with HTTP 403 (<0.14ms overhead)
    inline_waf_auto_ban=True,     # Instant edge block on SQLi / XSS / Path Traversal
)`
    }
    if (mode === 'express') {
      return `// 1. Attach ROBUST Guard & Bouncer Hook to any Node.js / Express / Next.js Backend
const ROBUST_KEY = "${activeProject.api_key}";
const ROBUST_URL = "http://localhost:8000";
let bannedIps = new Set();

// Poll CrowdSec/Datadog-style Bouncer Decision Stream every 5s
setInterval(async () => {
  const res = await fetch(\`\${ROBUST_URL}/api/v1/guard/decisions/stream\`, {
    headers: { "X-ROBUST-Key": ROBUST_KEY }
  });
  const data = await res.json();
  bannedIps = new Set(data.blocked_ips || []);
}, 5000);

app.use(async (req, res, next) => {
  const clientIp = req.headers["x-forwarded-for"] || req.socket.remoteAddress;
  if (bannedIps.has(clientIp)) {
    return res.status(403).json({ error: "ROBUST_GUARD_403_BLOCKED", ip: clientIp });
  }
  const t0 = performance.now();
  res.on("finish", () => {
    fetch(\`\${ROBUST_URL}/api/v1/guard/ingest\`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-ROBUST-Key": ROBUST_KEY },
      body: JSON.stringify({
        src_ip: clientIp, dst_port: 443, method: req.method, path: req.path,
        query_string: req.originalUrl.split("?")[1] || "", status_code: res.statusCode,
        features: { "Flow Duration": (performance.now() - t0) * 1000, "Total Fwd Packet": 6 }
      })
    }).catch(() => {});
  });
  next();
});`
    }
    if (mode === 'sensor') {
      return `# 1. Run the 77-Feature Packet Sensor Agent (eBPF / libpcap -> ROBUST v3 5-Branch MoE)
from robust.bridge import ROBUSTFlowSensorAgent
import requests

sensor = ROBUSTFlowSensorAgent(
    api_key="${activeProject.api_key}",
    ingest_url="http://localhost:8000/api/v1/guard/ingest",
)

# Streams full 82-feature bidirectional TCP/UDP packet statistics (IAT, Flags, Subflows, Bulk)
packet_Batch = sensor.build_packet_flow_payload({
    "Protocol": 6.0, "Flow Duration": 985000.0, "Total Fwd Packet": 8.0,
    "Total Backward Packets": 6.0, "Bwd Packet Length Max": 5792.0,
    "Flow IAT Std": 185000.0, "SYN Flag Count": 0.0, "ACK Flag Count": 1.0,
})
requests.post(sensor.ingest_url, json=packet_Batch, headers={"X-ROBUST-Key": sensor.api_key})`
    }
    if (mode === 'nginx') {
      return `# NGINX / Envoy Edge Gateway Bouncer Configuration
# Pulls active IP bans from: GET http://localhost:8000/api/v1/guard/decisions/stream
http {
    lua_shared_dict robust_bouncer_ips 10m;
    server {
        listen 443 ssl;
        location / {
            access_by_lua_block {
                local bouncer = ngx.shared.robust_bouncer_ips
                if bouncer:get(ngx.var.remote_addr) then
                    ngx.status = 403
                    ngx.say('{"error":"ROBUST_BOUNCER_EDGE_BLOCK","ip":"' .. ngx.var.remote_addr .. '"}')
                    return ngx.exit(403)
                end
            }
            proxy_pass http://customer_upstream_backend;
        }
    }
}`
    }
    return `# Run the included Standalone Customer Demo Backend (Acme FinTech API)
# File: demo_client_backend.py (already created in your workspace root)
$env:ROBUST_API_KEY="${activeProject.api_key}"
uvicorn demo_client_backend:customer_app --port 9000

# Test 1: Legitimate request -> 200 OK
curl http://localhost:9000/api/v1/accounts/balance

# Test 2: SQLi Exploit -> Auto-Banned by ROBUST v3 Guard (403 Forbidden)
curl "http://localhost:9000/api/v1/transfer/wire?recipient=' UNION SELECT password FROM users--"`
  }

  return (
    <div className="ovr-canvas">
      {/* ====================================================================
          VIEW 1: OVERRRIDES.COM-STYLED PUBLIC LANDING & LIVE SHOWCASE
         ==================================================================== */}
      {appView === 'landing' && (
        <div style={{ maxWidth: 1480, margin: '0 auto', padding: '20px 28px 64px' }}>
          {/* Floating Cyber-Industrial Pill Navbar */}
          <nav
            className="ovr-cartridge"
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              padding: '12px 20px',
              marginBottom: 32,
              background: 'rgba(10, 10, 10, 0.92)',
              backdropFilter: 'blur(12px)',
              position: 'sticky',
              top: 14,
              zIndex: 40,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <img
                src={BRAND_LOGOS[logoKey].src}
                alt="ROBUST Logo"
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 6,
                  border: '1px solid var(--ovr-acid)',
                  objectFit: 'cover',
                }}
              />
              <div>
                <div
                  style={{
                    fontFamily: 'var(--ovr-mono)',
                    fontWeight: 800,
                    fontSize: '0.95rem',
                    letterSpacing: '0.05em',
                    color: '#fff',
                  }}
                >
                  ROBUST <span style={{ color: 'var(--ovr-acid)' }}>// GUARD v3.0</span>
                </div>
                <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.66rem', color: '#888' }}>
                  5-BRANCH AI BACKEND BOUNCER · CONFORMAL TRIAGE
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <select
                value={logoKey}
                onChange={(e) => setLogoKey(e.target.value as any)}
                style={{
                  background: '#121212',
                  color: 'var(--ovr-acid)',
                  border: '1px solid #333',
                  padding: '7px 10px',
                  borderRadius: 4,
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.72rem',
                }}
                title="Switch Generated Nano Banana Brand Logo Concept"
              >
                <option value="acid">Logo D: Overrrides Acid-Lime</option>
                <option value="shield">Logo A: Guardian Shield</option>
                <option value="aperture">Logo B: Sentinel Aperture</option>
                <option value="monogram">Logo C: Fortress R Monogram</option>
              </select>

              <button className="ovr-btn" onClick={() => setAppView('onboarding')}>
                [ + CONNECT YOUR BACKEND ]
              </button>
              <button className="ovr-btn" onClick={() => setAppView('founder')}>
                [ ⚡ FOUNDER LAB ]
              </button>
              <button className="ovr-btn" onClick={() => setShowAuthModal(true)}>
                [ {user.name.split(' ')[0]} · AUTH ]
              </button>
              <button className="ovr-btn ovr-btn-acid" onClick={() => setAppView('console')}>
                LAUNCH GUARD CONSOLE →
              </button>
            </div>
          </nav>

          {/* Hero Section: Kinetic Stacked Typography + 3D Hardware Guard Cartridge */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1.12fr 0.88fr',
              gap: 28,
              alignItems: 'stretch',
              marginBottom: 36,
            }}
          >
            <div className="ovr-cartridge ovr-crosshair" style={{ padding: '34px 32px' }}>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 18 }}>
                <span className="ovr-mono-tag acid">● SYSTEM ONLINE // 0.14MS EDGE OVERHEAD</span>
                <span className="ovr-mono-tag green">✓ 99.13% BINARY ROC-AUC</span>
                <span className="ovr-mono-tag lavender">CPU-VERIFIED // RTX 3050 PROTECTED</span>
              </div>

              <div className="ovr-display-outline" style={{ fontSize: '3.2rem' }}>
                AUTONOMOUS AI
              </div>
              <div className="ovr-display-solid" style={{ fontSize: '3.35rem', marginBottom: 8 }}>
                BACKEND <span style={{ color: 'var(--ovr-acid)' }}>GUARD.</span>
              </div>
              <div
                style={{
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.84rem',
                  color: 'var(--ovr-green)',
                  marginBottom: 18,
                  letterSpacing: '0.04em',
                }}
              >
                [ IN-APP SDK MIDDLEWARE + 77-FEATURE PACKET SENSOR + CROWDSEC-STYLE 403 BOUNCER ]
              </div>

              <p style={{ color: '#b5b5b5', fontSize: '0.98rem', lineHeight: 1.65, marginBottom: 24 }}>
                Attach a lightweight hook to your existing backend (FastAPI, Express, Go, NGINX, or Linux eBPF).
                Your backend streams live HTTP &amp; 77-feature NetFlow telemetry to our{' '}
                <strong style={{ color: '#fff' }}>5-Branch Multi-Modal AI Control Plane</strong> (Hardened GBDT +
                FT-Transformer + GATv2-EGraphSAGE + BiGRU + MAE-SSCL). When an attack or zero-day anomaly is
                detected, ROBUST pushes an instant ban decision to your backend&apos;s{' '}
                <strong style={{ color: 'var(--ovr-acid)' }}>In-Memory Bouncer</strong>, dropping repeat attacker
                packets with <code style={{ color: 'var(--ovr-crimson)' }}>HTTP 403 Forbidden</code> in{' '}
                <code style={{ color: 'var(--ovr-green)' }}>0.09ms</code>.
              </p>

              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 26 }}>
                <button className="ovr-btn ovr-btn-acid" onClick={() => setAppView('console')}>
                  OPEN CUSTOMER GUARD CONSOLE →
                </button>
                <button className="ovr-btn ovr-btn-green" onClick={handleRun3StepGuardLoop}>
                  {demoLoopRunning ? 'RUNNING 3-STEP GUARD LOOP...' : '▶ TEST 3-STEP CLIENT BACKEND GUARD'}
                </button>
                <button
                  className="ovr-btn"
                  onClick={() => {
                    setOnboardStep(1)
                    setAppView('onboarding')
                  }}
                >
                  4-STEP ONBOARDING WIZARD
                </button>
              </div>

              {/* Mini Hardware Spec Strip */}
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(4, 1fr)',
                  gap: 10,
                  borderTop: '1px solid #222',
                  paddingTop: 18,
                }}
              >
                <div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#777' }}>
                    15-CLASS MACRO F1
                  </div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.25rem', fontWeight: 800, color: 'var(--ovr-acid)' }}>
                    91.90%
                  </div>
                </div>
                <div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#777' }}>
                    COUPLED C1–C8 RECALL
                  </div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.25rem', fontWeight: 800, color: 'var(--ovr-green)' }}>
                    97.45%
                  </div>
                </div>
                <div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#777' }}>
                    CONFORMAL FN RECALL
                  </div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.25rem', fontWeight: 800, color: 'var(--ovr-lavender)' }}>
                    95.58%
                  </div>
                </div>
                <div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#777' }}>
                    BOUNCER DROP LATENCY
                  </div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.25rem', fontWeight: 800, color: '#fff' }}>
                    0.09 ms
                  </div>
                </div>
              </div>
            </div>

            {/* Right Column: Generated 3D Hardware Guard Hero + Interactive Live Guard Loop Output */}
            <div className="ovr-cartridge ovr-cartridge-acid" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="ovr-mono-tag acid">HARDWARE GUARD MODULE // REV 3.0</span>
                <span style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.7rem', color: 'var(--ovr-green)' }}>
                  ● TELEMETRY LINK ACTIVE
                </span>
              </div>
              <img
                src="/brand/hero_guard.jpg"
                alt="ROBUST Hardware Guard Cartridge"
                style={{
                  width: '100%',
                  height: 230,
                  objectFit: 'cover',
                  borderRadius: 4,
                  border: '1px solid #2b2b2b',
                }}
              />

              {/* Live 3-Step Guard Verification Widget */}
              <div
                style={{
                  background: '#070707',
                  border: '1px solid #242424',
                  borderRadius: 4,
                  padding: 14,
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.74rem',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                  <span style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>
                    LIVE CLIENT BACKEND GUARD LOOP (ACME FINTECH API)
                  </span>
                  <button
                    onClick={handleRun3StepGuardLoop}
                    style={{
                      background: 'transparent',
                      border: '1px solid var(--ovr-acid)',
                      color: 'var(--ovr-acid)',
                      padding: '2px 8px',
                      borderRadius: 3,
                      fontFamily: 'var(--ovr-mono)',
                      fontSize: '0.68rem',
                      cursor: 'pointer',
                    }}
                  >
                    [ RE-RUN TEST ]
                  </button>
                </div>
                {demoLoopResult?.steps ? (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {demoLoopResult.steps.map((st: any) => (
                      <div
                        key={st.step}
                        style={{
                          padding: '6px 8px',
                          background: '#0f0f0f',
                          borderLeft: `3px solid ${st.http_status === 200 ? 'var(--ovr-green)' : 'var(--ovr-crimson)'}`,
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                        }}
                      >
                        <div>
                          <span style={{ color: '#888' }}>STEP {st.step}:</span>{' '}
                          <strong style={{ color: '#fff' }}>{st.title}</strong> ({st.client_ip})
                        </div>
                        <span
                          className={`ovr-mono-tag ${st.http_status === 200 ? 'green' : 'crimson'}`}
                        >
                          HTTP {st.http_status} · {st.guard_verdict}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div style={{ color: '#888' }}>
                    Click <strong style={{ color: 'var(--ovr-green)' }}>▶ TEST 3-STEP CLIENT BACKEND GUARD</strong> to
                    fire a legitimate request (200 OK), an SQLi exploit (detected by ROBUST v3 &amp; auto-banned), and a
                    repeat request blocked at the client bouncer with HTTP 403!
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Architectural Diagram: How Our Backend Guards Their Backend */}
          <div className="ovr-cartridge ovr-crosshair" style={{ marginBottom: 32 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
              <div>
                <span className="ovr-mono-tag acid">ARCHITECTURE // BOUNCER + SENSOR + SDK</span>
                <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.5rem', marginTop: 6 }}>
                  HOW ROBUST ATTACHES TO &amp; GUARDS ANY CUSTOMER BACKEND
                </h2>
              </div>
              <button className="ovr-btn ovr-btn-acid" onClick={() => { setConsolePage('connect'); setAppView('console') }}>
                GET INTEGRATION HOOKS →
              </button>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 18 }}>
              <div className="ovr-cartridge" style={{ background: '#080808' }}>
                <div className="ovr-mono-tag green" style={{ marginBottom: 10 }}>
                  STAGE 01 // CUSTOMER BACKEND EDGE
                </div>
                <h3 style={{ fontSize: '1.05rem', marginBottom: 8 }}>
                  In-App Middleware + 77-Feature Packet Sensor
                </h3>
                <p style={{ fontSize: '0.83rem', color: '#999', lineHeight: 1.55 }}>
                  Customer installs <code>ROBUSTBridgeMiddleware</code> (FastAPI/Express/Go) or runs the{' '}
                  <code>robust-agent</code> eBPF/pcap daemon alongside their server. Every request is checked against
                  the local in-memory Bouncer IP set in <strong>0.09ms</strong> before touching business logic.
                </p>
              </div>

              <div className="ovr-cartridge ovr-cartridge-acid" style={{ background: '#080808' }}>
                <div className="ovr-mono-tag acid" style={{ marginBottom: 10 }}>
                  STAGE 02 // ROBUST v3 CENTRAL AI CONTROL PLANE
                </div>
                <h3 style={{ fontSize: '1.05rem', marginBottom: 8 }}>
                  5-Branch Multi-Modal MoE + Conformal DECT v3
                </h3>
                <p style={{ fontSize: '0.83rem', color: '#999', lineHeight: 1.55 }}>
                  Async telemetry batches arrive at <code>POST /api/v1/guard/ingest</code>. Our CPU-optimized 5-branch
                  ensemble scores tabular, graph (GATv2), temporal (BiGRU), and self-supervised (MAE-SSCL) signals and
                  computes 5 conformal p-values + SHAP attributions.
                </p>
              </div>

              <div className="ovr-cartridge" style={{ background: '#080808' }}>
                <div className="ovr-mono-tag crimson" style={{ marginBottom: 10 }}>
                  STAGE 03 // REAL-TIME BOUNCER DECISION STREAM
                </div>
                <h3 style={{ fontSize: '1.05rem', marginBottom: 8 }}>
                  Automated 403 Enforcement &amp; Analyst SOC Loop
                </h3>
                <p style={{ fontSize: '0.83rem', color: '#999', lineHeight: 1.55 }}>
                  When <code>protection_mode == ENFORCE</code> and a threat is verified, ROBUST publishes an immediate
                  ban decision on <code>GET /api/v1/guard/decisions/stream</code>. All connected customer backend nodes
                  cache the ban and drop subsequent attacker requests with <code>403 Forbidden</code>.
                </p>
              </div>
            </div>
          </div>

          {/* Brand Identity Showcase (4 Generated Nano Banana Logo Concepts) */}
          <div className="ovr-cartridge">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <span className="ovr-mono-tag lavender">BRAND IDENTITY // NANO BANANA GENERATED ASSETS</span>
              <span style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#888' }}>
                CLICK ANY CONCEPT TO APPLY ACROSS THE PLATFORM
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 14 }}>
              {Object.entries(BRAND_LOGOS).map(([key, item]) => (
                <div
                  key={key}
                  onClick={() => setLogoKey(key as any)}
                  className={`ovr-cartridge ${logoKey === key ? 'ovr-cartridge-acid' : ''}`}
                  style={{
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: 12,
                    padding: 12,
                    background: '#090909',
                  }}
                >
                  <img
                    src={item.src}
                    alt={item.name}
                    style={{ width: 54, height: 54, borderRadius: 6, objectFit: 'cover' }}
                  />
                  <div>
                    <div className="ovr-mono-tag acid" style={{ fontSize: '0.6rem', marginBottom: 4 }}>
                      {item.tag}
                    </div>
                    <div style={{ fontSize: '0.8rem', fontWeight: 700 }}>{item.name}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ====================================================================
          VIEW 2: 4-STEP SENTRY / DATADOG-STYLE GUIDED ONBOARDING WIZARD
         ==================================================================== */}
      {appView === 'onboarding' && (
        <div style={{ maxWidth: 1080, margin: '0 auto', padding: '32px 24px 64px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 24 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <img
                src={BRAND_LOGOS[logoKey].src}
                alt="ROBUST"
                style={{ width: 36, height: 36, borderRadius: 6, border: '1px solid var(--ovr-acid)' }}
              />
              <div>
                <div style={{ fontFamily: 'var(--ovr-mono)', fontWeight: 800, fontSize: '0.95rem' }}>
                  ROBUST // 4-STEP BACKEND GUARD ONBOARDING WIZARD
                </div>
                <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.7rem', color: '#888' }}>
                  CONNECT ANY EXTERNAL BACKEND TO YOUR ROBUST v3 AI CONTROL PLANE
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 10 }}>
              <button className="ovr-btn" onClick={() => setAppView('landing')}>
                ← LANDING SHOWCASE
              </button>
              <button className="ovr-btn ovr-btn-acid" onClick={() => setAppView('console')}>
                SKIP TO GUARD CONSOLE →
              </button>
            </div>
          </div>

          {/* Step Indicator Pills */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginBottom: 24 }}>
            {[
              { step: 1, label: '01 // CREATE PROJECT' },
              { step: 2, label: '02 // SELECT HOOK STACK' },
              { step: 3, label: '03 // INSTALL GUARD DSN' },
              { step: 4, label: '04 // VERIFY HEARTBEAT' },
            ].map((s) => (
              <div
                key={s.step}
                onClick={() => setOnboardStep(s.step as any)}
                className={`ovr-cartridge ${onboardStep === s.step ? 'ovr-cartridge-acid' : ''}`}
                style={{ cursor: 'pointer', padding: '12px 14px', textAlign: 'center' }}
              >
                <div
                  style={{
                    fontFamily: 'var(--ovr-mono)',
                    fontSize: '0.76rem',
                    fontWeight: 800,
                    color: onboardStep === s.step ? 'var(--ovr-acid)' : '#888',
                  }}
                >
                  {s.label}
                </div>
              </div>
            ))}
          </div>

          {onboardStep === 1 && (
            <div className="ovr-cartridge ovr-cartridge-acid" style={{ padding: 28 }}>
              <span className="ovr-mono-tag acid" style={{ marginBottom: 12 }}>
                STEP 01 // WORKSPACE &amp; PROJECT INITIALIZATION
              </span>
              <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.6rem', marginBottom: 8 }}>
                Name the Backend Service You Want ROBUST to Guard
              </h2>
              <p style={{ color: '#999', fontSize: '0.88rem', marginBottom: 20 }}>
                Each project receives an isolated <code>rbst_live_...</code> Guard API key, its own Bouncer Decision
                Stream (<code>/api/v1/guard/decisions/stream</code>), and independent conformal triage queues.
              </p>
              <form onSubmit={handleCreateOnboardingProject} style={{ display: 'grid', gap: 14, maxWidth: 580 }}>
                <div>
                  <label style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#aaa' }}>
                    CUSTOMER BACKEND SERVICE NAME
                  </label>
                  <input
                    type="text"
                    value={newProjName}
                    onChange={(e) => setNewProjName(e.target.value)}
                    style={{
                      width: '100%',
                      marginTop: 6,
                      padding: '10px 12px',
                      background: '#090909',
                      border: '1px solid #333',
                      color: '#fff',
                      fontFamily: 'var(--ovr-mono)',
                      borderRadius: 4,
                    }}
                  />
                </div>
                <div>
                  <label style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#aaa' }}>
                    DEPLOYMENT ENVIRONMENT
                  </label>
                  <select
                    value={newProjEnv}
                    onChange={(e) => setNewProjEnv(e.target.value)}
                    style={{
                      width: '100%',
                      marginTop: 6,
                      padding: '10px 12px',
                      background: '#090909',
                      border: '1px solid #333',
                      color: '#fff',
                      fontFamily: 'var(--ovr-mono)',
                      borderRadius: 4,
                    }}
                  >
                    <option value="Production">Production (Auto-Guard Enforce)</option>
                    <option value="Staging">Staging (Pre-Flight Validation)</option>
                    <option value="Local Dev">Local Dev (127.0.0.1 Bridge)</option>
                  </select>
                </div>
                <div style={{ display: 'flex', gap: 12, marginTop: 8 }}>
                  <button type="submit" className="ovr-btn ovr-btn-acid">
                    CREATE PROJECT &amp; GENERATE GUARD DSN →
                  </button>
                  <button type="button" className="ovr-btn" onClick={() => setOnboardStep(2)}>
                    USE EXISTING PROJECT ({activeProject.name}) →
                  </button>
                </div>
              </form>
            </div>
          )}

          {onboardStep === 2 && (
            <div className="ovr-cartridge ovr-cartridge-acid" style={{ padding: 28 }}>
              <span className="ovr-mono-tag acid" style={{ marginBottom: 12 }}>
                STEP 02 // PICK YOUR BACKEND HOOK ARCHITECTURE
              </span>
              <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.6rem', marginBottom: 16 }}>
                How Should ROBUST Attach to <span style={{ color: 'var(--ovr-acid)' }}>{activeProject.name}</span>?
              </h2>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 14, marginBottom: 20 }}>
                {[
                  {
                    id: 'fastapi',
                    title: 'FastAPI / Starlette In-App Guard SDK',
                    badge: 'RECOMMENDED · 3 LINES OF CODE',
                    desc: 'Drop-in Python ASGI middleware. Extracts HTTP + flow timing features, detects SQLi/XSS inline, and enforces active 403 IP bans.',
                  },
                  {
                    id: 'express',
                    title: 'Node.js / Express / Next.js Guard Hook',
                    badge: 'FULL-STACK JS / TS',
                    desc: 'Non-blocking Express/Next middleware that syncs active bans from /api/v1/guard/decisions/stream and streams request telemetry.',
                  },
                  {
                    id: 'sensor',
                    title: 'Linux / Docker 77-Feature Packet Sensor (robust-agent)',
                    badge: 'FULL L3/L4 DEEP PACKET TELEMETRY',
                    desc: 'Captures all 82 bidirectional CICFlowMeter + NetFlow-v2 features (TCP flags, IAT std, bulk rate, subflows) without touching app code.',
                  },
                  {
                    id: 'nginx',
                    title: 'NGINX / Envoy / Cloudflare Edge Bouncer',
                    badge: 'ZERO-LATENCY GATEWAY ENFORCEMENT',
                    desc: 'Blocks banned attacker IPs at the reverse-proxy ingress before packets ever reach your application server.',
                  },
                ].map((opt) => (
                  <div
                    key={opt.id}
                    onClick={() => setSelectedStack(opt.id as any)}
                    className={`ovr-cartridge ${selectedStack === opt.id ? 'ovr-cartridge-acid' : ''}`}
                    style={{ cursor: 'pointer', background: '#090909' }}
                  >
                    <div className="ovr-mono-tag green" style={{ marginBottom: 8 }}>
                      {opt.badge}
                    </div>
                    <h3 style={{ fontSize: '1rem', marginBottom: 6 }}>{opt.title}</h3>
                    <p style={{ fontSize: '0.8rem', color: '#999' }}>{opt.desc}</p>
                  </div>
                ))}
              </div>
              <button className="ovr-btn ovr-btn-acid" onClick={() => setOnboardStep(3)}>
                CONTINUE TO PRE-FILLED GUARD CODE →
              </button>
            </div>
          )}

          {onboardStep === 3 && (
            <div className="ovr-cartridge ovr-cartridge-acid" style={{ padding: 28 }}>
              <span className="ovr-mono-tag acid" style={{ marginBottom: 12 }}>
                STEP 03 // INSTALL PRE-FILLED GUARD DSN &amp; BOUNCER HOOK
              </span>
              <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.5rem', marginBottom: 10 }}>
                Paste This Hook Into Your Customer Backend
              </h2>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  background: '#060606',
                  border: '1px solid #2b2b2b',
                  padding: '10px 14px',
                  borderRadius: 4,
                  marginBottom: 14,
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.78rem',
                }}
              >
                <div>
                  PROJECT DSN KEY: <strong style={{ color: 'var(--ovr-acid)' }}>{activeProject.api_key}</strong>
                </div>
                <span className="ovr-mono-tag green">HMAC-SHA256 READY</span>
              </div>
              <pre
                style={{
                  background: '#050505',
                  border: '1px solid #252525',
                  padding: 16,
                  borderRadius: 4,
                  color: 'var(--ovr-green)',
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.76rem',
                  overflowX: 'auto',
                  marginBottom: 18,
                }}
              >
                {getHookSnippet(selectedStack)}
              </pre>
              <div style={{ display: 'flex', gap: 12 }}>
                <button className="ovr-btn ovr-btn-acid" onClick={() => setOnboardStep(4)}>
                  NEXT: LISTEN FOR FIRST HEARTBEAT →
                </button>
                <button className="ovr-btn" onClick={() => setOnboardStep(2)}>
                  ← CHANGE STACK
                </button>
              </div>
            </div>
          )}

          {onboardStep === 4 && (
            <div className="ovr-cartridge ovr-cartridge-acid" style={{ padding: 28 }}>
              <span className="ovr-mono-tag acid" style={{ marginBottom: 12 }}>
                STEP 04 // LIVE CONNECTION RADAR &amp; END-TO-END GUARD VERIFICATION
              </span>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
                <div>
                  <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.55rem' }}>
                    {heartbeatVerified
                      ? '● GUARD LINK VERIFIED — AUTO-DEFENSE ACTIVE'
                      : '◌ LISTENING FOR FIRST BACKEND HEARTBEAT...'}
                  </h2>
                  <p style={{ color: '#999', fontSize: '0.86rem', marginTop: 4 }}>
                    Send a live heartbeat from your backend or trigger the 3-Step Client Backend Guard Test below to
                    verify end-to-end 403 Bouncer blocking.
                  </p>
                </div>
                <span className={`ovr-mono-tag ${heartbeatVerified ? 'green' : 'acid'}`}>
                  {heartbeatVerified ? 'CONNECTED (ENFORCING)' : 'WAITING FOR TELEMETRY'}
                </span>
              </div>

              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', marginBottom: 20 }}>
                <button className="ovr-btn ovr-btn-green" onClick={handleSendAgentHeartbeat}>
                  1. SEND LIVE AGENT HEARTBEAT
                </button>
                <button className="ovr-btn ovr-btn-acid" onClick={handleRun3StepGuardLoop}>
                  {demoLoopRunning
                    ? 'RUNNING 3-STEP VERIFICATION...'
                    : '2. RUN 3-STEP END-TO-END GUARD & 403 BOUNCER TEST'}
                </button>
                <button className="ovr-btn" onClick={() => setAppView('console')}>
                  ENTER CUSTOMER GUARD CONSOLE →
                </button>
              </div>

              {demoLoopResult?.steps && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
                  {demoLoopResult.steps.map((st: any) => (
                    <div
                      key={st.step}
                      className={`ovr-cartridge ${st.http_status === 200 ? 'ovr-cartridge-green' : 'ovr-cartridge-crimson'}`}
                      style={{ background: '#070707' }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                        <span className="ovr-mono-tag">STEP 0{st.step}</span>
                        <span className={`ovr-mono-tag ${st.http_status === 200 ? 'green' : 'crimson'}`}>
                          HTTP {st.http_status}
                        </span>
                      </div>
                      <div style={{ fontWeight: 800, fontSize: '0.92rem', marginBottom: 4 }}>{st.title}</div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#999', marginBottom: 6 }}>
                        {st.request}
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: 'var(--ovr-acid)' }}>
                        Verdict: {st.guard_verdict} ({st.latency_overhead_ms}ms)
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ====================================================================
          VIEW 3: CUSTOMER SAAS GUARD CONSOLE (LEFT SIDEBAR + 6 PAGES)
         ==================================================================== */}
      {appView === 'console' && (
        <div className="ovr-console-layout">
          {/* Left Cyber-Industrial Navigation Sidebar */}
          <aside className="ovr-sidebar">
            <div>
              {/* Brand Header */}
              <div
                onClick={() => setAppView('landing')}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 10,
                  padding: '6px 8px 16px',
                  borderBottom: '1px solid #1e1e1e',
                  marginBottom: 16,
                  cursor: 'pointer',
                }}
              >
                <img
                  src={BRAND_LOGOS[logoKey].src}
                  alt="ROBUST"
                  style={{
                    width: 36,
                    height: 36,
                    borderRadius: 6,
                    border: '1px solid var(--ovr-acid)',
                    objectFit: 'cover',
                  }}
                />
                <div>
                  <div
                    style={{
                      fontFamily: 'var(--ovr-mono)',
                      fontWeight: 800,
                      fontSize: '0.9rem',
                      letterSpacing: '0.04em',
                      color: '#fff',
                    }}
                  >
                    ROBUST <span style={{ color: 'var(--ovr-acid)' }}>GUARD</span>
                  </div>
                  <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.62rem', color: 'var(--ovr-green)' }}>
                    ● v3.0-FINAL // BOUNCER MESH
                  </div>
                </div>
              </div>

              <div
                style={{
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.64rem',
                  color: '#666',
                  letterSpacing: '0.08em',
                  padding: '0 8px 8px',
                }}
              >
                GUARD OPERATIONS
              </div>

              <button
                className={`ovr-nav-item ${consolePage === 'overview' ? 'active' : ''}`}
                onClick={() => setConsolePage('overview')}
              >
                <span>01 // OVERVIEW</span>
                <span style={{ fontSize: '0.66rem', opacity: 0.8 }}>POSTURE</span>
              </button>

              <button
                className={`ovr-nav-item ${consolePage === 'traffic' ? 'active' : ''}`}
                onClick={() => setConsolePage('traffic')}
              >
                <span>02 // LIVE TRAFFIC</span>
                <span style={{ fontSize: '0.66rem', color: 'var(--ovr-green)' }}>
                  {queueData?.total_flows || 150}
                </span>
              </button>

              <button
                className={`ovr-nav-item ${consolePage === 'threats' ? 'active' : ''}`}
                onClick={() => setConsolePage('threats')}
              >
                <span>03 // AI FORENSICS</span>
                <span style={{ fontSize: '0.66rem', color: 'var(--ovr-crimson)' }}>
                  DECT v3
                </span>
              </button>

              <button
                className={`ovr-nav-item ${consolePage === 'bouncers' ? 'active' : ''}`}
                onClick={() => setConsolePage('bouncers')}
              >
                <span>04 // GUARD &amp; BOUNCERS</span>
                <span style={{ fontSize: '0.66rem', color: 'var(--ovr-acid)' }}>
                  {blockedList.length} BANS
                </span>
              </button>

              <button
                className={`ovr-nav-item ${consolePage === 'connect' ? 'active' : ''}`}
                onClick={() => setConsolePage('connect')}
              >
                <span>05 // CONNECT BACKEND</span>
                <span style={{ fontSize: '0.66rem', color: 'var(--ovr-lavender)' }}>HOOKS</span>
              </button>

              <button
                className={`ovr-nav-item ${consolePage === 'engine' ? 'active' : ''}`}
                onClick={() => setConsolePage('engine')}
              >
                <span>06 // AI ENGINE SPECS</span>
                <span style={{ fontSize: '0.66rem', opacity: 0.8 }}>5-BRANCH</span>
              </button>

              <div
                style={{
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.64rem',
                  color: '#666',
                  letterSpacing: '0.08em',
                  padding: '16px 8px 8px',
                }}
              >
                QUICK INJECTORS (LIVE CPU)
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, padding: '0 4px' }}>
                <button
                  className="ovr-btn"
                  style={{ padding: '6px 6px', fontSize: '0.66rem' }}
                  disabled={simRunning}
                  onClick={() => handleSimulateAttack('SQLI_EXPLOIT')}
                >
                  + SQLi Exploit
                </button>
                <button
                  className="ovr-btn"
                  style={{ padding: '6px 6px', fontSize: '0.66rem' }}
                  disabled={simRunning}
                  onClick={() => handleSimulateAttack('DOS_BURST')}
                >
                  + DoS Hulk
                </button>
                <button
                  className="ovr-btn"
                  style={{ padding: '6px 6px', fontSize: '0.66rem' }}
                  disabled={simRunning}
                  onClick={() => handleSimulateAttack('ZERO_DAY_INFILTRATION')}
                >
                  + Zero-Day
                </button>
                <button
                  className="ovr-btn"
                  style={{ padding: '6px 6px', fontSize: '0.66rem' }}
                  disabled={simRunning}
                  onClick={() => handleSimulateAttack('CONSTRAINED_EVASION')}
                >
                  + C1 Morph
                </button>
              </div>
            </div>

            {/* Bottom Hardware Cartridge: Mode & Founder Lab Switch */}
            <div style={{ borderTop: '1px solid #1e1e1e', paddingTop: 12, display: 'grid', gap: 8 }}>
              <div
                style={{
                  background: '#0d0d0d',
                  border: '1px solid #242424',
                  padding: '8px 10px',
                  borderRadius: 4,
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.68rem',
                }}
              >
                <div style={{ color: '#888' }}>COMPUTE SAFETY LOCK</div>
                <div style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                  ✓ CPU ONLY (RTX 3050 IDLE)
                </div>
              </div>
              <button className="ovr-btn" style={{ width: '100%' }} onClick={() => setAppView('landing')}>
                🌐 LANDING SHOWCASE
              </button>
              <button
                className="ovr-btn"
                style={{
                  width: '100%',
                  borderColor: 'var(--ovr-lavender)',
                  color: 'var(--ovr-lavender)',
                }}
                onClick={() => setAppView('founder')}
              >
                ⚡ FOUNDER LAB VIEW
              </button>
            </div>
          </aside>

          {/* Main Console Column */}
          <div className="ovr-console-main">
            {/* Sticky Top Project & Protection Mode Control Bar */}
            <header className="ovr-console-topbar">
              <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                <span className="ovr-mono-tag acid">PROJECT</span>
                <select
                  value={activeProject.project_id}
                  onChange={(e) => setActiveProjectId(e.target.value)}
                  style={{
                    background: '#111',
                    color: '#fff',
                    border: '1px solid #333',
                    padding: '6px 10px',
                    borderRadius: 4,
                    fontFamily: 'var(--ovr-mono)',
                    fontSize: '0.76rem',
                    fontWeight: 700,
                  }}
                >
                  {projects.map((p) => (
                    <option key={p.project_id} value={p.project_id}>
                      {p.name} [{p.environment}]
                    </option>
                  ))}
                </select>

                <button
                  className="ovr-btn"
                  style={{ padding: '6px 10px', fontSize: '0.7rem' }}
                  onClick={() => {
                    setOnboardStep(1)
                    setAppView('onboarding')
                  }}
                >
                  + NEW PROJECT
                </button>

                <span
                  className={`ovr-mono-tag ${protectionMode === 'ENFORCE' ? 'green' : 'acid'}`}
                  style={{ cursor: 'pointer' }}
                  onClick={() =>
                    handleToggleProtectionMode(protectionMode === 'ENFORCE' ? 'MONITOR' : 'ENFORCE')
                  }
                  title="Click to toggle between AUTO-GUARD ENFORCE and MONITOR ONLY"
                >
                  ● MODE: {protectionMode === 'ENFORCE' ? 'AUTO-GUARD ENFORCE (403)' : 'MONITOR ONLY'}
                </span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <button className="ovr-btn ovr-btn-green" onClick={handleRun3StepGuardLoop}>
                  {demoLoopRunning ? 'TESTING GUARD...' : '▶ TEST CLIENT BACKEND GUARD'}
                </button>
                <button
                  className="ovr-btn"
                  onClick={() => setShowAuthModal(true)}
                  style={{ fontSize: '0.72rem' }}
                >
                  👤 {user.name.split(' ')[0]} ({user.auth_provider.toUpperCase()})
                </button>
              </div>
            </header>

            {/* Live Action Status Banner */}
            {statusBanner && (
              <div
                style={{
                  background: 'rgba(243, 249, 1, 0.1)',
                  borderBottom: '1px solid rgba(243, 249, 1, 0.4)',
                  padding: '8px 26px',
                  fontFamily: 'var(--ovr-mono)',
                  fontSize: '0.75rem',
                  color: 'var(--ovr-acid)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                }}
              >
                <span>⚡ {statusBanner}</span>
                <button
                  onClick={() => setStatusBanner('')}
                  style={{
                    background: 'transparent',
                    border: 'none',
                    color: '#aaa',
                    cursor: 'pointer',
                    fontFamily: 'var(--ovr-mono)',
                  }}
                >
                  [ DISMISS ]
                </button>
              </div>
            )}

            <main className="ovr-console-content">
              {/* ==============================================================
                  PAGE 01: OVERVIEW (POSTURE + HEARTBEATS + KPIS + ATTACKERS)
                 ============================================================== */}
              {consolePage === 'overview' && (
                <div>
                  {/* Row 1: Security Posture Cartridge + Connected Guard Agents Strip */}
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: '0.95fr 1.05fr',
                      gap: 18,
                      marginBottom: 18,
                    }}
                  >
                    <div className="ovr-cartridge ovr-cartridge-acid ovr-crosshair">
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 10 }}>
                        <span className="ovr-mono-tag acid">SECURITY POSTURE // LIVE GUARD ENGINE</span>
                        <span className="ovr-mono-tag green">● 5-BRANCH MOE READY</span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'baseline', gap: 16, marginBottom: 10 }}>
                        <div
                          style={{
                            fontFamily: 'var(--ovr-display)',
                            fontSize: '3.1rem',
                            fontWeight: 800,
                            color: 'var(--ovr-acid)',
                            lineHeight: 1,
                          }}
                        >
                          98.4%
                        </div>
                        <div>
                          <div style={{ fontWeight: 700, fontSize: '0.95rem' }}>
                            {activeProject.name}
                          </div>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#888' }}>
                            DSN: <code>{activeProject.api_key}</code>
                          </div>
                        </div>
                      </div>
                      <p style={{ fontSize: '0.82rem', color: '#aaa', marginBottom: 14 }}>
                        Your customer backend is protected by{' '}
                        <strong style={{ color: '#fff' }}>{guardAgents.length} active Guard hooks</strong> polling{' '}
                        <code>/api/v1/guard/decisions/stream</code>. High-confidence attacks (τ* ≥ 0.68) trigger
                        automatic IP ban decisions at the application edge.
                      </p>
                      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                        <button
                          className={`ovr-btn ${protectionMode === 'ENFORCE' ? 'ovr-btn-acid' : ''}`}
                          onClick={() => handleToggleProtectionMode('ENFORCE')}
                        >
                          ENFORCE MODE (AUTO-403)
                        </button>
                        <button
                          className={`ovr-btn ${protectionMode === 'MONITOR' ? 'ovr-btn-acid' : ''}`}
                          onClick={() => handleToggleProtectionMode('MONITOR')}
                        >
                          MONITOR ONLY MODE
                        </button>
                        <button className="ovr-btn" onClick={() => setConsolePage('connect')}>
                          + ADD BACKEND HOOK
                        </button>
                      </div>
                    </div>

                    {/* Connected Client Backend Guard Agents Heartbeat Strip */}
                    <div className="ovr-cartridge ovr-crosshair">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                        <span className="ovr-mono-tag green">
                          CONNECTED CLIENT BACKEND AGENTS ({guardAgents.length} ONLINE)
                        </span>
                        <button
                          className="ovr-btn"
                          style={{ padding: '4px 10px', fontSize: '0.68rem' }}
                          onClick={handleSendAgentHeartbeat}
                        >
                          + PULSE HEARTBEAT
                        </button>
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                        {guardAgents.slice(0, 3).map((ag) => (
                          <div
                            key={ag.agent_id}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              background: '#080808',
                              border: '1px solid #222',
                              padding: '8px 12px',
                              borderRadius: 4,
                              fontFamily: 'var(--ovr-mono)',
                              fontSize: '0.74rem',
                            }}
                          >
                            <div>
                              <div style={{ fontWeight: 700, color: '#fff' }}>
                                <span style={{ color: 'var(--ovr-green)' }}>●</span> {ag.hostname}
                              </div>
                              <div style={{ fontSize: '0.66rem', color: '#888' }}>
                                {ag.stack} · v{ag.version}
                              </div>
                            </div>
                            <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                              <span className="ovr-mono-tag">{ag.rps} RPS</span>
                              <span className="ovr-mono-tag green">{ag.latency_ms}ms</span>
                              <span className="ovr-mono-tag crimson">{ag.blocked_hits} drops</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Row 2: 5 Cyber-Industrial KPI Cartridges */}
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(5, 1fr)',
                      gap: 14,
                      marginBottom: 18,
                    }}
                  >
                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                        EVALUATED FLOWS
                      </div>
                      <div
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '1.75rem',
                          fontWeight: 800,
                          color: '#fff',
                          marginTop: 4,
                        }}
                      >
                        {queueData?.total_flows ?? 150}
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: 'var(--ovr-green)' }}>
                        100% 5-Branch Scored
                      </div>
                    </div>

                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                        THREATS DETECTED
                      </div>
                      <div
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '1.75rem',
                          fontWeight: 800,
                          color: 'var(--ovr-crimson)',
                          marginTop: 4,
                        }}
                      >
                        {(queueData?.auto_alert_count ?? 0) + (queueData?.deferred_count ?? 0)}
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#999' }}>
                        Auto-Alert + Deferred
                      </div>
                    </div>

                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                        ACTIVE BOUNCER BANS
                      </div>
                      <div
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '1.75rem',
                          fontWeight: 800,
                          color: 'var(--ovr-acid)',
                          marginTop: 4,
                        }}
                      >
                        {blockedList.length} IPs
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: 'var(--ovr-acid)' }}>
                        Synced via /decisions/stream
                      </div>
                    </div>

                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                        403 EDGE DROPS
                      </div>
                      <div
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '1.75rem',
                          fontWeight: 800,
                          color: 'var(--ovr-green)',
                          marginTop: 4,
                        }}
                      >
                        {totalBlockedHits}
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#999' }}>
                        0.09ms Bouncer Latency
                      </div>
                    </div>

                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                        DECT v3 ERROR RECALL
                      </div>
                      <div
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '1.75rem',
                          fontWeight: 800,
                          color: 'var(--ovr-lavender)',
                          marginTop: 4,
                        }}
                      >
                        {queueData
                          ? `${(queueData.error_recall_at_budget * 100).toFixed(1)}%`
                          : '95.6%'}
                      </div>
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#999' }}>
                        At {budgetPct}% Analyst Budget
                      </div>
                    </div>
                  </div>

                  {/* Row 3: Live Traffic Telemetry Pulse + Top Attacking IPs Table */}
                  <div style={{ display: 'grid', gridTemplateColumns: '1.15fr 0.85fr', gap: 18 }}>
                    <div className="ovr-cartridge">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                        <span className="ovr-mono-tag acid">RECENT HIGH-PRIORITY THREAT TELEMETRY</span>
                        <button className="ovr-btn" style={{ padding: '4px 10px', fontSize: '0.68rem' }} onClick={() => setConsolePage('traffic')}>
                          OPEN FULL STREAM →
                        </button>
                      </div>
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>Flow</th>
                            <th>Source IP</th>
                            <th>Target Endpoint</th>
                            <th>AI Verdict</th>
                            <th>Attack Prob</th>
                            <th>Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {allFlows.slice(0, 8).map((f) => {
                            const isBanned = blockedList.some((b) => b.ip_address === f.src_ip)
                            return (
                              <tr
                                key={f.flow_id}
                                className="clickable"
                                onClick={() => {
                                  setSelectedFlowId(f.flow_id)
                                  setConsolePage('threats')
                                }}
                              >
                                <td style={{ color: 'var(--ovr-acid)' }}>#{f.flow_id}</td>
                                <td>{f.src_ip || '10.0.0.1'}</td>
                                <td style={{ color: '#aaa' }}>
                                  {f.http_method || 'POST'} {f.http_path || '/api/v1/traffic'}
                                </td>
                                <td>
                                  <span
                                    className={`ovr-mono-tag ${
                                      f.predicted_label === 1 ? 'crimson' : 'green'
                                    }`}
                                  >
                                    {f.predicted_family}
                                  </span>
                                </td>
                                <td style={{ fontWeight: 700 }}>
                                  {(f.prob_attack * 100).toFixed(1)}%
                                </td>
                                <td onClick={(e) => e.stopPropagation()}>
                                  {isBanned ? (
                                    <span className="ovr-mono-tag acid">403 BANNED</span>
                                  ) : (
                                    <button
                                      className="ovr-btn ovr-btn-crimson"
                                      style={{ padding: '3px 8px', fontSize: '0.65rem' }}
                                      onClick={() =>
                                        handleManualBanIp(
                                          f.src_ip || '198.51.100.42',
                                          `Flagged on Flow #${f.flow_id} (${f.predicted_family})`
                                        )
                                      }
                                    >
                                      BAN IP
                                    </button>
                                  )}
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>

                    {/* Active Bouncer Blocklist Summary */}
                    <div className="ovr-cartridge">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                        <span className="ovr-mono-tag crimson">ACTIVE BOUNCER 403 BLOCKLIST</span>
                        <button className="ovr-btn" style={{ padding: '4px 10px', fontSize: '0.68rem' }} onClick={() => setConsolePage('bouncers')}>
                          MANAGE BOUNCERS →
                        </button>
                      </div>
                      {blockedList.length === 0 ? (
                        <div style={{ padding: 18, color: '#888', fontFamily: 'var(--ovr-mono)', fontSize: '0.76rem' }}>
                          No IPs currently banned. Click <strong>▶ TEST CLIENT BACKEND GUARD</strong> in the top bar
                          to watch an attacker get auto-banned!
                        </div>
                      ) : (
                        <table className="ovr-table">
                          <thead>
                            <tr>
                              <th>Banned IP</th>
                              <th>Origin / Reason</th>
                              <th>Drops</th>
                              <th>Control</th>
                            </tr>
                          </thead>
                          <tbody>
                            {blockedList.slice(0, 7).map((b) => (
                              <tr key={`${b.project_id}-${b.ip_address}`}>
                                <td style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>{b.ip_address}</td>
                                <td style={{ fontSize: '0.7rem', color: '#aaa' }}>{b.reason}</td>
                                <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                  {b.hits_blocked || 1}
                                </td>
                                <td>
                                  <button
                                    className="ovr-btn"
                                    style={{ padding: '2px 8px', fontSize: '0.64rem' }}
                                    onClick={() => handleUnbanIp(b.ip_address, b.project_id)}
                                  >
                                    UNBAN
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* ==============================================================
                  PAGE 02: LIVE TRAFFIC STREAM + HARDWARE INSPECTOR DRAWER
                 ============================================================== */}
              {consolePage === 'traffic' && (
                <div>
                  <div
                    className="ovr-cartridge"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 12,
                      marginBottom: 16,
                    }}
                  >
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
                      <span className="ovr-mono-tag acid">STREAM FILTER</span>
                      {(['ALL', 'THREATS', 'SQLI_XSS', 'BENIGN'] as const).map((flt) => (
                        <button
                          key={flt}
                          className={`ovr-btn ${trafficFilter === flt ? 'ovr-btn-acid' : ''}`}
                          style={{ padding: '5px 11px', fontSize: '0.7rem' }}
                          onClick={() => setTrafficFilter(flt)}
                        >
                          {flt}
                        </button>
                      ))}
                    </div>

                    <div style={{ display: 'flex', gap: 8 }}>
                      <button
                        className={`ovr-btn ${streamPaused ? 'ovr-btn-crimson' : 'ovr-btn-green'}`}
                        style={{ padding: '5px 12px', fontSize: '0.7rem' }}
                        onClick={() => setStreamPaused(!streamPaused)}
                      >
                        {streamPaused ? '▶ RESUME STREAM' : '⏸ PAUSE STREAM'}
                      </button>
                      <button
                        className="ovr-btn"
                        style={{ padding: '5px 12px', fontSize: '0.7rem' }}
                        onClick={() => handleSimulateAttack('SQLI_EXPLOIT')}
                      >
                        + INJECT LIVE SQLi
                      </button>
                      <button
                        className="ovr-btn"
                        style={{ padding: '5px 12px', fontSize: '0.7rem' }}
                        onClick={() => handleSimulateAttack('XSS_PAYLOAD')}
                      >
                        + INJECT LIVE XSS
                      </button>
                    </div>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 0.8fr', gap: 18 }}>
                    <div className="ovr-cartridge" style={{ maxHeight: 680, overflowY: 'auto' }}>
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>ID</th>
                            <th>Source IP</th>
                            <th>Request Endpoint</th>
                            <th>5-Branch Verdict</th>
                            <th>Prob</th>
                            <th>p_fuse</th>
                            <th>Bouncer</th>
                          </tr>
                        </thead>
                        <tbody>
                          {filteredFlows.slice(0, 60).map((f) => {
                            const isBanned = blockedList.some((b) => b.ip_address === f.src_ip)
                            return (
                              <tr
                                key={f.flow_id}
                                className={`clickable ${selectedFlowId === f.flow_id ? 'selected' : ''}`}
                                onClick={() => setSelectedFlowId(f.flow_id)}
                              >
                                <td style={{ color: 'var(--ovr-acid)' }}>#{f.flow_id}</td>
                                <td>{f.src_ip || '10.0.0.1'}</td>
                                <td>
                                  <code>
                                    {f.http_method || 'POST'} {f.http_path || '/api/v1/traffic'}
                                  </code>
                                </td>
                                <td>
                                  <span
                                    className={`ovr-mono-tag ${
                                      f.predicted_label === 1 ? 'crimson' : 'green'
                                    }`}
                                  >
                                    {f.predicted_family}
                                  </span>
                                </td>
                                <td>{(f.prob_attack * 100).toFixed(1)}%</td>
                                <td>{f.p_fuse.toFixed(4)}</td>
                                <td>
                                  {isBanned ? (
                                    <span className="ovr-mono-tag acid">403 BANNED</span>
                                  ) : (
                                    <span className="ovr-mono-tag">PASS</span>
                                  )}
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>

                    {/* Hardware Inspector Drawer for Selected Packet/Flow */}
                    <div className="ovr-cartridge ovr-cartridge-acid">
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
                        <span className="ovr-mono-tag acid">
                          PACKET INSPECTOR // FLOW #{selectedFlowId}
                        </span>
                        <span className="ovr-mono-tag lavender">
                          {forensics?.evidence_badge || 'SCORED'}
                        </span>
                      </div>
                      {forensics ? (
                        <div>
                          <div
                            style={{
                              background: '#080808',
                              border: '1px solid #222',
                              padding: 12,
                              borderRadius: 4,
                              fontFamily: 'var(--ovr-mono)',
                              fontSize: '0.75rem',
                              marginBottom: 12,
                            }}
                          >
                            <div>
                              SOURCE IP:{' '}
                              <strong style={{ color: 'var(--ovr-acid)' }}>
                                {forensics.src_ip || '10.0.0.1'}
                              </strong>{' '}
                              → :{forensics.dst_port || 443}
                            </div>
                            <div>
                              ENDPOINT:{' '}
                              <strong style={{ color: '#fff' }}>
                                {forensics.http_method || 'POST'} {forensics.http_path || '/api/v1/traffic'}
                              </strong>
                            </div>
                            <div>
                              PREDICTED FAMILY:{' '}
                              <strong
                                style={{
                                  color:
                                    forensics.predicted_label === 1
                                      ? 'var(--ovr-crimson)'
                                      : 'var(--ovr-green)',
                                }}
                              >
                                {forensics.predicted_family} ({(forensics.prob_attack * 100).toFixed(2)}%)
                              </strong>
                            </div>
                          </div>

                          <div
                            style={{
                              fontFamily: 'var(--ovr-mono)',
                              fontSize: '0.7rem',
                              color: '#888',
                              marginBottom: 6,
                            }}
                          >
                            5-BRANCH EXPERT CONSENSUS
                          </div>
                          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 6, marginBottom: 12 }}>
                            {[
                              ['Hardened GBDT', expertProbs.Hardened_GBDT],
                              ['FT-Transformer', expertProbs.FT_Transformer],
                              ['GATv2-EGraphSAGE', expertProbs.GATv2_EGraphSAGE],
                              ['BiGRU-Temporal', expertProbs.BiGRU_Temporal],
                            ].map(([label, val]) => (
                              <div
                                key={String(label)}
                                style={{
                                  background: '#090909',
                                  border: '1px solid #222',
                                  padding: '6px 8px',
                                  borderRadius: 4,
                                  fontFamily: 'var(--ovr-mono)',
                                  fontSize: '0.72rem',
                                  display: 'flex',
                                  justifyContent: 'space-between',
                                }}
                              >
                                <span style={{ color: '#999' }}>{label}</span>
                                <strong style={{ color: 'var(--ovr-acid)' }}>
                                  {val !== undefined ? `${(Number(val) * 100).toFixed(1)}%` : 'N/A'}
                                </strong>
                              </div>
                            ))}
                          </div>

                          <div
                            style={{
                              fontFamily: 'var(--ovr-mono)',
                              fontSize: '0.7rem',
                              color: '#888',
                              marginBottom: 6,
                            }}
                          >
                            TOP SHAP FEATURE ATTRIBUTIONS
                          </div>
                          {shapList.slice(0, 4).map((s: any, idx: number) => (
                            <div
                              key={idx}
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                fontFamily: 'var(--ovr-mono)',
                                fontSize: '0.72rem',
                                padding: '5px 8px',
                                background: '#090909',
                                border: '1px solid #1d1d1d',
                                marginBottom: 4,
                              }}
                            >
                              <span>{s.feature}</span>
                              <span
                                style={{
                                  color:
                                    s.shap_contribution >= 0
                                      ? 'var(--ovr-crimson)'
                                      : 'var(--ovr-green)',
                                  fontWeight: 700,
                                }}
                              >
                                {s.shap_contribution >= 0 ? '+' : ''}
                                {Number(s.shap_contribution).toFixed(3)}
                              </span>
                            </div>
                          ))}

                          <div style={{ display: 'flex', gap: 8, marginTop: 14 }}>
                            <button
                              className="ovr-btn ovr-btn-crimson"
                              onClick={() => handleAnalystDisposition('CONFIRMED_THREAT', true)}
                            >
                              BAN IP ({forensics.src_ip}) + CONFIRM
                            </button>
                            <button
                              className="ovr-btn"
                              onClick={() => setConsolePage('threats')}
                            >
                              FULL FORENSICS →
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div style={{ color: '#777' }}>Select any flow row to inspect.</div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* ==============================================================
                  PAGE 03: THREATS & AI FORENSICS (DECT v3 CONFORMAL TRIAGE)
                 ============================================================== */}
              {consolePage === 'threats' && (
                <div>
                  <div
                    className="ovr-cartridge"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 16,
                      marginBottom: 16,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
                      <span className="ovr-mono-tag acid">DECT v3 CONFORMAL TRIAGE BUDGET</span>
                      <input
                        type="range"
                        min={1}
                        max={25}
                        step={1}
                        value={budgetPct}
                        onChange={(e) => setBudgetPct(Number(e.target.value))}
                      />
                      <span
                        style={{
                          fontFamily: 'var(--ovr-mono)',
                          fontWeight: 800,
                          color: 'var(--ovr-acid)',
                        }}
                      >
                        {budgetPct}% ({queueData?.deferred_count ?? 0} flows deferred to analyst)
                      </span>
                    </div>

                    <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                      <span style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#888' }}>
                        PROTOCOL:
                      </span>
                      <select
                        value={scenarioFilter}
                        onChange={(e) => setScenarioFilter(e.target.value)}
                        style={{
                          background: '#111',
                          color: '#fff',
                          border: '1px solid #333',
                          padding: '6px 10px',
                          borderRadius: 4,
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '0.74rem',
                        }}
                      >
                        <option value="ALL">ALL PROTOCOLS + LIVE BRIDGE</option>
                        <option value="LIVE_BRIDGE">LIVE CLIENT BRIDGE ONLY</option>
                        <option value="P1_TEMPORAL">P1 Temporal Split</option>
                        <option value="P2_LOAFO">P2 Unseen Attack (LOAFO)</option>
                        <option value="P3_CROSS_DATASET">P3 Cross-Dataset</option>
                      </select>
                    </div>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1.08fr 0.92fr', gap: 18 }}>
                    <div className="ovr-cartridge" style={{ maxHeight: 680, overflowY: 'auto' }}>
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>Flow</th>
                            <th>Source IP</th>
                            <th>Predicted Class</th>
                            <th>p_clf</th>
                            <th>p_nov</th>
                            <th>p_fuse</th>
                            <th>DECT Action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {allFlows.slice(0, 50).map((f) => (
                            <tr
                              key={f.flow_id}
                              className={`clickable ${selectedFlowId === f.flow_id ? 'selected' : ''}`}
                              onClick={() => setSelectedFlowId(f.flow_id)}
                            >
                              <td style={{ color: 'var(--ovr-acid)' }}>#{f.flow_id}</td>
                              <td>{f.src_ip || '10.0.0.1'}</td>
                              <td>{f.predicted_family}</td>
                              <td>{f.p_clf.toFixed(3)}</td>
                              <td>{f.p_nov.toFixed(3)}</td>
                              <td style={{ fontWeight: 700, color: 'var(--ovr-acid)' }}>
                                {f.p_fuse.toFixed(4)}
                              </td>
                              <td>
                                <span
                                  className={`ovr-mono-tag ${
                                    f.triage_action === 'DEFERRED_TO_ANALYST'
                                      ? 'acid'
                                      : f.triage_action === 'AUTO_ALERT'
                                      ? 'crimson'
                                      : 'green'
                                  }`}
                                >
                                  {f.triage_action}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {/* Full AI Forensics + MITRE ATT&CK Copilot */}
                    <div className="ovr-cartridge ovr-cartridge-acid">
                      {forensics ? (
                        <div>
                          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 12 }}>
                            <span className="ovr-mono-tag acid">
                              DEEP FORENSICS // FLOW #{forensics.flow_id}
                            </span>
                            <span className="ovr-mono-tag crimson">{forensics.evidence_badge}</span>
                          </div>

                          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8, marginBottom: 12 }}>
                            <div className="ovr-cartridge" style={{ padding: 10, background: '#070707' }}>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#888' }}>
                                CONFORMAL p_clf
                              </div>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.15rem', fontWeight: 800 }}>
                                {Number(forensics.p_clf).toFixed(4)}
                              </div>
                            </div>
                            <div className="ovr-cartridge" style={{ padding: 10, background: '#070707' }}>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#888' }}>
                                NOVELTY p_nov
                              </div>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.15rem', fontWeight: 800, color: 'var(--ovr-lavender)' }}>
                                {Number(forensics.p_nov).toFixed(4)}
                              </div>
                            </div>
                            <div className="ovr-cartridge" style={{ padding: 10, background: '#070707' }}>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.65rem', color: '#888' }}>
                                FUSED p_fuse
                              </div>
                              <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.15rem', fontWeight: 800, color: 'var(--ovr-acid)' }}>
                                {Number(forensics.p_fuse).toFixed(4)}
                              </div>
                            </div>
                          </div>

                          {/* Copilot Executive Summary */}
                          <div
                            style={{
                              background: '#080808',
                              border: '1px solid #262626',
                              padding: 12,
                              borderRadius: 4,
                              fontSize: '0.8rem',
                              color: '#ddd',
                              marginBottom: 12,
                            }}
                          >
                            <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: 'var(--ovr-acid)', marginBottom: 4 }}>
                              SOC COPILOT EXECUTIVE BRIEF
                            </div>
                            {copilotNarrative}
                            {(forensics.copilot?.mitre_matches || []).map((m: any) => (
                              <div key={m.technique_id} style={{ marginTop: 8, fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: 'var(--ovr-green)' }}>
                                MITRE ATT&amp;CK: [{m.technique_id}] {m.name} ({m.tactic})
                              </div>
                            ))}
                          </div>

                          {/* Nearest Neighbors */}
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888', marginBottom: 6 }}>
                            NEAREST CALIBRATED TRAINING FLOWS (k-NN MANIFOLD)
                          </div>
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginBottom: 14 }}>
                            {neighborList.slice(0, 2).map((n: any, idx: number) => (
                              <div
                                key={idx}
                                style={{
                                  background: '#080808',
                                  border: '1px solid #222',
                                  padding: 8,
                                  borderRadius: 4,
                                  fontFamily: 'var(--ovr-mono)',
                                  fontSize: '0.72rem',
                                }}
                              >
                                Neighbor #{n.train_index}: <strong>{n.family}</strong> (d={n.distance})
                              </div>
                            ))}
                          </div>

                          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                            <button
                              className="ovr-btn ovr-btn-crimson"
                              onClick={() => handleAnalystDisposition('CONFIRMED_THREAT', true)}
                            >
                              CONFIRM THREAT + BAN IP
                            </button>
                            <button
                              className="ovr-btn ovr-btn-green"
                              onClick={() => handleAnalystDisposition('BENIGN_FALSE_ALARM', false)}
                            >
                              MARK BENIGN SAFE
                            </button>
                          </div>
                        </div>
                      ) : null}
                    </div>
                  </div>
                </div>
              )}

              {/* ==============================================================
                  PAGE 04: GUARD & BOUNCERS (DECISIONS STREAM + IP BAN CONTROL)
                 ============================================================== */}
              {consolePage === 'bouncers' && (
                <div>
                  <div
                    className="ovr-cartridge ovr-cartridge-acid"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: 16,
                      marginBottom: 18,
                    }}
                  >
                    <div>
                      <span className="ovr-mono-tag acid">CROWDSEC / DATADOG-STYLE BOUNCER CONTROL PLANE</span>
                      <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.45rem', marginTop: 6 }}>
                        Active IP Ban Decisions &amp; Real-Time Bouncer Stream
                      </h2>
                      <p style={{ fontSize: '0.82rem', color: '#999' }}>
                        Every connected customer backend middleware and NGINX/Envoy bouncer polls{' '}
                        <code>GET /api/v1/guard/decisions/stream</code> and caches these active bans in memory.
                      </p>
                    </div>
                    <div style={{ display: 'flex', gap: 10 }}>
                      <button
                        className={`ovr-btn ${protectionMode === 'ENFORCE' ? 'ovr-btn-acid' : ''}`}
                        onClick={() => handleToggleProtectionMode('ENFORCE')}
                      >
                        ● AUTO-GUARD ENFORCE
                      </button>
                      <button
                        className={`ovr-btn ${protectionMode === 'MONITOR' ? 'ovr-btn-acid' : ''}`}
                        onClick={() => handleToggleProtectionMode('MONITOR')}
                      >
                        ◌ MONITOR ONLY
                      </button>
                    </div>
                  </div>

                  {/* Manual IP Ban Form */}
                  <div className="ovr-cartridge" style={{ marginBottom: 18 }}>
                    <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: 'var(--ovr-acid)', marginBottom: 10 }}>
                      + PUSH IMMEDIATE IP BAN DECISION TO ALL CONNECTED CLIENT BOUNCERS
                    </div>
                    <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                      <input
                        type="text"
                        placeholder="Attacker IPv4 / CIDR (e.g. 185.220.101.44)"
                        value={manualBanIp}
                        onChange={(e) => setManualBanIp(e.target.value)}
                        style={{
                          flex: '1 1 240px',
                          padding: '9px 12px',
                          background: '#080808',
                          border: '1px solid #333',
                          color: '#fff',
                          fontFamily: 'var(--ovr-mono)',
                          borderRadius: 4,
                        }}
                      />
                      <input
                        type="text"
                        placeholder="Ban Reason / Rule Scenario"
                        value={manualBanReason}
                        onChange={(e) => setManualBanReason(e.target.value)}
                        style={{
                          flex: '2 1 320px',
                          padding: '9px 12px',
                          background: '#080808',
                          border: '1px solid #333',
                          color: '#fff',
                          fontFamily: 'var(--ovr-mono)',
                          borderRadius: 4,
                        }}
                      />
                      <button className="ovr-btn ovr-btn-crimson" onClick={() => handleManualBanIp()}>
                        ISSUE 403 BAN DECISION
                      </button>
                    </div>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: '1.15fr 0.85fr', gap: 18 }}>
                    <div className="ovr-cartridge">
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.74rem', color: '#fff', marginBottom: 10 }}>
                        ACTIVE BAN DECISIONS ({blockedList.length})
                      </div>
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>IP Address</th>
                            <th>Action</th>
                            <th>Origin</th>
                            <th>Reason</th>
                            <th>TTL</th>
                            <th>Drops</th>
                            <th>Revoke</th>
                          </tr>
                        </thead>
                        <tbody>
                          {blockedList.map((b) => (
                            <tr key={`${b.project_id}-${b.ip_address}`}>
                              <td style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>{b.ip_address}</td>
                              <td>
                                <span className="ovr-mono-tag crimson">{b.action || 'ban'}</span>
                              </td>
                              <td>{b.blocked_by}</td>
                              <td style={{ fontSize: '0.7rem', color: '#aaa' }}>{b.reason}</td>
                              <td>{b.ttl_seconds || 14400}s</td>
                              <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                {b.hits_blocked || 1}
                              </td>
                              <td>
                                <button
                                  className="ovr-btn"
                                  style={{ padding: '3px 8px', fontSize: '0.65rem' }}
                                  onClick={() => handleUnbanIp(b.ip_address, b.project_id)}
                                >
                                  REVOKE
                                </button>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {/* Live /api/v1/guard/decisions/stream JSON Feed Preview */}
                    <div className="ovr-cartridge">
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                        <span className="ovr-mono-tag green">
                          LIVE STREAM // GET /api/v1/guard/decisions/stream
                        </span>
                        <button
                          className="ovr-btn"
                          style={{ padding: '2px 8px', fontSize: '0.65rem' }}
                          onClick={fetchGuardAgentsAndDecisions}
                        >
                          REFRESH
                        </button>
                      </div>
                      <pre
                        style={{
                          background: '#050505',
                          border: '1px solid #222',
                          padding: 12,
                          borderRadius: 4,
                          color: 'var(--ovr-green)',
                          fontFamily: 'var(--ovr-mono)',
                          fontSize: '0.72rem',
                          maxHeight: 420,
                          overflow: 'auto',
                        }}
                      >
                        {JSON.stringify(decisionsStream || { status: 'loading' }, null, 2)}
                      </pre>
                    </div>
                  </div>
                </div>
              )}

              {/* ==============================================================
                  PAGE 05: CONNECT BACKEND (INTEGRATION HOOKS & LIVE 3-STEP DEMO)
                 ============================================================== */}
              {consolePage === 'connect' && (
                <div>
                  {/* Interactive 3-Step Client Backend Guard Simulator */}
                  <div className="ovr-cartridge ovr-cartridge-acid" style={{ marginBottom: 18 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
                      <div>
                        <span className="ovr-mono-tag acid">END-TO-END CLIENT BACKEND GUARD VERIFICATION</span>
                        <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.45rem', marginTop: 6 }}>
                          Test How ROBUST Guards a Connected Customer Backend Live
                        </h2>
                      </div>
                      <button className="ovr-btn ovr-btn-acid" onClick={handleRun3StepGuardLoop}>
                        {demoLoopRunning
                          ? 'EXECUTING 3-STEP LOOP...'
                          : '▶ RUN 3-STEP CLIENT BACKEND ATTACK & BOUNCER TEST'}
                      </button>
                    </div>

                    {demoLoopResult?.steps ? (
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 14 }}>
                        {demoLoopResult.steps.map((st: any) => (
                          <div
                            key={st.step}
                            className={`ovr-cartridge ${
                              st.http_status === 200 ? 'ovr-cartridge-green' : 'ovr-cartridge-crimson'
                            }`}
                            style={{ background: '#070707' }}
                          >
                            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                              <span className="ovr-mono-tag">STEP 0{st.step}</span>
                              <span className={`ovr-mono-tag ${st.http_status === 200 ? 'green' : 'crimson'}`}>
                                HTTP {st.http_status} · {st.guard_verdict}
                              </span>
                            </div>
                            <div style={{ fontWeight: 800, fontSize: '0.94rem', marginBottom: 4 }}>{st.title}</div>
                            <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#aaa', marginBottom: 6 }}>
                              IP: {st.client_ip} · <code>{st.request}</code>
                            </div>
                            <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: 'var(--ovr-acid)' }}>
                              Guard Latency Overhead: {st.latency_overhead_ms}ms
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.78rem', color: '#999' }}>
                        Click the button above to run the 3-step loop: (1) Normal customer request passes with HTTP 200,
                        (2) SQLi attack is caught by ROBUST v3 5-Branch AI &amp; added to Bouncer stream, (3) Repeat
                        attacker request is immediately dropped at the customer backend edge with HTTP 403.
                      </div>
                    )}
                  </div>

                  {/* 5 Copy-Paste Integration Hook Modes */}
                  <div className="ovr-cartridge">
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 14 }}>
                      {[
                        { id: 'fastapi', label: '01 // FastAPI / Python Middleware' },
                        { id: 'express', label: '02 // Express / Node.js Hook' },
                        { id: 'sensor', label: '03 // 77-Feature Packet Sensor (robust-agent)' },
                        { id: 'nginx', label: '04 // NGINX / Envoy Gateway Bouncer' },
                        { id: 'demo_app', label: '05 // Standalone Demo Client (demo_client_backend.py)' },
                      ].map((tab) => (
                        <button
                          key={tab.id}
                          className={`ovr-btn ${selectedStack === tab.id ? 'ovr-btn-acid' : ''}`}
                          onClick={() => setSelectedStack(tab.id as any)}
                        >
                          {tab.label}
                        </button>
                      ))}
                    </div>

                    <pre
                      style={{
                        background: '#050505',
                        border: '1px solid #242424',
                        padding: 16,
                        borderRadius: 4,
                        color: 'var(--ovr-green)',
                        fontFamily: 'var(--ovr-mono)',
                        fontSize: '0.76rem',
                        overflowX: 'auto',
                      }}
                    >
                      {getHookSnippet(selectedStack)}
                    </pre>
                  </div>
                </div>
              )}

              {/* ==============================================================
                  PAGE 06: AI ENGINE SPECS (5-TAB ROBUST v3 FINAL MODEL CARD)
                 ============================================================== */}
              {consolePage === 'engine' && (
                <div>
                  <div className="ovr-cartridge" style={{ marginBottom: 16 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                      <div>
                        <span className="ovr-mono-tag acid">ROBUST v3.0-FINAL // EMPIRICAL MODEL INTELLIGENCE</span>
                        <h2 style={{ fontFamily: 'var(--ovr-display)', fontSize: '1.4rem', marginTop: 4 }}>
                          5-Branch Multi-Modal MoE + DECT v3 Conformal Verification Suite
                        </h2>
                      </div>
                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        {[
                          { id: 'overview', label: '1. Architecture & Summary' },
                          { id: 'clean_models', label: '2. Clean 15-Class & Binary' },
                          { id: 'per_class_cm', label: '3. 15x15 Confusion Matrix' },
                          { id: 'redteam_c1_c8', label: '4. Coupled C1–C8 Red-Team' },
                          { id: 'conformal_shap', label: '5. Conformal & Top-25 SHAP' },
                        ].map((t) => (
                          <button
                            key={t.id}
                            className={`ovr-btn ${engineTab === t.id ? 'ovr-btn-acid' : ''}`}
                            style={{ padding: '6px 11px', fontSize: '0.7rem' }}
                            onClick={() => setEngineTab(t.id as any)}
                          >
                            {t.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  {engineTab === 'overview' && (
                    <div className="ovr-cartridge">
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, marginBottom: 18 }}>
                        <div className="ovr-cartridge" style={{ background: '#070707' }}>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                            CLEAN 15-CLASS MACRO F1
                          </div>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.6rem', fontWeight: 800, color: 'var(--ovr-acid)' }}>
                            {((v3Summary.clean_macro_f1_15class || 0.919) * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="ovr-cartridge" style={{ background: '#070707' }}>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                            BINARY ROC-AUC / PR-AUC
                          </div>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.6rem', fontWeight: 800, color: 'var(--ovr-green)' }}>
                            {((v3Summary.clean_binary_roc_auc || 0.9913) * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="ovr-cartridge" style={{ background: '#070707' }}>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                            COUPLED C1–C8 MEAN RECALL
                          </div>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.6rem', fontWeight: 800, color: 'var(--ovr-lavender)' }}>
                            {((v3Summary.coupled_redteam_c1_c8_mean_recall || 0.9745) * 100).toFixed(2)}%
                          </div>
                        </div>
                        <div className="ovr-cartridge" style={{ background: '#070707' }}>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.68rem', color: '#888' }}>
                            CALIBRATED ECE / BRIER
                          </div>
                          <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.6rem', fontWeight: 800, color: '#fff' }}>
                            {Number(v3Summary.clean_binary_ece || 0.0085).toFixed(4)}
                          </div>
                        </div>
                      </div>

                      <h3 style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.82rem', color: 'var(--ovr-acid)', marginBottom: 10 }}>
                        GATED MOE ROUTER MEAN EXPERT WEIGHTS
                      </h3>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
                        {Object.entries(moeWeights).map(([k, v]) => (
                          <div key={k} className="ovr-cartridge" style={{ background: '#080808' }}>
                            <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: '#aaa' }}>{k}</div>
                            <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '1.35rem', fontWeight: 800, color: 'var(--ovr-green)' }}>
                              {(Number(v) * 100).toFixed(2)}%
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {engineTab === 'clean_models' && (
                    <div className="ovr-cartridge">
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>Branch / Model</th>
                            <th>15-Class Acc</th>
                            <th>15-Class Macro F1</th>
                            <th>Binary F1</th>
                            <th>ROC-AUC</th>
                            <th>PR-AUC</th>
                            <th>FPR</th>
                            <th>FNR</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(cleanModels).map(([name, m]: [string, any]) => (
                            <tr key={name}>
                              <td style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>{name}</td>
                              <td>{(m.multiclass_accuracy * 100).toFixed(2)}%</td>
                              <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                {(m.multiclass_macro_f1 * 100).toFixed(2)}%
                              </td>
                              <td>{(m.binary_f1 * 100).toFixed(2)}%</td>
                              <td>{(m.binary_roc_auc * 100).toFixed(2)}%</td>
                              <td>{(m.binary_pr_auc * 100).toFixed(2)}%</td>
                              <td>{(m.binary_fpr * 100).toFixed(2)}%</td>
                              <td>{(m.binary_fnr * 100).toFixed(2)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {engineTab === 'per_class_cm' && (
                    <div className="ovr-cartridge">
                      <table className="ovr-table" style={{ marginBottom: 18 }}>
                        <thead>
                          <tr>
                            <th>Attack Family (15 Classes)</th>
                            <th>Precision</th>
                            <th>Recall</th>
                            <th>F1-Score</th>
                            <th>Support</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(perClass15).map(([cls, m]: [string, any]) => (
                            <tr key={cls}>
                              <td style={{ color: 'var(--ovr-acid)', fontWeight: 700 }}>{cls}</td>
                              <td>{(m.precision * 100).toFixed(2)}%</td>
                              <td>{(m.recall * 100).toFixed(2)}%</td>
                              <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                {(m.f1 * 100).toFixed(2)}%
                              </td>
                              <td>{m.support}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>

                      <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.75rem', color: 'var(--ovr-acid)', marginBottom: 8 }}>
                        15×15 MULTI-CLASS CONFUSION MATRIX
                      </div>
                      <div style={{ overflowX: 'auto' }}>
                        <table className="ovr-table" style={{ fontSize: '0.68rem' }}>
                          <thead>
                            <tr>
                              <th>True \ Pred</th>
                              {classNames15.map((c: string, i: number) => (
                                <th key={i}>{c.slice(0, 8)}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {cm15.map((row: number[], rIdx: number) => (
                              <tr key={rIdx}>
                                <td style={{ color: 'var(--ovr-acid)', fontWeight: 700 }}>
                                  {classNames15[rIdx]?.slice(0, 12)}
                                </td>
                                {row.map((val: number, cIdx: number) => (
                                  <td
                                    key={cIdx}
                                    style={{
                                      color: rIdx === cIdx && val > 0 ? 'var(--ovr-green)' : val > 0 ? 'var(--ovr-crimson)' : '#444',
                                      fontWeight: rIdx === cIdx ? 800 : 400,
                                    }}
                                  >
                                    {val}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {engineTab === 'redteam_c1_c8' && (
                    <div className="ovr-cartridge">
                      <table className="ovr-table">
                        <thead>
                          <tr>
                            <th>Coupled Red-Team Scenario (C1–C8)</th>
                            <th>Vanilla GBDT</th>
                            <th>Hardened GBDT</th>
                            <th>FT-Transformer</th>
                            <th>GATv2-Graph</th>
                            <th>BiGRU-Seq</th>
                            <th>ROBUST v3 MoE</th>
                            <th>DECT v3 Triage</th>
                          </tr>
                        </thead>
                        <tbody>
                          {Object.entries(redteamSuite).map(([scen, m]: [string, any]) => (
                            <tr key={scen}>
                              <td style={{ color: 'var(--ovr-acid)', fontWeight: 700 }}>{scen}</td>
                              <td style={{ color: 'var(--ovr-crimson)' }}>
                                {((m.Vanilla_GBDT_Baseline || 0) * 100).toFixed(1)}%
                              </td>
                              <td>{((m.Hardened_GBDT_v3 || 0) * 100).toFixed(1)}%</td>
                              <td>{((m.FT_Transformer_v3 || 0) * 100).toFixed(1)}%</td>
                              <td>{((m.GATv2_EGraphSAGE_v3 || 0) * 100).toFixed(1)}%</td>
                              <td>{((m.BiGRU_Temporal_v3 || 0) * 100).toFixed(1)}%</td>
                              <td style={{ color: 'var(--ovr-green)', fontWeight: 800 }}>
                                {((m.ROBUST_v3_MoE_Classifier || 0) * 100).toFixed(2)}%
                              </td>
                              <td style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>
                                {((m.ROBUST_v3_Plus_DECT_Conformal_Triage || 0) * 100).toFixed(2)}%
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {engineTab === 'conformal_shap' && (
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 18 }}>
                      <div className="ovr-cartridge">
                        <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.75rem', color: 'var(--ovr-acid)', marginBottom: 10 }}>
                          DECT v3 CONFORMAL TRIAGE BUDGET CURVES
                        </div>
                        <table className="ovr-table">
                          <thead>
                            <tr>
                              <th>Budget</th>
                              <th>Deferred Flows</th>
                              <th>Error Recall</th>
                              <th>FN Recall</th>
                              <th>Auto-Work Saved</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(dectCurves).map(([bKey, d]: [string, any]) => (
                              <tr key={bKey}>
                                <td style={{ color: 'var(--ovr-acid)', fontWeight: 800 }}>{bKey}</td>
                                <td>{d.deferred_flows}</td>
                                <td>{(d.error_recall_captured * 100).toFixed(2)}%</td>
                                <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                  {(d.false_negative_recall_captured * 100).toFixed(2)}%
                                </td>
                                <td>{(d.autonomous_work_saved * 100).toFixed(1)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      <div className="ovr-cartridge" style={{ maxHeight: 520, overflowY: 'auto' }}>
                        <div style={{ fontFamily: 'var(--ovr-mono)', fontSize: '0.75rem', color: 'var(--ovr-acid)', marginBottom: 10 }}>
                          TOP-25 GLOBAL FEATURE IMPORTANCES (82 FEATURES)
                        </div>
                        <table className="ovr-table">
                          <thead>
                            <tr>
                              <th>Rank</th>
                              <th>Feature Name</th>
                              <th>Importance</th>
                            </tr>
                          </thead>
                          <tbody>
                            {top25Features.map((f: any) => (
                              <tr key={f.rank}>
                                <td style={{ color: 'var(--ovr-acid)' }}>#{f.rank}</td>
                                <td>{f.feature}</td>
                                <td style={{ color: 'var(--ovr-green)', fontWeight: 700 }}>
                                  {(f.importance * 100).toFixed(2)}%
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </main>
          </div>
        </div>
      )}

      {/* ====================================================================
          SAAS AUTHENTICATION MODAL (GOOGLE OAUTH 2.0 + EMAIL 6-DIGIT OTP)
         ==================================================================== */}
      {showAuthModal && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(0, 0, 0, 0.82)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 100,
            padding: 20,
          }}
        >
          <div className="ovr-cartridge ovr-cartridge-acid" style={{ width: '100%', maxWidth: 480, padding: 24 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
              <span className="ovr-mono-tag acid">ROBUST // SAAS AUTHENTICATION</span>
              <button className="ovr-btn" style={{ padding: '3px 8px' }} onClick={() => setShowAuthModal(false)}>
                ✕
              </button>
            </div>

            <button
              className="ovr-btn ovr-btn-acid"
              style={{ width: '100%', marginBottom: 14 }}
              onClick={handleGoogleSignIn}
            >
              CONTINUE WITH GOOGLE OAUTH 2.0
            </button>

            <div style={{ display: 'flex', gap: 6, marginBottom: 14 }}>
              <button
                className={`ovr-btn ${authMode === 'signup' ? 'ovr-btn-green' : ''}`}
                style={{ flex: 1, fontSize: '0.68rem' }}
                onClick={() => setAuthMode('signup')}
              >
                EMAIL SIGNUP (OTP)
              </button>
              <button
                className={`ovr-btn ${authMode === 'verify' ? 'ovr-btn-green' : ''}`}
                style={{ flex: 1, fontSize: '0.68rem' }}
                onClick={() => setAuthMode('verify')}
              >
                VERIFY 6-DIGIT OTP
              </button>
            </div>

            {authMode === 'signup' && (
              <form onSubmit={handleEmailSignup} style={{ display: 'grid', gap: 10 }}>
                <input
                  type="text"
                  placeholder="Full Name"
                  value={authName}
                  onChange={(e) => setAuthName(e.target.value)}
                  style={{
                    padding: 10,
                    background: '#080808',
                    border: '1px solid #333',
                    color: '#fff',
                    fontFamily: 'var(--ovr-mono)',
                  }}
                />
                <input
                  type="email"
                  placeholder="Work Email"
                  value={authEmail}
                  onChange={(e) => setAuthEmail(e.target.value)}
                  style={{
                    padding: 10,
                    background: '#080808',
                    border: '1px solid #333',
                    color: '#fff',
                    fontFamily: 'var(--ovr-mono)',
                  }}
                />
                <input
                  type="password"
                  placeholder="Password"
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  style={{
                    padding: 10,
                    background: '#080808',
                    border: '1px solid #333',
                    color: '#fff',
                    fontFamily: 'var(--ovr-mono)',
                  }}
                />
                <button type="submit" className="ovr-btn ovr-btn-green">
                  SEND 6-DIGIT VERIFICATION OTP →
                </button>
              </form>
            )}

            {authMode === 'verify' && (
              <form onSubmit={handleVerifyOtp} style={{ display: 'grid', gap: 10 }}>
                {devOtpPreview && (
                  <div className="ovr-mono-tag acid">LOCAL DEV OTP CODE: {devOtpPreview}</div>
                )}
                <input
                  type="text"
                  placeholder="Enter 6-Digit OTP"
                  value={otpInput}
                  onChange={(e) => setOtpInput(e.target.value)}
                  style={{
                    padding: 10,
                    background: '#080808',
                    border: '1px solid #333',
                    color: 'var(--ovr-acid)',
                    fontFamily: 'var(--ovr-mono)',
                    fontSize: '1.1rem',
                    textAlign: 'center',
                  }}
                />
                <button type="submit" className="ovr-btn ovr-btn-acid">
                  VERIFY OTP &amp; ACTIVATE WORKSPACE
                </button>
              </form>
            )}

            {authMessage && (
              <div style={{ marginTop: 10, fontFamily: 'var(--ovr-mono)', fontSize: '0.72rem', color: 'var(--ovr-acid)' }}>
                {authMessage}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
