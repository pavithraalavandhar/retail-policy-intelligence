import { useCallback, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { useAuth0 } from '@auth0/auth0-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import './App.css'

type Citation = { evidence_id?: string; source_type?: string; document?: string; section?: string; page?: number | string; table?: string; record_id?: string | number }
type ProgressEvent = { retry_initiated?: boolean; revised_route?: string; evidence_sufficient?: boolean; stage: string; status: string; retry_count?: number; duration_ms?: number; route?: string; risk_level?: string; document_count?: number; sql_row_count?: number; validation_status?: string; findings_count?: number; policy_issues_count?: number; missing_information_count?: number; blocking_information_count?: number; requires_review?: boolean; response_status?: string; quality_scores?: Record<string, number> }
type ExecutionMetadata = { events?: ProgressEvent[]; route?: string; retry_count?: number; quality_scores?: { relevance?: number; faithfulness?: number; confidence?: number; passed?: boolean }; escalation?: { case_id?: string; escalation_id?: string } }
type ChatMessage = { role: 'user' | 'assistant'; content: string; citations?: Citation[]; status?: string; time: string; execution?: ExecutionMetadata }
type Session = { session_id: string; title: string | null; message_count: number; last_activity: string }
type SessionMessage = { question: string; answer: string; citations?: Citation[]; status?: string; created_at: string }
type QueryResult = ExecutionMetadata & { answer: string; citations?: Citation[]; status?: string; route?: string; session_id: string; escalation?: { case_id?: string; escalation_id?: string } }

const prompts = [
  'What are the requirements of GDPR Article 32?',
  'What is Nova Warehousing’s approval status?',
  'What monitoring should ABC Logistics receive based on its registry risk category?',
]

function friendlyError(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.'
}

type UploadResult = { filename: string; status: string; version?: number; total_chunks?: number }

type PolicyDocument = UploadResult & { document_id: string }
const DOCUMENT_PAGE_SIZE = 50

type ReviewDecision = 'approved' | 'edited' | 'rejected' | 'needs_more_information'
type ReviewCase = { escalation_id: string; question?: string; status: string; risk_level?: string; priority?: string; recommended_reviewer?: string; created_at?: string; preliminary_answer?: string; review_reasons?: string[]; evidence?: unknown; findings?: unknown; summary?: string; open_questions?: unknown; policy_issues?: unknown }

function App() {
  const { getAccessTokenSilently, isAuthenticated, isLoading, loginWithRedirect, logout, user, error: auth0Error } = useAuth0()
  const [roles, setRoles] = useState<string[]>([])
  const [page, setPage] = useState<'chat' | 'documents' | 'reviews'>('chat')
  const [file, setFile] = useState<File | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [uploaded, setUploaded] = useState<UploadResult | null>(null)
  const isAdmin = roles.includes('admin')
  const [cases, setCases] = useState<ReviewCase[]>([])
  const [reviewFilter, setReviewFilter] = useState('pending_human_review')
  const [reviewRefresh, setReviewRefresh] = useState(0)
  const [reviewLoading, setReviewLoading] = useState(false)
  const [reviewError, setReviewError] = useState('')
  const [reviewNotice, setReviewNotice] = useState('')
  const [reviewBusy, setReviewBusy] = useState(false)
  const [selectedCase, setSelectedCase] = useState<ReviewCase | null>(null)
  const [decision, setDecision] = useState<ReviewDecision>('approved')
  const [comments, setComments] = useState('')
  const [editedAnswer, setEditedAnswer] = useState('')
  const [documents, setDocuments] = useState<PolicyDocument[]>([])
  const [documentTotal, setDocumentTotal] = useState(0)
  const [documentOffset, setDocumentOffset] = useState(0)
  const [documentLoading, setDocumentLoading] = useState(false)
  const [documentError, setDocumentError] = useState('')
  const [documentRefresh, setDocumentRefresh] = useState(0)
  const [sessions, setSessions] = useState<Session[]>([])
  const [activeId, setActiveId] = useState('')
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [draft, setDraft] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [loginError, setLoginError] = useState('')
  const [executionOpen, setExecutionOpen] = useState(false)
  const [liveEvents, setLiveEvents] = useState<ProgressEvent[]>([])
  const [streaming, setStreaming] = useState(false)
  const latestAnswer = [...messages].reverse().find(message => message.role === 'assistant')
  const skipLoadRef = useRef('')
  const bottomRef = useRef<HTMLDivElement>(null)

  const api = useCallback(async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
    const token = await getAccessTokenSilently({ authorizationParams: { audience: import.meta.env.VITE_AUTH0_AUDIENCE } })
    const response = await fetch(`/api${path}`, {
      ...init,
      headers: { ...(init.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }), Authorization: `Bearer ${token}`, ...init.headers },
    })
    if (!response.ok) {
      let message = `Request failed (${response.status})`
      try { const body = await response.json(); message = body.detail || message } catch { /* non JSON error */ }
      throw new Error(message)
    }
    return response.json() as Promise<T>
  }, [getAccessTokenSilently])

  useEffect(() => {
    let active = true
    setRoles([])
    setPage('chat')
    if (isAuthenticated) void api<{ roles: string[] }>('/auth/me').then(result => {
      if (active) { const verifiedRoles = Array.isArray(result.roles) ? result.roles : []; setRoles(verifiedRoles); setPage(verifiedRoles.includes('admin') ? 'documents' : 'chat') }
    }).catch(reason => { if (active) setError(friendlyError(reason)) })
    return () => { active = false }
  }, [api, isAuthenticated, user?.sub])

  useEffect(() => {
    if (!isAuthenticated || !isAdmin || page !== 'documents') return
    let active = true
    const controller = new AbortController()
    setDocumentLoading(true); setDocumentError(''); setDocuments([])
    void api<{ total: number; documents: PolicyDocument[] }>(`/documents?limit=${DOCUMENT_PAGE_SIZE}&offset=${documentOffset}`, { signal: controller.signal })
      .then(result => { if (active) { setDocuments(result.documents); setDocumentTotal(result.total) } })
      .catch(reason => { if (active) setDocumentError(friendlyError(reason)) })
      .finally(() => { if (active) setDocumentLoading(false) })
    return () => { active = false; controller.abort() }
  }, [api, isAuthenticated, isAdmin, page, documentOffset, documentRefresh])

  useEffect(() => {
    if (!isAuthenticated || !isAdmin || page !== 'reviews') return
    let active = true
    const controller = new AbortController()
    setReviewLoading(true); setReviewError(''); setCases([]); setSelectedCase(null)
    void api<{ cases: ReviewCase[] }>(`/reviews${reviewFilter ? `?status=${encodeURIComponent(reviewFilter)}` : ''}`, { signal: controller.signal })
      .then(result => { if (active) setCases(result.cases) })
      .catch(reason => { if (active) setReviewError(friendlyError(reason)) })
      .finally(() => { if (active) setReviewLoading(false) })
    return () => { active = false; controller.abort() }
  }, [api, isAuthenticated, isAdmin, page, reviewFilter, reviewRefresh])

  async function submitReview(event: FormEvent) {
    event.preventDefault()
    if (!isAdmin || !selectedCase || selectedCase.status !== 'pending_human_review' || reviewBusy || (decision === 'edited' && !editedAnswer.trim())) return
    if (!window.confirm(`Submit review decision: ${decision.replace(/_/g, ' ')}?`)) return
    setReviewBusy(true); setReviewError(''); setReviewNotice('')
    try {
      const response = await api<{ result: { status?: string } }>(`/reviews/${encodeURIComponent(selectedCase.escalation_id)}/decision`, { method: 'POST', body: JSON.stringify({ decision, comments, edited_answer: decision === 'edited' ? editedAnswer.trim() : null }) })
      setReviewNotice(`Decision processed. Result: ${response.result?.status || 'status unavailable'}.`)
      setReviewRefresh(value => value + 1)
    } catch (reason) { setReviewError(friendlyError(reason)) }
    finally { setReviewBusy(false) }
  }

  async function uploadDocument(event: FormEvent) {
    event.preventDefault()
    if (!isAdmin || !file || uploading) return
    setUploadError(''); setUploaded(null)
    if (!file.name.toLowerCase().endsWith('.pdf') || !file.size || file.size > 10 * 1024 * 1024) {
      setUploadError('Select a non-empty PDF file up to 10 MB.'); return
    }
    setUploading(true)
    try {
      const data = new FormData()
      data.append('file', file)
      setUploaded(await api<UploadResult>('/documents/upload', { method: 'POST', body: data }))
      setFile(null)
    } catch (reason) { setUploadError(friendlyError(reason)) }
    finally { setUploading(false); setDocumentOffset(0); setDocumentRefresh(value => value + 1) }
  }

  async function streamQuery(query: string, sessionId: string): Promise<{ result: QueryResult; events: ProgressEvent[] }> {
    const token = await getAccessTokenSilently({ authorizationParams: { audience: import.meta.env.VITE_AUTH0_AUDIENCE } })
    const response = await fetch('/api/query/stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', Authorization: `Bearer ${token}` },
      body: JSON.stringify({ query, session_id: sessionId || null }),
    })
    if (!response.ok || !response.body || !response.headers.get('content-type')?.includes('text/event-stream')) throw new Error(`Streaming request failed (${response.status}).`)
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    const events: ProgressEvent[] = []
    let buffer = ''
    let result: QueryResult | undefined
    function consume(frame: string) {
      const lines = frame.split(/\r?\n/)
      const kind = lines.find(line => line.startsWith('event:'))?.slice(6).trim()
      const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n')
      if (!data) return
      if (kind === 'progress') {
        const event = JSON.parse(data) as ProgressEvent
        events.push(event)
        setLiveEvents([...events])
      } else if (kind === 'result') result = JSON.parse(data) as QueryResult
      else if (kind === 'error') throw new Error('Unable to process this request.')
    }
    try {
      while (true) {
        const { done, value } = await reader.read()
        buffer += decoder.decode(value, { stream: !done })
        const frames = buffer.split(/\r?\n\r?\n/)
        buffer = frames.pop() || ''
        frames.forEach(consume)
        if (done) { if (buffer.trim()) consume(buffer); break }
      }
    } finally { await reader.cancel().catch(() => undefined); reader.releaseLock() }
    if (!result) throw new Error('Connection ended before the answer arrived. Check conversation history before retrying.')
    return { result, events }
  }

  const refreshSessions = useCallback(async (selectLatest = false) => {
    const result = await api<{ sessions: Session[] }>('/sessions')
    setSessions(result.sessions)
    if (selectLatest && result.sessions[0]) setActiveId(result.sessions[0].session_id)
    return result.sessions
  }, [api])

  const loadMessages = useCallback(async (sessionId: string, signal: AbortSignal) => {
    const result = await api<{ messages: SessionMessage[] }>(`/sessions/${sessionId}/messages`, { signal })
    if (signal.aborted) return
    setMessages(result.messages.flatMap((item) => [
      { role: 'user' as const, content: item.question, time: new Date(item.created_at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) },
      { role: 'assistant' as const, content: item.answer, citations: item.citations, status: item.status, time: new Date(item.created_at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) },
    ]))
  }, [api])

  useEffect(() => {
    if (!isAuthenticated) { setSessions([]); setActiveId(''); setMessages([]); return }
    void refreshSessions().catch((reason) => setError(friendlyError(reason)))
  }, [isAuthenticated, refreshSessions])

  useEffect(() => {
    if (skipLoadRef.current === activeId && activeId) { skipLoadRef.current = ''; return }
    if (!activeId || page !== 'chat') return
    const controller = new AbortController()
    void loadMessages(activeId, controller.signal).catch(reason => { if (!controller.signal.aborted) setError(friendlyError(reason)) })
    return () => controller.abort()
  }, [activeId, page, loadMessages])
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, busy])

  function beginLogin() {
    setLoginError('')
    void loginWithRedirect().catch((reason: unknown) => setLoginError(friendlyError(reason)))
  }

  function newSession() {
    if (busy || uploading || reviewBusy) return
    setPage('chat'); setActiveId(''); setMessages([]); setDraft(''); setError('')
    setExecutionOpen(false); setLiveEvents([]); skipLoadRef.current = ''
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    const query = draft.trim()
    if (!query || busy) return
    setBusy(true); setError('')
    setLiveEvents([]); setStreaming(true); setExecutionOpen(true)
    const currentId = activeId
    setMessages((previous) => [...previous, { role: 'user', content: query, time: new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) }])
    setDraft('')
    try {
      const { result, events } = await streamQuery(query, currentId)
      setMessages((previous) => [...previous, { role: 'assistant', content: result.answer, citations: result.citations, status: result.status, execution: { events, route: result.route, retry_count: result.retry_count, quality_scores: result.quality_scores, escalation: result.escalation }, time: new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) }])
      if (!currentId && result.session_id) { skipLoadRef.current = result.session_id; setActiveId(result.session_id) }
      await refreshSessions().catch(reason => setError(friendlyError(reason)))
    } catch (reason) {
      setError(friendlyError(reason))
      setMessages((previous) => previous.slice(0, -1))
      setDraft(query)
    } finally { setBusy(false); setStreaming(false) }
  }

  const stageEvents = streaming ? liveEvents : latestAnswer?.execution?.events || []
  const stages = Array.from(new Map(stageEvents.map(event => [`${event.stage}-${event.stage === 'Reflection Agent' ? 0 : event.retry_count ?? 0}`, event])).values())

  if (isLoading) return <div className="auth-stage"><div className="auth-card"><div className="brand-mark">RP</div><p>Preparing your policy workspace…</p></div></div>

  if (!isAuthenticated) return (
    <div className="auth-stage retail-login">
      <div className="login-layout">
        <section className="login-intro">
          <div className="login-brand"><svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 3h2l3 12h11l3-9H6"/><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/></svg> RetailDesk</div>
          <div className="login-illustration" aria-hidden="true">
            <svg viewBox="0 0 320 190" fill="none"><circle cx="160" cy="95" r="88" fill="#ffffff" opacity=".09"/><path d="M48 82h224v88H48z" fill="#e3efff"/><path d="M39 82l19-42h204l19 42z" fill="#80b7ff"/><path d="M39 82h242v15H39z" fill="#fff"/><path d="M60 40h25L74 82H39zm51 0h25l-4 42h-34zm51 0h25l5 42h-34zm51 0h25l18 42h-34z" fill="#3675d6"/><rect x="72" y="109" width="67" height="44" rx="4" fill="#8dbcf5"/><rect x="181" y="105" width="47" height="65" rx="4" fill="#477fca"/><path d="M105 109v44m-33-22h67" stroke="white" strokeWidth="3"/><rect x="102" y="13" width="116" height="30" rx="6" fill="#fff"/><text x="160" y="33" textAnchor="middle" fill="#17467e" fontSize="16" fontWeight="800">RETAIL</text><circle cx="267" cy="130" r="28" fill="#2864c5" stroke="#fff" strokeWidth="3"/><path d="M254 130l9 9 17-19" stroke="white" strokeWidth="4" strokeLinecap="round" strokeLinejoin="round"/></svg>
          </div>
          <h1>Retail Policy Intelligence and Decision Support System</h1>
          <p>Intelligent policy assistance for enterprise compliance and informed decision-making.</p>
        </section>
        <div className="auth-card login-card">
          <div className="brand-mark"><svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 3h2l3 12h11l3-9H6"/><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/></svg></div>
          <div className="eyebrow">ENTERPRISE POLICY ASSISTANT</div>
          <h1>Welcome to RetailDesk</h1>
          <p>Access your intelligent policy and compliance workspace.</p>
          {(auth0Error || loginError) && <div className="auth-error" role="alert">{auth0Error?.message || loginError}</div>}
          <button className="button primary full" onClick={beginLogin}>Sign in</button>
          <div className="auth-footnote">Secure access for authorized team members</div>
        </div>
      </div>
    </div>
  )

  return (
    <div className={`app-shell ${executionOpen && page === 'chat' ? 'execution-open' : ''}`}>
      <aside className="sidebar">
        <div className="brand"><div className="brand-mark small">RD</div><div><strong>RetailDesk</strong><span>Store policy assistant</span></div></div>
        {isAdmin && <nav aria-label="Admin navigation" style={{display: 'grid', gap: 6, marginBottom: 16}}>
          <div className="history-label">Administration</div>
          <button className={`session-item ${page === 'chat' ? 'selected' : ''}`} disabled={busy || uploading || reviewBusy} onClick={newSession}>Chat</button>
          <button className={`session-item ${page === 'documents' ? 'selected' : ''}`} disabled={busy || uploading || reviewBusy} onClick={() => { setDocumentOffset(0); setPage('documents') }}>Documents</button>
          <button className={`session-item ${page === 'reviews' ? 'selected' : ''}`} disabled={busy || uploading || reviewBusy} onClick={() => { setReviewNotice(''); setSelectedCase(null); setPage('reviews') }}>Human Handoff</button>
        </nav>}
        {page === 'chat' && <>
        <button className="button new-chat" onClick={() => { setPage('chat'); void newSession() }} disabled={busy || uploading || reviewBusy}>＋ New conversation</button>
        <div className="history-label">Your conversations</div>
        <div className="session-list">
          {sessions.length ? sessions.map((session) => <button key={session.session_id} className={`session-item ${activeId === session.session_id ? 'selected' : ''}`} disabled={busy || uploading || reviewBusy} onClick={() => { setPage('chat'); setActiveId(session.session_id) }}>
            <span className="session-name">{session.title || 'Policy conversation'}</span><span className="session-date">{new Date(session.last_activity).toLocaleDateString()}</span>
          </button>) : <p className="empty-history">Your conversations will appear here.</p>}
        </div>
        </>}
        <div className="sidebar-bottom"><div className="security-note"><span>◆</span> Answers cite approved policy and permitted records.</div><button className="signout" onClick={() => logout({ logoutParams: { returnTo: window.location.origin } })}>Sign out</button></div>
      </aside>

      {page === 'reviews' && isAdmin ? <main className="main-panel review-page">
        <header className="topbar"><h2>{selectedCase ? 'Case details' : 'Human Handoff'}</h2>{selectedCase ? <button className="execution-toggle" disabled={reviewBusy} onClick={() => { setSelectedCase(null); setReviewError(''); setReviewNotice('') }}>← Back to cases</button> : <button className="execution-toggle" disabled={reviewBusy || reviewLoading} onClick={() => setReviewRefresh(value => value + 1)}>Refresh</button>}</header>
        <section key={selectedCase?.escalation_id || 'case-list'} className="conversation" style={{padding: '24px 0', gap: 12}}>
          {!selectedCase && <div style={{display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap'}}><label htmlFor="review-filter">Cases</label><select id="review-filter" value={reviewFilter} disabled={reviewBusy} onChange={event => { setReviewNotice(''); setReviewFilter(event.target.value) }}><option value="pending_human_review">Pending review</option><option value="">All authorized cases</option></select><span>{cases.length} cases returned</span></div>}
          {reviewError && <div className="error-message" role="alert">{reviewError}</div>}
          {reviewNotice && <p role="status">{reviewNotice}</p>}
          {!selectedCase && (reviewLoading ? <p role="status">Loading cases…</p> : cases.length ? <div className="markdown-content"><div className="table-scroll"><table style={{background: '#fff'}}><thead><tr><th>Question</th><th>Risk</th><th>Reviewer</th><th>Status</th><th>Action</th></tr></thead><tbody>{cases.map(item => <tr key={item.escalation_id}><td>{item.question || item.escalation_id}</td><td>{item.risk_level || '—'}</td><td>{item.recommended_reviewer || '—'}</td><td>{item.status.replace(/_/g, ' ')}</td><td><button className="execution-toggle" disabled={reviewBusy} onClick={() => { setSelectedCase(item); setDecision('approved'); setComments(''); setEditedAnswer(item.preliminary_answer || ''); setReviewError(''); setReviewNotice('') }}>View case</button></td></tr>)}</tbody></table></div></div> : !reviewError && <p>No authorized cases found.</p>)}
          {selectedCase && <article className="message-content markdown-content" style={{display: 'grid', gap: 12}}>
            <h3>Case details</h3><p>{selectedCase.escalation_id}</p><p><strong>Question:</strong> {selectedCase.question}</p><p><strong>Priority:</strong> {selectedCase.priority || 'Unavailable'}</p>
            <h4>Review reasons</h4>{selectedCase.review_reasons?.length ? <ul>{selectedCase.review_reasons.map((reason, index) => <li key={index}>{reason}</li>)}</ul> : <p>No reasons supplied.</p>}
            <h4>Preliminary answer</h4><ReactMarkdown remarkPlugins={[remarkGfm]} components={{img: () => null}}>{selectedCase.preliminary_answer || 'No preliminary answer supplied.'}</ReactMarkdown>
            {([['Reviewer summary', selectedCase.summary], ['Open questions', selectedCase.open_questions], ['Policy findings', selectedCase.findings], ['Policy issues', selectedCase.policy_issues], ['Supporting evidence', selectedCase.evidence]] as const).map(([label, value]) => value != null && <details className="citations" key={label}><summary className="citation-title">{label}</summary><pre style={{whiteSpace: 'pre-wrap', overflowWrap: 'anywhere'}}>{JSON.stringify(value, null, 2)}</pre></details>)}
            {selectedCase.status === 'pending_human_review' && <form onSubmit={event => void submitReview(event)} style={{display: 'grid', gap: 12}}><label htmlFor="review-decision">Review decision</label><select id="review-decision" value={decision} disabled={reviewBusy} onChange={event => setDecision(event.target.value as ReviewDecision)}><option value="approved">Approve</option><option value="edited">Edit answer</option><option value="rejected">Reject</option><option value="needs_more_information">Request more information</option></select>{decision === 'edited' && <><label htmlFor="edited-answer">Edited answer</label><textarea id="edited-answer" rows={8} required value={editedAnswer} disabled={reviewBusy} onChange={event => setEditedAnswer(event.target.value)} /></>}<label htmlFor="review-comments">Comments</label><textarea id="review-comments" rows={3} value={comments} disabled={reviewBusy} onChange={event => setComments(event.target.value)} /><button className="button primary" disabled={reviewBusy || (decision === 'edited' && !editedAnswer.trim())}>{reviewBusy ? 'Processing…' : 'Submit decision'}</button></form>}
          </article>}
        </section>
      </main> : page === 'documents'  && isAdmin ? <main className="main-panel">
        <header className="topbar"><h2>Documents</h2></header>
        <section className="conversation documents-page">
          <div className="document-upload-section"><h3>Upload Document</h3><p>Upload a PDF up to 10 MB for indexing.</p>
            <form onSubmit={event => void uploadDocument(event)} style={{display: 'grid', gap: 20, padding: 24, border: '1px solid #dce3ed', borderRadius: 12, background: '#fff'}}>
              <label htmlFor="policy-pdf">Policy document</label>
              <input key={uploaded ? 'uploaded' : 'select'} id="policy-pdf" type="file" accept=".pdf,application/pdf" disabled={uploading} onChange={event => { setFile(event.target.files?.[0] || null); setUploaded(null); setUploadError('') }} />
              {file && <p>{file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB</p>}
              <button className="button primary" type="submit" disabled={!file || uploading}>{uploading ? 'Processing and indexing…' : 'Upload and index'}</button>
              {uploading && <p role="status">Waiting for the server to finish indexing. Please keep this page open.</p>}
              {uploadError && <div className="error-message" role="alert">{uploadError}</div>}
              {uploaded && <div role="status"><h3>{uploaded.status === 'duplicate' ? 'Document already exists' : uploaded.status === 'indexed' ? 'Document indexed successfully' : uploaded.status}</h3><p>{uploaded.filename}</p><dl className="execution-metadata"><dt>Version</dt><dd>{uploaded.version ?? 'Unavailable'}</dd><dt>Chunks</dt><dd>{uploaded.total_chunks ?? 'Unavailable'}</dd><dt>Status</dt><dd>{uploaded.status}</dd></dl></div>}
            </form>
          </div>
          <div className="document-list-heading"><h3>List of Documents</h3></div>
          <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap'}}><p>{documentLoading || documentError ? 'Policy documents' : `${documentTotal} document records`}</p><button className="execution-toggle" disabled={documentLoading} onClick={() => setDocumentRefresh(value => value + 1)}>Refresh</button></div>
          {documentLoading ? <p role="status">Loading documents…</p> : documentError ? <div className="error-message" role="alert">{documentError}</div> : documents.length ? <div className="markdown-content"><div className="table-scroll"><table style={{background: '#fff'}}><thead><tr><th>Document name</th><th>Version</th><th>Chunks</th><th>Status</th></tr></thead><tbody>{documents.map(doc => <tr key={doc.document_id}><td>{doc.filename}</td><td>{doc.version == null ? '—' : `v${doc.version}`}</td><td>{doc.total_chunks ?? '—'}</td><td><span style={{marginTop: 0}} className={`response-status status-${doc.status === 'indexed' ? 'completed' : doc.status === 'processing' ? 'unverified' : doc.status}`}>{doc.status}</span></td></tr>)}</tbody></table></div></div> : <p>No documents found on this page.</p>}
          <div style={{display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap'}}><button className="execution-toggle" disabled={documentLoading || documentOffset === 0} onClick={() => setDocumentOffset(value => Math.max(0, value - DOCUMENT_PAGE_SIZE))}>Previous</button><span>Page {Math.floor(documentOffset / DOCUMENT_PAGE_SIZE) + 1}</span><button className="execution-toggle" disabled={documentLoading || !!documentError || documentOffset + DOCUMENT_PAGE_SIZE >= documentTotal} onClick={() => setDocumentOffset(value => value + DOCUMENT_PAGE_SIZE)}>Next</button></div>
        </section>
      </main> : <main className="main-panel">
        <header className="topbar"><div><h2>Good {new Date().getHours() < 12 ? 'morning' : new Date().getHours() < 17 ? 'afternoon' : 'evening'}</h2></div><div className="account"><button className="execution-toggle" aria-expanded={executionOpen} onClick={() => setExecutionOpen(value => !value)}>Execution details</button><span className="avatar profile-avatar" tabIndex={0} data-email={user?.email || user?.name || "Authorized user"} aria-label={user?.email || user?.name || "Authorized user"}>{(user?.name || user?.email || 'U').slice(0, 1).toUpperCase()}</span></div></header>
        <section className="conversation">
          {messages.length === 0 ? <div className="welcome">
            <div className="welcome-icon"><svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M3 3h2l3 12h11l3-9H6"/><circle cx="9" cy="20" r="1.5"/><circle cx="18" cy="20" r="1.5"/></svg></div><div className="eyebrow">RETAIL STORE POLICY DESK</div><h1>What do you need for your retail store?</h1><p>Get evidence-backed guidance on supplier standards, customer data, returns, safety, and everyday retail operations.</p>
            <div className="prompt-grid">{prompts.map((prompt) => <button key={prompt} onClick={() => setDraft(prompt)}>{prompt}<span>↗</span></button>)}</div>
          </div> : <div className="message-list">{messages.map((message, index) => <article key={`${index}-${message.time}`} className={`message ${message.role}`}>
            <div className="message-avatar">{message.role === 'assistant' ? 'RP' : (user?.name || 'Y').slice(0, 1).toUpperCase()}</div><div className="message-body"><div className="message-label">{message.role === 'assistant' ? 'Policy assistant' : 'You'} <time>{message.time}</time></div><div className={`message-content ${message.role === 'assistant' ? 'markdown-content' : ''}`}>{message.role === 'assistant' ? <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>, img: () => null, hr: () => null }}>{message.content}</ReactMarkdown> : message.content}</div>
              {message.role === 'assistant' && message.status && <span className={`response-status status-${message.status}`}>{message.status === 'completed' ? 'Verified' : message.status === 'unverified' ? 'Unverified' : message.status.replace(/_/g, ' ')}</span>}
              {message.status === 'pending_human_review' && <div className="review-notice">This request is awaiting authorized human review.</div>}
              {!!message.citations?.length && <details className="citations"><summary className="citation-title">Sources ({message.citations.length})</summary><div className="citation-list">{message.citations.map((citation, citationIndex) => <div className="citation" key={`${citation.evidence_id || citation.document || citation.table}-${citationIndex}`}><span className="source-icon">{citation.source_type === 'database' ? '▦' : '§'}</span><span>{citation.document || citation.table || 'Policy source'}{citation.section ? ` · ${citation.section}` : ''}{citation.page ? ` · p. ${citation.page}` : ''}{citation.record_id ? ` · ${citation.record_id}` : ''}</span></div>)}</div></details>}
            </div></article>)}{busy && <div className="thinking"><span className="spinner" /> Reviewing policies and evidence…</div>}<div ref={bottomRef} /></div>}
        </section>
        {error && <div className="error-message">{error}</div>}
        <form className="composer" onSubmit={(event) => void submit(event)}><textarea value={draft} onChange={(event) => setDraft(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); void submit(event) } }} placeholder="Ask about a retail policy…" rows={1} disabled={busy} /><button type="submit" disabled={busy || !draft.trim()} aria-label="Send question">↑</button><div className="composer-hint">AI-generated guidance can be incomplete. Verify important decisions against the cited policy.</div></form>
        <footer className="footer">Signed in as {user?.email || user?.name || 'authorized user'} <span>·</span> Retail Policy Intelligence</footer>
      </main>}
      {page === 'chat' && executionOpen && <aside className="execution-panel" aria-label="Execution details">
        <header className="execution-header"><h3>Execution details</h3><button onClick={() => setExecutionOpen(false)} aria-label="Close execution details">×</button></header>
        {streaming && <p role="status">Processing request…</p>}
        {stages.map((stage, index) => <details key={`${stage.stage}-${stage.stage === 'Reflection Agent' ? 0 : stage.retry_count ?? 0}-${index}`} open className="citations">
          <summary className="citation-title">{stage.stage} · {stage.status}{stage.stage !== 'Reflection Agent' && stage.retry_count ? ' · Retry' : ''}</summary>
          <dl className="execution-metadata">
            {stage.retry_initiated && <><dt>Retry initiated</dt><dd>1</dd></>}
            {stage.revised_route && <><dt>Revised route</dt><dd>{stage.revised_route}</dd></>}
            {stage.evidence_sufficient != null && <><dt>Evidence sufficiency</dt><dd>{stage.evidence_sufficient ? 'Passed' : 'Failed'}</dd></>}
            {stage.duration_ms != null && <><dt>Duration</dt><dd>{(stage.duration_ms / 1000).toFixed(2)} s</dd></>}
            {([['Route', stage.route], ['Risk', stage.risk_level], ['Policy chunks', stage.document_count], ['SQL rows', stage.sql_row_count], ['Validation', stage.validation_status], ['Findings', stage.findings_count], ['Policy issues', stage.policy_issues_count], ['Missing information', stage.missing_information_count], ['Blocking information', stage.blocking_information_count], ['Human review', stage.requires_review == null ? undefined : stage.requires_review ? 'Required' : 'Not required'], ['Response', stage.response_status]] as const).filter(([, value]) => value != null).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
            {Object.entries(stage.quality_scores || {}).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}
          </dl>
        </details>)}
        {!streaming && (latestAnswer ? <>
          <p>Latest response</p>
          <dl className="execution-metadata">
            <dt>Status</dt><dd>{latestAnswer.status?.replace(/_/g, ' ') || 'Unavailable'}</dd>
            <dt>Retrieval route</dt><dd>{latestAnswer.execution?.route || 'Unavailable'}</dd>
            <dt>Retries</dt><dd>{latestAnswer.execution?.retry_count ?? 'Unavailable'}</dd>
            {(latestAnswer.execution?.escalation?.escalation_id || latestAnswer.execution?.escalation?.case_id) && <><dt>Review case</dt><dd>{latestAnswer.execution?.escalation?.escalation_id || latestAnswer.execution?.escalation?.case_id}</dd></>}
          </dl>
          <h4>Quality check</h4>
          {latestAnswer.execution?.quality_scores ? <dl className="execution-metadata">{(['relevance', 'faithfulness', 'confidence'] as const).map(key => <div key={key}><dt>{key}</dt><dd>{latestAnswer.execution?.quality_scores?.[key] ?? 'Unavailable'}</dd></div>)}</dl> : <p>Quality scores unavailable.</p>}
        </> : <p>Submit a question to view available execution details.</p>)}
      </aside>}
    </div>
  )
}

export default App
