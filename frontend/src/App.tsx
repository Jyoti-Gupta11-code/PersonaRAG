import { useEffect, useRef, useState } from 'react'
import type { FormEvent, KeyboardEvent } from 'react'
import { ArrowDownLeft, ArrowRight, ArrowUp, BookOpen, Braces, FileText, Layers, RotateCcw, Sparkles } from 'lucide-react'
import { ask, isAnswer } from './api'
import type { Answer } from './api'

const examples = [
  { icon: Braces, label: 'Technical skills', question: 'Which programming languages does the candidate know?' },
  { icon: Layers, label: 'Projects', question: 'What projects has the candidate worked on?' },
  { icon: BookOpen, label: 'Research', question: 'What research has the candidate worked on?' },
]

const notices = {
  partially_answered: 'Partially answered',
  insufficient_evidence: 'Insufficient evidence',
  privacy_restricted: 'Privacy restriction',
}

interface Turn {
  id: number
  question: string
  answer?: Answer
  error?: string
}

const HISTORY_KEY = 'personarag.chat.v1'
const INTERRUPTED = 'The request was interrupted. You can retry it.'
const CREDENTIAL = /\b(?:gsk_|sk-|gh[pousr]_|github_pat_|AKIA)[\w-]+|\bBearer\s+\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:password|api[ _-]?key|token)\s*[:=]\s*\S+/i

function forStorage(turn: Turn): Turn {
  const answer = turn.answer
  return {
    id: turn.id,
    question: turn.question,
    error: turn.error,
    answer: answer && {
      answer: answer.answer,
      status: answer.status,
      citations: answer.citations.map(({ citation_id, file_name, chunk_id, page_number, title, section }) => ({
        citation_id, file_name, chunk_id, page_number,
        title: typeof title === 'string' ? title : '',
        section: typeof section === 'string' ? section : '',
      })),
      unsupported_parts: answer.unsupported_parts,
      warnings: answer.warnings,
    },
  }
}

function restoreTurns(): Turn[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? '[]')
    if (!Array.isArray(saved)) return []
    return saved.filter((turn): turn is Turn =>
      turn && Number.isSafeInteger(turn.id) && typeof turn.question === 'string',
    ).map(turn => ({
      id: turn.id,
      question: turn.question,
      answer: isAnswer(turn.answer) ? turn.answer : undefined,
      error: isAnswer(turn.answer) ? undefined : typeof turn.error === 'string' ? turn.error : INTERRUPTED,
    })).map(forStorage).filter(canSave)
  } catch {
    return []
  }
}

function canSave(turn: Turn) {
  if (turn.answer?.status === 'privacy_restricted') return false
  const fields = [
    turn.question, turn.error, turn.answer?.answer,
    ...(turn.answer?.warnings ?? []), ...(turn.answer?.unsupported_parts ?? []),
    ...(turn.answer?.citations.flatMap(source => [source.file_name, source.title, source.section]) ?? []),
  ]
  return fields.every(value => !value || !CREDENTIAL.test(value.normalize('NFKC')))
}

function Reply({ answer }: { answer: Answer }) {
  return <>
    {answer.status !== 'answered' && <p className="notice">{notices[answer.status]}</p>}
    <p className="whitespace-pre-wrap break-words">{answer.answer}</p>
    {answer.unsupported_parts.length > 0 && <div className="reply-detail">
      <h3>Unanswered</h3>
      <ul>{answer.unsupported_parts.map((part, index) => <li key={index}>{part}</li>)}</ul>
    </div>}
    {answer.warnings.length > 0 && <div className="reply-detail">
      <h3>Warnings</h3>
      <ul>{answer.warnings.map((warning, index) => <li key={index}>{warning}</li>)}</ul>
    </div>}
    {answer.citations.length > 0 && <div className="reply-detail">
      <h3>Sources</h3>
      <ul className="sources">{answer.citations.map((source) =>
        <li key={source.citation_id + source.chunk_id}>
          <FileText size={15} aria-hidden="true" />
          <span><strong>{source.citation_id}</strong> {source.file_name}
            {source.page_number != null && <small> · Page {source.page_number}</small>}
          </span>
        </li>
      )}</ul>
    </div>}
  </>
}

export default function App() {
  const [draft, setDraft] = useState('')
  const [turns, setTurns] = useState<Turn[]>(restoreTurns)
  const [pending, setPending] = useState(false)
  const [working, setWorking] = useState(false)
  const [storageAvailable, setStorageAvailable] = useState(true)
  const active = useRef<AbortController | null>(null)
  const nextId = useRef(turns.reduce((max, turn) => Math.max(max, turn.id), 0))
  const input = useRef<HTMLTextAreaElement>(null)
  const latest = useRef<HTMLDivElement>(null)
  const focusAfterReply = useRef(false)

  useEffect(() => {
    try {
      const saved = turns.map(forStorage).filter(canSave)
      if (saved.length) localStorage.setItem(HISTORY_KEY, JSON.stringify(saved))
      else localStorage.removeItem(HISTORY_KEY)
    } catch {
      setStorageAvailable(false)
    }
  }, [turns])

  useEffect(() => {
    latest.current?.scrollIntoView({ block: 'end' })
    if (!pending && focusAfterReply.current) {
      focusAfterReply.current = false
      if (document.activeElement === document.body) input.current?.focus({ preventScroll: true })
    }
  }, [turns, pending])

  async function send(question: string, retryId?: number) {
    const trimmed = question.trim()
    if (!trimmed || active.current) return
    const controller = new AbortController()
    active.current = controller
    setWorking(false)
    setPending(true)
    if (retryId === undefined) setDraft('')
    const id = retryId ?? ++nextId.current
    const history = turns.filter(item => item.id < id && canSave(item) && item.answer &&
      (item.answer.status === 'answered' || item.answer.status === 'partially_answered') &&
      item.question.length <= 2048).slice(-4).map(item => item.question)
    const turn = { id, question: trimmed }
    setTurns(items => retryId === undefined ? [...items, turn] : items.map(item => item.id === id ? turn : item))
    try {
      const answer = await ask(trimmed, history, controller.signal, () => setWorking(true))
      controller.signal.throwIfAborted()
      setTurns(items => items.map(item => item.id === id ? { ...item, answer } : item))
    } catch (error) {
      const message = controller.signal.aborted ? 'Request cancelled. You can retry it.' :
        error instanceof Error ? error.message : 'Something went wrong. Try again.'
      setTurns(items => items.map(item => item.id === id ? { ...item, error: message } : item))
    } finally {
      active.current = null
      focusAfterReply.current = true
      setPending(false)
    }
  }

  function resetChat() {
    setTurns([])
    setDraft('')
    input.current?.focus()
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    void send(draft)
  }

  function onInputKey(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault()
      event.currentTarget.form?.requestSubmit()
    }
  }

  return <div className="app-shell">
    <header className="top-bar">
      <div className="top-content">
        <div className="brand"><span className="brand-mark"><Layers size={19} aria-hidden="true" /></span>PersonaRAG</div>
        {turns.length > 0 && <div className="flex flex-wrap justify-end gap-2">
          <button className="new-chat" disabled={pending} onClick={resetChat}>New chat</button>
          <button className="new-chat" disabled={pending} onClick={() => {
            if (window.confirm('Delete the saved conversation from this device?')) resetChat()
          }}>Clear history</button>
        </div>}
      </div>
    </header>

    <main className="workspace">
      {turns.length === 0 ? <section className="welcome" aria-labelledby="welcome-heading">
        <div className="welcome-mark"><Sparkles size={25} strokeWidth={1.5} aria-hidden="true" /></div>
        <h1 id="welcome-heading">Ask about the<br />candidate<span>.</span></h1>
        <p>Explore skills, projects, and research. Answers are based on the candidate’s approved documents.</p>
        <div className="examples" aria-label="Example questions">
          {examples.map(({ icon: Icon, label, question }) => <button key={label} onClick={() => {
            setDraft(question)
            input.current?.focus()
          }}>
            <div className="example-top"><Icon size={18} aria-hidden="true" /><ArrowDownLeft size={15} aria-hidden="true" /></div>
            <strong>{label}</strong><span>{question}</span>
          </button>)}
        </div>
      </section> : <section className="conversation" aria-label="Conversation" role="log">
        {turns.map(turn => <article key={turn.id} className="turn">
          <p className="question whitespace-pre-wrap break-words">{turn.question}</p>
          <div className="reply">
            <span className="reply-mark"><Sparkles size={16} aria-hidden="true" /></span>
            <div className="reply-body">
              <h2>PersonaRAG</h2>
              {turn.answer ? <Reply answer={turn.answer} /> : turn.error ? <>
                <p role="alert" className="error">{turn.error}</p>
                <button className="retry" disabled={pending} onClick={() => void send(turn.question, turn.id)}>
                  <RotateCcw size={14} aria-hidden="true" /> Retry
                </button>
              </> : <div>
                <p role="status" className="loading">{working ? 'Looking for relevant sources and verifying the reply' : 'Connecting'}…</p>
                <button className="retry" onClick={() => active.current?.abort()}>Cancel</button>
              </div>}
            </div>
          </div>
        </article>)}
        <div ref={latest} />
      </section>}
    </main>

    <footer className="composer-area">
      <form onSubmit={submit} className="composer">
        <label htmlFor="question" className="sr-only">Your question</label>
        <textarea id="question" ref={input} rows={2} placeholder="Ask about skills, projects, or research…"
          value={draft} onChange={event => setDraft(event.target.value)} onKeyDown={onInputKey} />
        <button type="submit" disabled={pending || !draft.trim()}><span>Send</span><ArrowUp size={17} aria-hidden="true" /></button>
      </form>
      <p className="composer-note"><span>Enter to send <span className="keyboard-note">· Shift + Enter for a new line</span></span><span><ArrowRight size={12} aria-hidden="true" /> {storageAvailable ? 'Chat saved on this device' : 'Chat history could not be saved'}</span></p>
    </footer>
  </div>
}
