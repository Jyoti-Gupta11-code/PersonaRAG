export type AnswerStatus = 'answered' | 'partially_answered' | 'insufficient_evidence' | 'privacy_restricted'

export interface Citation {
  citation_id: string
  file_name: string
  chunk_id: string
  title: string
  section: string
  page_number: number | null
}

export interface Answer {
  answer: string
  status: AnswerStatus
  citations: Citation[]
  unsupported_parts: string[]
  warnings: string[]
}

export function isAnswer(value: unknown): value is Answer {
  if (!value || typeof value !== 'object') return false
  const reply = value as Partial<Answer>
  return typeof reply.answer === 'string' &&
    ['answered', 'partially_answered', 'insufficient_evidence', 'privacy_restricted'].includes(reply.status ?? '') &&
    Array.isArray(reply.citations) && reply.citations.every(source => source &&
      typeof source.citation_id === 'string' && typeof source.file_name === 'string' &&
      typeof source.chunk_id === 'string' && (source.page_number == null || Number.isInteger(source.page_number))) &&
    Array.isArray(reply.unsupported_parts) && reply.unsupported_parts.every(part => typeof part === 'string') &&
    Array.isArray(reply.warnings) && reply.warnings.every(warning => typeof warning === 'string')
}

const baseUrl = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').trim().replace(/\/+$/, '')

function requestError(status: number) {
  const messages: Record<number, string> = {
    422: 'The API rejected this question. Try a shorter question.',
    413: 'This chat request is too large. Try a shorter question or start a new chat.',
    429: 'PersonaRAG is busy. Try again shortly.',
    502: 'PersonaRAG could not generate a verified reply. Try again.',
    503: 'The chat service is unavailable. Try again once it is ready.',
  }
  return new Error(messages[status] ?? 'Something went wrong. Try again.')
}

export async function ask(
  question: string, history: string[], signal: AbortSignal, onProgress: () => void,
): Promise<Answer> {
  let response: Response
  try {
    response = await fetch(baseUrl + '/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, ...(history.length ? { history } : {}) }),
      signal,
    })
  } catch {
    throw new Error('Could not reach PersonaRAG. Check that the API is running and try again.')
  }
  if (!response.ok) throw requestError(response.status)
  if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new Error('The server did not return a chat stream. Restart the backend and try again.')
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += value
      while (true) {
        const boundary = /\r?\n\r?\n/.exec(buffer)
        if (!boundary) break
        const frame = buffer.slice(0, boundary.index)
        buffer = buffer.slice(boundary.index + boundary[0].length)
        const lines = frame.split(/\r?\n/)
        const event = lines.find(line => line.startsWith('event:'))?.slice(6).trim()
        const data = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5).trimStart()).join('\n')
        if (event === 'progress') onProgress()
        if (event === 'answer') {
          const answer: unknown = JSON.parse(data)
          if (!isAnswer(answer)) throw new Error('The server returned an invalid reply. Try again.')
          return answer
        }
        if (event === 'error') throw requestError(JSON.parse(data).status)
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
  throw new Error('The connection ended before a reply arrived. Try again.')
}
