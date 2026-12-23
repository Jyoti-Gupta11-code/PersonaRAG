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

const baseUrl = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').trim().replace(/\/+$/, '')

export async function ask(question: string): Promise<Answer> {
  let response: Response
  try {
    response = await fetch(baseUrl + '/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    })
  } catch {
    throw new Error('Could not reach PersonaRAG. Check that the API is running and try again.')
  }
  if (!response.ok) {
    const messages: Record<number, string> = {
      422: 'The API rejected this question. Try a shorter question.',
      502: 'PersonaRAG could not generate a verified reply. Try again.',
      503: 'The chat service is unavailable. Try again once it is ready.',
    }
    throw new Error(messages[response.status] ?? 'Something went wrong. Try again.')
  }
  return await response.json() as Answer
}
