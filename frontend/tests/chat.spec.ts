import { expect, test } from '@playwright/test'
import type { Answer } from '../src/api'

function stream(reply: Answer) {
  return { contentType: 'text/event-stream', body:
    'event: progress\ndata: {}\n\nevent: answer\ndata: ' + JSON.stringify(reply) + '\n\n' }
}

const answer: Answer = {
  answer: 'The demo uses Python.',
  status: 'answered',
  citations: [{
    citation_id: 'S1', file_name: 'sample.pdf', chunk_id: 'example',
    page_number: 2, title: '', section: '',
  }],
  unsupported_parts: [],
  warnings: [],
}

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  test.describe(`${viewport.width}px viewport`, () => {
    test.use({ viewport })

    test('keyboard submission, pending state, and cited answer', async ({ page }) => {
      let count = 0
      let releaseReply!: () => void
      const canRespond = new Promise<void>(resolve => { releaseReply = resolve })
      await page.route('**/chat/stream', async route => {
        count++
        expect(route.request().postDataJSON()).toEqual({ question: 'What language?' })
        await canRespond
        await route.fulfill(stream(answer))
      })
      await page.goto('/')
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(viewport.width)
      const input = page.getByRole('textbox', { name: 'Your question' })
      await page.getByRole('button', { name: /Technical skills/ }).click()
      await expect(input).toBeFocused()
      await expect(input).toHaveValue(/programming languages/)
      await input.fill('  What language?  ')
      await input.press('Shift+Enter')
      await expect(input).toHaveValue(/\n$/)
      await input.press('Enter')
      await expect(page.getByText('What language?', { exact: true })).toBeVisible()
      await expect(page.getByRole('status')).toContainText('Connecting')
      await input.fill('Second question')
      await input.press('Enter')
      await expect(page.getByRole('button', { name: 'Send' })).toBeDisabled()
      releaseReply()
      await expect(page.getByText(answer.answer)).toBeVisible()
      await expect(page.getByText(/sample\.pdf.*Page 2/)).toBeVisible()
      expect(count).toBe(1)
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(viewport.width)
    })
  })
}

for (const [status, label] of [
  ['partially_answered', 'Partially answered'],
  ['insufficient_evidence', 'Insufficient evidence'],
  ['privacy_restricted', 'Privacy restriction'],
] as const) {
  test(`shows ${status}`, async ({ page }) => {
    await page.route('**/chat/stream', route => route.fulfill(stream({
      ...answer, status, unsupported_parts: ['Dates'], warnings: ['Example warning'],
    })))
    await page.goto('/')
    await page.getByRole('textbox').fill('What dates?')
    await page.getByRole('button', { name: 'Send' }).click()
    await expect(page.getByText(label, { exact: true })).toBeVisible()
    await expect(page.getByText('Dates', { exact: true })).toBeVisible()
    await expect(page.getByText('Example warning')).toBeVisible()
  })
}

for (const failure of ['network', 'http']) {
  test(`retries the original question after a ${failure} error`, async ({ page }) => {
    const requests: unknown[] = []
    await page.route('**/chat/stream', route => {
      requests.push(route.request().postDataJSON())
      if (requests.length > 1) return route.fulfill(stream(answer))
      return failure === 'network' ? route.abort() : route.fulfill({ status: 503, json: { detail: 'Unavailable' } })
    })
    await page.goto('/')
    await page.getByRole('textbox').fill('What language?')
    await page.getByRole('button', { name: 'Send' }).click()
    await expect(page.getByRole('alert')).toBeVisible()
    await page.getByRole('textbox').fill('Unsaved new question')
    await page.getByRole('button', { name: 'Retry' }).click()
    await expect(page.getByText(answer.answer)).toBeVisible()
    await expect(page.getByText('What language?', { exact: true })).toHaveCount(1)
    await expect(page.getByRole('textbox')).toHaveValue('Unsaved new question')
    expect(requests).toEqual([{ question: 'What language?' }, { question: 'What language?' }])
  })
}

test('restores cited replies, sends recent context, and clears storage', async ({ page }) => {
  const requests: unknown[] = []
  await page.route('**/chat/stream', route => {
    requests.push(route.request().postDataJSON())
    return route.fulfill(stream(answer))
  })
  await page.goto('/')
  await page.getByRole('textbox').fill('What is Sample Project?')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByText(answer.answer)).toBeVisible()
  await page.reload()
  await expect(page.getByText(/sample\.pdf.*Page 2/)).toBeVisible()
  await page.getByRole('textbox').fill('Which language did that project use?')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByText(answer.answer)).toHaveCount(2)
  expect(requests[1]).toEqual({
    question: 'Which language did that project use?', history: ['What is Sample Project?'],
  })
  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', { name: 'Clear history' }).click()
  await page.reload()
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  expect(await page.evaluate(() => localStorage.getItem('personarag.chat.v1'))).toBeNull()
})

test('restores interrupted requests and cancels without saving a reply', async ({ page }) => {
  await page.addInitScript(() => {
    if (!sessionStorage.getItem('seeded')) {
      localStorage.setItem('personarag.chat.v1', JSON.stringify([{ id: 1, question: 'What language?' }]))
      sessionStorage.setItem('seeded', 'yes')
    }
  })
  await page.route('**/chat/stream', route => route.fulfill({
    contentType: 'text/event-stream', body: 'event: progress\ndata: {}\n\n',
  }))
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('interrupted')
  await page.unroute('**/chat/stream')
  // Mock an open stream so progress and cancellation can be observed independently.
  await page.evaluate(() => {
    window.fetch = async (_input, init) => new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode('event: progress\ndata: {}\n\n'))
        init?.signal?.addEventListener('abort', () => controller.error(new DOMException('Aborted', 'AbortError')))
      },
    }), { headers: { 'Content-Type': 'text/event-stream' } })
  })
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByRole('status')).toContainText('verifying')
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByRole('alert')).toContainText('cancelled')
  await page.reload()
  await expect(page.getByText('What language?', { exact: true })).toHaveCount(1)
  await expect(page.getByRole('alert')).toContainText('cancelled')
  await expect(page.getByText(answer.answer)).toHaveCount(0)
})

test('excludes recognizable credentials and private refusals from saved history', async ({ page }) => {
  await page.route('**/chat/stream', route => route.fulfill(stream({
    ...answer, status: 'privacy_restricted', answer: 'This question is private.',
  })))
  await page.goto('/')
  await page.getByRole('textbox').fill('Example password: synthetic-value')
  await page.getByRole('textbox').press('Enter')
  await expect(page.getByText('This question is private.')).toBeVisible()
  expect(await page.evaluate(() => localStorage.getItem('personarag.chat.v1'))).toBeNull()
  await page.reload()
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
})
