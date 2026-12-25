import { describe, expect, it } from 'vitest'

import { firstPaintStart } from './first-paint-tail'

const call = (toolName: string) => ({ toolName, type: 'tool-call' })
const text = { type: 'text' }

describe('firstPaintStart', () => {
  it('draws everything when the reply cannot fill the window', () => {
    expect(firstPaintStart([call('patch'), call('patch'), text], 900)).toBe(0)
    expect(firstPaintStart([], 900)).toBe(0)
  })

  it('starts near the end of a long run of edits, and always keeps the last part', () => {
    const parts = Array.from({ length: 200 }, () => call('patch'))
    const start = firstPaintStart(parts, 900)

    expect(start).toBeGreaterThan(150)
    expect(start).toBeLessThan(200)
  })

  it('counts a run of calls as the one line it can fold into, so a folded run never leaves the window short', () => {
    const run = Array.from({ length: 300 }, () => call('read_file'))

    expect(firstPaintStart([text, ...run], 900)).toBe(0)
  })

  it('counts nothing for the steps a closed activity line has folded, so the line itself is drawn', () => {
    const steps = Array.from({ length: 100 }, () => [{ type: 'reasoning' }, call('terminal')]).flat()
    const parts = [text, ...steps, text]
    const folded = (index: number) => index > 0 && index < parts.length - 1

    expect(firstPaintStart(parts, 900)).toBeGreaterThan(1)
    expect(firstPaintStart(parts, 900, folded)).toBe(0)
  })
})
