import { $findInPage } from '@/store/find-in-page'

import { EARLIER_LEAD_VIEWPORTS } from './transcript-window'

// Synchronous remount commit. A parked tab mounts this many paint-units before
// the first frame; applyTarget then forces layout of exactly those rows, and
// that layout is the tab-switch frame. At 20 every one of 24 switches measured
// 520–688ms. At 8 the max was 451ms and the longest task did not regress. At 4
// the max was 365ms, but the following BACKFILL_STEP commit became the longest
// task (974ms). 8 is also the smallest budget that still mounts two ordinary
// turns (about 4 units each): the walk includes the newest turn even when it
// alone outweighs the budget, so the first screen is never empty, and a second
// light turn that lands in the same commit stays on screen.
export const FIRST_PAINT_BUDGET = 8

// Units the backfill adds per committed step once the deferred first paint is
// in (see the backfill effect). A 60-unit step produced ~10 visible prepend
// frames after the first-paint retune (#83681). 290 fills a 600-unit page in
// two interruptible commits — still well under the measured 780ms single-jump
// freeze.
export const BACKFILL_STEP = 290

// Next render budget for one backfill commit. Anything still under the
// synchronous paint climbs only up to it — a +BACKFILL_STEP jump off a smaller
// commit is the long task the 4-unit trial hit. From the paint upward, steps
// are BACKFILL_STEP and never shrink a budget "Show earlier" already raised.
export const nextTranscriptBackfillBudget = (renderBudget: number, paneBudget: number): number => {
  if (renderBudget >= paneBudget) {
    return renderBudget
  }

  const step = renderBudget < FIRST_PAINT_BUDGET ? FIRST_PAINT_BUDGET - renderBudget : BACKFILL_STEP

  return Math.min(paneBudget, renderBudget + step)
}

/** Render-cost units a chat opened at its bottom fills in at once: a few screens to scroll through.
 *  The rest of the page waits for a pause, so passing through a chat never pays for all of it. */
export const NEAR_BACKFILL_BUDGET = 60

/**
 * Whether the budget is a real page. The turn floor and the newest-turn exemption apply to one only.
 * During the first paint the point is a small synchronous commit; forcing 8 turns into it, or a whole
 * extra turn behind an unbudgeted newest one, would put back exactly the freeze FIRST_PAINT_BUDGET
 * exists to avoid, and the backfill a frame later fills them in anyway.
 *
 * On a real page the newest turn is exempt from the history budget so its growing, then completed,
 * weight never advances the cut boundary. A moving cut unmounts older rows, shrinks scrollHeight, and
 * the browser clamp looks like a user scroll-up to use-stick-to-bottom. The near page a chat rests on
 * before the remainder fills in is a real page too.
 */
export const isFullPage = (renderBudget: number, paneBudget: number): boolean =>
  renderBudget >= Math.min(paneBudget, NEAR_BACKFILL_BUDGET)

/** How long the reader must leave the app alone before the rest of the page fills in. */
export const BACKFILL_REST_MS = 1200

/** Screens that must already be mounted before the rest may wait: more than edge paging's own lead. */
const NEAR_VIEWPORTS = EARLIER_LEAD_VIEWPORTS + 1

const READER_INPUT = ['keydown', 'pointerdown', 'wheel', 'touchmove'] as const

/** Whether enough is mounted above a reader at the bottom to hold the rest of the page back. */
export function nearBackfillCovers(viewport: HTMLElement | null): boolean {
  return (
    viewport !== null &&
    viewport.clientHeight > 0 &&
    viewport.scrollHeight >= viewport.clientHeight * NEAR_VIEWPORTS
  )
}

/** Runs `task` once the reader has rested, starting over at each input, or as soon as find opens:
 *  find searches only mounted rows, and typing the query is input too. Returns its cancel. */
export function whenReaderRests(task: () => void): () => void {
  let timer = 0
  let unlisten = () => {}

  const stop = () => {
    window.clearTimeout(timer)
    unlisten()

    for (const type of READER_INPUT) {
      window.removeEventListener(type, restart, true)
    }
  }

  const run = () => {
    stop()
    task()
  }

  const restart = () => {
    window.clearTimeout(timer)
    timer = window.setTimeout(run, BACKFILL_REST_MS)
  }

  if ($findInPage.get().active) {
    task()

    return stop
  }

  for (const type of READER_INPUT) {
    window.addEventListener(type, restart, { capture: true, passive: true })
  }

  unlisten = $findInPage.listen(find => {
    if (find.active) {
      run()
    }
  })
  restart()

  return stop
}
