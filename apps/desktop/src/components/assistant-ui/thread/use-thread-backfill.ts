import { type Dispatch, type RefObject, type SetStateAction, startTransition, useEffect, useRef } from 'react'

import type { ThreadScrollState } from '@/store/thread-scroll'

import { isScrollbarThumbDragging, onScrollbarThumbDragEnd } from './use-thread-resize-pin'
import { NEAR_BACKFILL_BUDGET, nearBackfillCovers, whenReaderRests } from './use-transcript-backfill'

/** Estimate an unrendered settled turn's intrinsic height from its visual height
 *  weight (`turnHeightWeight`: folded work counts as one row, image/file
 *  attachments as a fixed card, base64 data URLs ignored). Once rendered, `auto`
 *  lets Chromium keep the exact measured height. */
export const estimateGroupIntrinsicHeightPx = (weight: number): number =>
  Math.max(120, Math.min(30_000, Math.round(weight * 75)))

/** Subscribe to a single scrollbar-thumb release on `el`, unsubscribing as soon
 *  as it fires so stale callbacks never linger across later drags. */
export function onceScrollbarThumbDragEnd(el: HTMLElement, onEnd: () => void): () => void {
  let stop: (() => void) | null = null
  stop = onScrollbarThumbDragEnd(el, () => {
    const unsubscribe = stop
    stop = null
    unsubscribe?.()
    onEnd()
  })

  return () => {
    const unsubscribe = stop
    stop = null
    unsubscribe?.()
  }
}

interface PrependRestoreOptions {
  applyRestoreRef: RefObject<(() => void) | null>
  /** Original value of `restoreFromBottomRef.current` captured before `prependLandingFromBottom`. */
  capturedAnchor?: number | null
  el: HTMLElement
  loadSettledRef: RefObject<boolean>
  restoreFromBottom: number
  restoreFromBottomRef: RefObject<number | null>
}

// Where the reader was, and where the prepend would land them, when it first landed under a held
// press. Lives until that press ends.
const deferredRestoreSnapshots = new WeakMap<
  HTMLElement,
  { anchor: number | null; restoreFromBottom: number; scrollHeight: number; scrollTop: number }
>()

/** Apply a prepend scroll-anchor immediately, or defer until thumb release if
 *  the user is dragging (keeping the first deferral's landing, scrollHeight and
 *  scrollTop for the same anchor so streamed growth or a second layout-effect run
 *  during the hold cannot shift or cancel the restore on release, while always
 *  clearing the pending ref so automatic edge paging cannot stay blocked). */
export function applyOrDeferPrependRestore({
  applyRestoreRef,
  capturedAnchor,
  el,
  loadSettledRef,
  restoreFromBottom,
  restoreFromBottomRef
}: PrependRestoreOptions): (() => void) | undefined {
  const anchor = capturedAnchor === undefined ? restoreFromBottomRef.current : capturedAnchor
  const apply = (scrollHeight: number, fromBottom: number) => {
    if (applyRestoreRef.current) {
      applyRestoreRef.current()
    } else {
      el.scrollTop = scrollHeight - fromBottom
    }
  }

  if (isScrollbarThumbDragging(el)) {
    let snapshot = deferredRestoreSnapshots.get(el)

    if (!snapshot || snapshot.anchor !== anchor) {
      snapshot = { anchor, restoreFromBottom, scrollHeight: el.scrollHeight, scrollTop: el.scrollTop }
      deferredRestoreSnapshots.set(el, snapshot)
      // Dropped with the press itself: a session switch can end this deferral without a release.
      onceScrollbarThumbDragEnd(el, () => deferredRestoreSnapshots.delete(el))
    }

    // Not this run's `restoreFromBottom`: by a second run it includes rows added below the reader.
    const { restoreFromBottom: landing, scrollHeight, scrollTop } = snapshot

    return onceScrollbarThumbDragEnd(el, () => {
      try {
        if (
          anchor !== null &&
          restoreFromBottomRef.current === anchor &&
          Math.abs(landing - anchor) <= 1 &&
          el.scrollTop === scrollTop
        ) {
          apply(scrollHeight, landing)
        }
      } finally {
        restoreFromBottomRef.current = null
        loadSettledRef.current = true
      }
    })
  }

  try {
    apply(el.scrollHeight, restoreFromBottom)
  } finally {
    restoreFromBottomRef.current = null
    loadSettledRef.current = true
  }

  return undefined
}

interface ThreadBackfillOptions {
  anchorBeforePrepend: () => void
  hasGroups: boolean
  hiddenCount: number
  /** Whether the first paint left rows of a long reply out (`useFirstPaintTail`). */
  leftRows?: () => boolean
  /** Where the load lands. Without it the page fills in at once. */
  loadTargetRef?: RefObject<ThreadScrollState>
  nextBudget: (renderBudget: number, paneBudget: number) => number
  paneBudget: number
  renderBudget: number
  scrollRef: RefObject<HTMLElement | null>
  setRenderBudget: Dispatch<SetStateAction<number>>
  settleActiveRef: RefObject<boolean>
}

/** Backfill from the remount commit to the full budget after that commit painted
 *  in bounded transition steps, pausing while the scrollbar thumb is held so
 *  `scrollHeight` and `scrollTop` stay steady under the pointer.
 *
 *  A chat that lands at its bottom fills a few screens at once and the rest only
 *  when the reader pauses: on a prose-heavy chat that rest was half the work of
 *  opening it, spent on rows nobody scrolled to. Scrolling up pages meanwhile. A
 *  remembered reading position needs its rows now, so it never waits. */
export function useThreadBackfill({
  anchorBeforePrepend,
  hasGroups,
  hiddenCount,
  leftRows,
  loadTargetRef,
  nextBudget,
  paneBudget,
  renderBudget,
  scrollRef,
  setRenderBudget,
  settleActiveRef
}: ThreadBackfillOptions): void {
  // One pause releases every remaining step, not one step per pause.
  const restedRef = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- restedRef records the reader's pause, not an atom mirror
  useEffect(() => {
    if (!hasGroups || renderBudget >= paneBudget) {
      return
    }

    let rafId = 0
    let waits = 0
    let stopThumbDrag: (() => void) | null = null
    let cancelRest: (() => void) | undefined

    const fill = (budget: number) => {
      // Prepending shifts the visible rows; restore their anchor in the same
      // commit. With nothing hidden, an unconsumed anchor would pin a later append.
      if (hiddenCount > 0 || leftRows?.()) {
        anchorBeforePrepend()
      }

      startTransition(() => setRenderBudget(current => nextBudget(current, budget)))
    }

    const step = () => {
      const scroller = scrollRef.current

      if (isScrollbarThumbDragging(scroller) && scroller) {
        stopThumbDrag?.()
        stopThumbDrag = onceScrollbarThumbDragEnd(scroller, () => {
          stopThumbDrag = null
          rafId = requestAnimationFrame(step)
        })

        return
      }

      // The settle loop is still laying out the first paint. A backfill
      // commit in that same frame is the worst tab-switch task.
      if (settleActiveRef.current && waits++ < 20) {
        rafId = requestAnimationFrame(step)

        return
      }

      const landsAtBottom = loadTargetRef?.current.kind === 'bottom'

      if (landsAtBottom && renderBudget < NEAR_BACKFILL_BUDGET) {
        restedRef.current = false
        fill(Math.min(NEAR_BACKFILL_BUDGET, paneBudget))
      } else if (landsAtBottom && !restedRef.current && hiddenCount > 0 && nearBackfillCovers(scroller)) {
        // Through `step` again: the pause can end with the scrollbar thumb still held.
        cancelRest = whenReaderRests(() => {
          restedRef.current = true
          step()
        })
      } else {
        fill(paneBudget)
      }
    }

    rafId = requestAnimationFrame(step)

    return () => {
      stopThumbDrag?.()
      cancelRest?.()
      cancelAnimationFrame(rafId)
    }
  }, [
    anchorBeforePrepend,
    hasGroups,
    hiddenCount,
    leftRows,
    loadTargetRef,
    nextBudget,
    paneBudget,
    renderBudget,
    scrollRef,
    setRenderBudget,
    settleActiveRef
  ])
}
